# Copyright © 2026 Adam Durham (hermes-gw)
"""DSV41_AFFINE_FUSE: same-input affine projections share one quantized_matmul, the grouped wo_a is one gather_qmm.

The lane runs ``DSV41_DENSE=affine6``: every dense projection is an ``AffineProj`` (cast, ONE quantized_matmul, cast back) and wo_a a Python loop of them. ``_fuse_block`` only ever ran for exl3 dense mode, so
the affine lane paid ~3 launches per projection and 4g + 1 for wo_a on every layer of every decode round. This pins, on CPU MLX (no Metal needed; the lane A/B proves the Metal kernels):

1. a fused group returns EXACTLY what its members return separately, for every decode row count, every activation dtype, in any call order;
2. above 16 rows (prefill) the members run their own matmul, from the same (view) weights;
3. the members' weights become zero-copy views: fusing does not grow the active memory;
4. ``AffineGroupedProj`` equals the ``_Grouped`` loop of ``AffineProj`` for 4 and 8 groups, a batch dim, and the > 16-row fallback;
5. ``_fuse_block_affine`` folds exactly the projections the kernel-variant rule allows (K % 512 == 0, out % 8 == 0, one bits/group) and leaves every other module alone.

Run (mlx-lm worktree root):

    PYTHONPATH=$PWD <venv>/bin/python -m pytest tests/test_dsv41_affine_fuse.py -x -q
"""

import unittest

import mlx.core as mx
import mlx.nn as nn
import numpy as np

from mlx_lm.models.deepseek_v41 import exl3_build as eb

K = 1024                       # K % 512 == 0: the qmv_fast contract
BITS, GROUP = 6, 64


def _proj(out: int, k: int = K, seed: int = 0, bits: int = BITS) -> "eb.AffineProj":
    rng = np.random.default_rng(seed)
    w = mx.array((rng.standard_normal((out, k)) * 0.05).astype(np.float16))
    return eb.AffineProj.from_weight(w, bits, GROUP, expect=(out, k))


def _x(rows: int, k: int = K, dtype=mx.bfloat16, seed: int = 1) -> mx.array:
    rng = np.random.default_rng(seed)
    return mx.array(rng.standard_normal((1, rows, k)).astype(np.float32)).astype(dtype)


def _same(a: mx.array, b: mx.array) -> bool:
    mx.eval(a, b)
    return a.dtype == b.dtype and tuple(a.shape) == tuple(b.shape) and bool(mx.array_equal(a, b))


OUTS = (192, 64, 128, 128)


def _two_sets(outs=OUTS, k: int = K):
    """Two independent member lists with identical weights: one stays separate (the reference), one gets fused."""
    return [_proj(o, k, seed=10 + i) for i, o in enumerate(outs)], [_proj(o, k, seed=10 + i) for i, o in enumerate(outs)]


class FusedGroupTest(unittest.TestCase):
    def test_equals_separate_members_for_every_decode_row_count_and_dtype(self):
        ref, fus = _two_sets()
        grp = eb.AffineFusedGroup(fus)
        members = [eb.AffineMember(grp, i) for i in range(len(fus))]
        for rows in (1, 3, 4, 5, 8, 16):
            for dtype in (mx.bfloat16, mx.float16, mx.float32):
                x = _x(rows, dtype=dtype)
                for r, m in zip(ref, members):
                    self.assertTrue(_same(r(x), m(x)), (rows, dtype))

    def test_above_the_decode_limit_the_members_run_their_own_matmul(self):
        ref, fus = _two_sets()
        grp = eb.AffineFusedGroup(fus)
        members = [eb.AffineMember(grp, i) for i in range(len(fus))]
        x = _x(17)
        for r, m in zip(ref, members):
            self.assertTrue(_same(r(x), m(x)))
        self.assertIsNone(grp._x_key, "a prefill-sized call must not touch the decode cache")

    def test_one_matmul_per_input_array_and_any_call_order(self):
        ref, fus = _two_sets()
        grp = eb.AffineFusedGroup(fus)
        members = [eb.AffineMember(grp, i) for i in range(len(fus))]
        x, x2 = _x(4, seed=3), _x(4, seed=4)
        first = members[2](x)
        cached = grp._y
        for i in (0, 3, 1, 2):
            self.assertTrue(_same(ref[i](x), members[i](x)))
            self.assertIs(grp._y, cached, "the same input array must be served from the cache")
        self.assertTrue(_same(ref[1](x2), members[1](x2)))                 # a different array recomputes ...
        self.assertIsNot(grp._y, cached)
        self.assertTrue(_same(ref[2](x), members[2](x)))                   # ... and coming back to the first one is correct again
        self.assertTrue(_same(ref[2](x), first))

    def test_the_members_weights_are_views_so_fusing_does_not_grow_memory(self):
        _, fus = _two_sets()
        mx.eval([t for m in fus for t in m._q])
        mx.clear_cache()
        before = mx.get_active_memory()
        grp = eb.AffineFusedGroup(fus)
        mx.clear_cache()
        after = mx.get_active_memory()
        total = sum(int(t.nbytes) for t in grp.q)
        self.assertLessEqual(after - before, total // 8, (before, after, total))       # the concatenation REPLACED the members' buffers (small slack for bookkeeping arrays)

    def test_offsets_slice_the_concatenated_weights_exactly(self):
        _, fus = _two_sets()
        grp = eb.AffineFusedGroup(fus)
        self.assertEqual(grp.bounds, [0, 192, 256, 384, 512])
        for m, (a, b) in zip(grp.members, zip(grp.bounds, grp.bounds[1:])):
            for t, whole in zip(m._q, grp.q):
                self.assertTrue(_same(t, whole[a:b]))


class GroupedProjTest(unittest.TestCase):
    def _mods(self, g: int, d_in: int = 1024, r: int = 128):
        return [_proj(r, d_in, seed=100 + i) for i in range(g)], [_proj(r, d_in, seed=100 + i) for i in range(g)]

    def test_equals_the_grouped_loop(self):
        for g in (4, 8):
            ref_mods, fus_mods = self._mods(g)
            ref, fused = eb._Grouped(ref_mods), eb.AffineGroupedProj(fus_mods)
            for lead in ((1,), (2,)):
                for rows in (1, 2, 3, 4, 5, 8, 9, 16, 17):                       # 1-8: the batched matmul; 9 and up: the members' own loop (the batched kernel family changes at 16 rows)
                    for dtype in (mx.bfloat16, mx.float16, mx.float32):
                        rng = np.random.default_rng(g * 7 + rows)
                        x = mx.array(rng.standard_normal(lead + (rows, g, 1024)).astype(np.float32)).astype(dtype)
                        self.assertTrue(_same(ref(x), fused(x)), (g, lead, rows, dtype))

    def test_the_output_layout_is_batch_rows_groups_features(self):
        _, mods = self._mods(4)
        x = mx.array(np.random.default_rng(3).standard_normal((1, 3, 4, 1024)).astype(np.float32)).astype(mx.bfloat16)
        y = eb.AffineGroupedProj(mods)(x)
        self.assertEqual(tuple(y.shape), (1, 3, 4, 128))


class _Attn(nn.Module):
    def __init__(self, wq_a, wkv, wq_b, wo_a, wo_b):
        super().__init__()
        self.wq_a, self.wkv, self.wq_b, self.wo_a, self.wo_b = wq_a, wkv, wq_b, wo_a, wo_b


class _Shared(nn.Module):
    def __init__(self, w1, w3, w2):
        super().__init__()
        self.w1, self.w3, self.w2 = w1, w3, w2


class _Ffn(nn.Module):
    def __init__(self, shared):
        super().__init__()
        self.shared_experts = shared


class _Blk(nn.Module):
    def __init__(self, attn, ffn):
        super().__init__()
        self.attn, self.ffn = attn, ffn


def _block(k_in: int = K, wkv_out: int = 64):
    wq_a, wkv = _proj(192, k_in, 1), _proj(wkv_out, k_in, 2)
    wq_b = _proj(256, 192, 3)             # K = 192: not a multiple of 512 -> never fused
    wo_a = eb._Grouped([_proj(128, 512, 20 + i) for i in range(4)])
    wo_b = _proj(k_in, 512, 4)
    sh = _Shared(_proj(128, k_in, 5, bits=8), _proj(128, k_in, 6, bits=8), _proj(k_in, 128, 7, bits=8))
    return _Blk(_Attn(wq_a, wkv, wq_b, wo_a, wo_b), _Ffn(sh))


class FuseBlockTest(unittest.TestCase):
    def test_folds_exactly_the_eligible_projections(self):
        blk = _block()
        n = eb._fuse_block_affine(blk)
        self.assertEqual(n, 2 + 2 + 4)                                       # wq_a + wkv, shared w1 + w3, the 4 wo_a groups
        self.assertIsInstance(blk.attn.wq_a, eb.AffineMember)
        self.assertIsInstance(blk.attn.wkv, eb.AffineMember)
        self.assertIs(blk.attn.wq_a._g, blk.attn.wkv._g)
        self.assertIsInstance(blk.attn.wo_a, eb.AffineGroupedProj)
        self.assertIsInstance(blk.ffn.shared_experts.w1, eb.AffineMember)
        self.assertIsInstance(blk.ffn.shared_experts.w3, eb.AffineMember)
        self.assertIsInstance(blk.attn.wq_b, eb.AffineProj)                  # K = 192: left alone
        self.assertIsInstance(blk.attn.wo_b, eb.AffineProj)
        self.assertIsInstance(blk.ffn.shared_experts.w2, eb.AffineProj)

    def test_the_folded_block_computes_what_the_unfolded_block_computes(self):
        ref, blk = _block(), _block()
        eb._fuse_block_affine(blk)
        for rows in (1, 4, 16, 17):
            for path, k_in in (("attn.wq_a", K), ("attn.wkv", K), ("ffn.shared_experts.w1", K), ("ffn.shared_experts.w3", K), ("attn.wq_b", 192), ("attn.wo_b", 512), ("ffn.shared_experts.w2", 128)):
                a, b = ref, blk
                for p in path.split("."):
                    a, b = getattr(a, p), getattr(b, p)
                x = _x(rows, k=k_in)
                self.assertTrue(_same(a(x), b(x)), (path, rows))
            og = mx.array(np.random.default_rng(rows).standard_normal((1, rows, 4, 512)).astype(np.float32)).astype(mx.bfloat16)
            self.assertTrue(_same(ref.attn.wo_a(og), blk.attn.wo_a(og)), ("wo_a", rows))

    def test_a_k_that_is_not_a_multiple_of_512_is_not_fused(self):
        # K = 768: the separate calls and a fused call could pick different kernel variants (qmv_fast needs K % 512 == 0), so nothing in the same-input groups may fold (wo_a, K = 512 per group, still does)
        blk = _block(k_in=768)
        n = eb._fuse_block_affine(blk)
        self.assertEqual(n, 4)
        self.assertIsInstance(blk.attn.wq_a, eb.AffineProj)
        self.assertIsInstance(blk.attn.wkv, eb.AffineProj)
        self.assertIsInstance(blk.ffn.shared_experts.w1, eb.AffineProj)

    def test_an_out_dim_that_is_not_a_multiple_of_8_is_not_fused(self):
        blk = _block()
        blk.attn.wkv = _proj(100, K, 9)
        eb._fuse_block_affine(blk)
        self.assertIsInstance(blk.attn.wq_a, eb.AffineProj)
        self.assertIsInstance(blk.attn.wkv, eb.AffineProj)

    def test_bits_mismatch_is_never_fused(self):
        blk = _block()
        blk.ffn.shared_experts.w3 = _proj(128, K, 6, bits=6)                  # w1 is 8-bit, w3 now 6-bit
        eb._fuse_block_affine(blk)
        self.assertIsInstance(blk.ffn.shared_experts.w1, eb.AffineProj)
        self.assertIsInstance(blk.ffn.shared_experts.w3, eb.AffineProj)

    def test_a_block_with_nothing_eligible_is_untouched(self):
        class Empty(nn.Module):
            pass

        self.assertEqual(eb._fuse_block_affine(Empty()), 0)


if __name__ == "__main__":
    unittest.main()
