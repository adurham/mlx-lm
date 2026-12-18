# LOCAL ADDITION (not vendored).
"""Position-only memo (``DSV41_POS_MEMO``): every memoized array equals the direct expression bit for bit.

Every layer of a decode / verify forward used to rebuild the same cos/sin rows, window index matrix, ring slots, latent positions and visibility lengths from the same integers.
They are pure functions of ints (and a frequency vector), so the first layer builds the array and the others reuse it. Pinned here: value equality with the old expressions,
reuse (same object) across layers, no memoization for prefill-sized row counts, the off switch, and the LayerCache ring slots / the window index matrix / the idx concat.
"""
import unittest

import mlx.core as mx
import numpy as np

from mlx_lm.models.deepseek_v41 import attention as A
from mlx_lm.models.deepseek_v41 import layers as L
from mlx_lm.models.deepseek_v41.cache import LayerCache
from mlx_lm.models.deepseek_v41.config import ModelArgs

ROPE_A = (64, 4096, 160000.0, 16.0, 32, 1)        # a "compressed" layer's parameters
ROPE_B = (64, 0, 10000.0, 16.0, 32, 1)            # an uncompressed layer's


def _np(a: mx.array) -> np.ndarray:
    return np.array(a.astype(mx.float32) if a.dtype == mx.bfloat16 else a)      # bf16 -> fp32 is exact; numpy has no bf16


def same(a: mx.array, b: mx.array) -> bool:
    return a.shape == b.shape and a.dtype == b.dtype and bool(np.array_equal(_np(a), _np(b)))


class PosMemo(unittest.TestCase):
    def setUp(self) -> None:
        self._on = L._POS_MEMO_ON
        L._POS_MEMO_ON = True
        L._POS_MEMO.clear()

    def tearDown(self) -> None:
        L._POS_MEMO_ON = self._on
        L._POS_MEMO.clear()

    def test_shared_frequency_vectors(self) -> None:
        a1, a2, b = L.shared_rope_freqs(*ROPE_A), L.shared_rope_freqs(*ROPE_A), L.shared_rope_freqs(*ROPE_B)
        self.assertIs(a1, a2)
        self.assertIsNot(a1, b)
        self.assertTrue(same(a1, L.rope_freqs(*ROPE_A)))
        self.assertTrue(same(b, L.rope_freqs(*ROPE_B)))

    def test_cos_sin_rows_equal_the_direct_expression_and_are_reused(self) -> None:
        for rope in (ROPE_A, ROPE_B):
            fv = L.shared_rope_freqs(*rope)
            for start, end in ((0, 4), (491000, 491004), (7, 8), (123456, 123472)):
                c, s = L.cos_sin_rows(fv, start, end)
                rc, rs = L.cos_sin_at(fv, mx.arange(start, end))
                self.assertTrue(same(c, rc) and same(s, rs), (rope, start, end))
                c2, s2 = L.cos_sin_rows(fv, start, end)
                self.assertIs(c, c2)
                self.assertIs(s, s2)

    def test_prefill_sized_rows_and_unshared_vectors_are_not_memoized(self) -> None:
        fv = L.shared_rope_freqs(*ROPE_A)
        c1, _ = L.cos_sin_rows(fv, 0, 64)
        c2, _ = L.cos_sin_rows(fv, 0, 64)
        self.assertIsNot(c1, c2)
        self.assertEqual(len(L._POS_MEMO), 0)
        loose = L.rope_freqs(*ROPE_A)                                   # not registered: always direct
        a, _ = L.cos_sin_rows(loose, 0, 4)
        b, _ = L.cos_sin_rows(loose, 0, 4)
        self.assertIsNot(a, b)
        self.assertTrue(same(a, L.cos_sin_at(loose, mx.arange(0, 4))[0]))

    def test_cos_sin_groups_equal_the_direct_expression(self) -> None:
        fv = L.shared_rope_freqs(*ROPE_A)
        for g0, g, ratio in ((245000, 2, 2), (122500, 1, 4), (0, 3, 2)):
            c, s = L.cos_sin_groups(fv, g0, g, ratio)
            rc, rs = L.cos_sin_at(fv, (g0 + mx.arange(g)) * ratio)
            self.assertTrue(same(c, rc) and same(s, rs))
            self.assertIs(L.cos_sin_groups(fv, g0, g, ratio)[0], c)

    def test_off_switch_computes_directly(self) -> None:
        L._POS_MEMO_ON = False
        fv = L.shared_rope_freqs(*ROPE_A)
        a, _ = L.cos_sin_rows(fv, 5, 9)
        b, _ = L.cos_sin_rows(fv, 5, 9)
        self.assertIsNot(a, b)
        self.assertTrue(same(a, L.cos_sin_at(fv, mx.arange(5, 9))[0]))
        self.assertEqual(len(L._POS_MEMO), 0)

    def test_ring_slots_match_the_old_expressions(self) -> None:
        args = ModelArgs(dim=64, n_heads=4, head_dim=32, rope_head_dim=8, q_lora_rank=32, o_lora_rank=16, o_groups=2, window_size=16,
                         compress_ratios=(2, 2), kv_source_layers=(0,), index_source_layers=(0,), n_layers=2)
        lc = LayerCache(0, args, 0, 128)
        w = lc.window
        for pos in (0, 3, 15, 16, 17, 100, 491000):
            wp = min(pos, w)
            if wp:
                slots_old = (pos - wp + mx.arange(wp)) % w
                chrono = lc.window_chrono(pos)
                self.assertTrue(same(chrono, lc.win_kv[:, slots_old]), pos)
            for n in (1, 4, 5, w, w + 3):
                keep = min(n, w)
                old = (pos + n - keep + mx.arange(keep)) % w
                self.assertTrue(same(lc.window_write_slots(pos, n), old), (pos, n))
        a = lc.window_write_slots(100, 4)
        self.assertIs(a, lc.window_write_slots(100, 4))

    def test_window_idx_matrix_and_the_idx_concat_are_shared_between_layers(self) -> None:
        for wp, n in ((0, 4), (3, 4), (16, 4), (128, 4), (128, 1)):
            idx = A.window_idx_matrix(wp, n, 128)
            a = mx.broadcast_to(idx[None], (1, n, min(128, wp + n)))
            key = ("widxb", wp, n, 128, 1)
            m1 = L.pos_memo(key, lambda: mx.broadcast_to(A.window_idx_matrix(wp, n, 128)[None], (1, n, min(128, wp + n))))
            self.assertTrue(same(m1, a))
            self.assertIs(m1, L.pos_memo(key, lambda: None))
        shared = type("S", (), {})()
        idxs = mx.arange(8).reshape(1, 4, 2).astype(mx.int32)
        cidx = mx.arange(40).reshape(1, 4, 10).astype(mx.int32)
        r1 = A._concat_idxs(shared, idxs, cidx)
        r2 = A._concat_idxs(shared, idxs, cidx)
        self.assertIs(r1, r2)
        self.assertTrue(same(r1, mx.concatenate([idxs, cidx], axis=-1)))
        cidx2 = cidx + 1                                               # a new index layer's selection: a new concat, not the stale one
        r3 = A._concat_idxs(shared, idxs, cidx2)
        self.assertIsNot(r3, r1)
        self.assertTrue(same(r3, mx.concatenate([idxs, cidx2], axis=-1)))

    def test_the_memo_is_bounded(self) -> None:
        for i in range(L._POS_MEMO_MAX + 50):
            L.pos_memo(("t", i), lambda: mx.array([0]))
        self.assertLessEqual(len(L._POS_MEMO), L._POS_MEMO_MAX)


if __name__ == "__main__":
    unittest.main()
