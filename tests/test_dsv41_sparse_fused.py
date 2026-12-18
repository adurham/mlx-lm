# LOCAL ADDITION (not vendored). Metal only (skipped elsewhere).
"""Fused decode / verify sparse attention (``DSV41_SPARSE_FUSED_DECODE``) against the reference ``sparse_attn``.

The kernels reproduce the reference's rounding points (bf16 QK output, fp32 scale / max / exp / sum with the sink, bf16 ``p``, bf16 PV output, fp32 division); only the ORDER of the
fp32 sums differs, which can flip a bf16 rounding of an individual value. Pinned: >= 99.8 % of the output elements are bit-identical, no element differs by more than ~2 bf16 ulps
of the row's scale, fully masked rows agree, and the unsupported shapes / the gate keep the reference path.
"""
import unittest

import mlx.core as mx
import numpy as np

from mlx_lm.models.deepseek_v41 import sparse_attention as SA
from mlx_lm.models.deepseek_v41 import sparse_fused as SF

HAVE_METAL = SF.available()


def _np(a):
    return np.array(a.astype(mx.float32) if a.dtype == mx.bfloat16 else a)


def _case(seed, m, h, w, k2, mask_p, with_kv2=True, wp=9, comp=3000, d=512):
    rng = np.random.default_rng(seed)
    n_kv = wp + m
    kv = mx.array((rng.normal(size=(1, n_kv, d)) * 0.8).astype(np.float32)).astype(mx.bfloat16)
    kv2 = mx.array((rng.normal(size=(1, comp, d)) * 0.8).astype(np.float32)).astype(mx.bfloat16) if with_kv2 else None
    q = mx.array((rng.normal(size=(1, m, h, d)) * 0.7).astype(np.float32)).astype(mx.bfloat16)
    sink = mx.array(rng.normal(size=(h,)).astype(np.float32))
    win = rng.integers(0, n_kv, size=(1, m, w))
    parts = [win]
    if with_kv2:
        parts.append(n_kv + rng.integers(0, comp, size=(1, m, k2)))
    idx = np.concatenate(parts, axis=-1)
    idx[rng.random(idx.shape) < mask_p] = -1
    return q, kv, sink, mx.array(idx.astype(np.int32)), kv2, n_kv


@unittest.skipUnless(HAVE_METAL, "needs a Metal GPU")
class FusedMatchesReference(unittest.TestCase):
    def setUp(self):
        self._g = SA._FUSED_DECODE

    def tearDown(self):
        SA._FUSED_DECODE = self._g

    def _run(self, **kw):
        q, kv, sink, idx, kv2, split = _case(**kw)
        scale = 512 ** -0.5
        SA._FUSED_DECODE = False
        ref = SA.sparse_attn(q, kv, sink, idx, scale, kv2=kv2, split=split if kv2 is not None else None,
                             colsplit=kw["w"] if kv2 is not None else None)
        SA._FUSED_DECODE = True
        got = SA.sparse_attn(q, kv, sink, idx, scale, kv2=kv2, split=split if kv2 is not None else None,
                             colsplit=kw["w"] if kv2 is not None else None)
        mx.eval(ref, got)
        return _np(ref), _np(got), kw

    def _check(self, ref, got, kw):
        self.assertEqual(ref.shape, got.shape)
        self.assertTrue(np.all(np.isfinite(got)), kw)
        same = float(np.mean(ref == got))
        scale = np.maximum(np.abs(ref).max(axis=-1, keepdims=True), 1e-6)
        worst = float(np.max(np.abs(ref - got) / scale))
        self.assertGreaterEqual(same, 0.998, (same, kw))
        self.assertLessEqual(worst, 2 ** -6, (worst, kw))               # <= 2 bf16 ulps (2^-7 each) of the row scale
        return same, worst

    def test_production_geometry(self):
        stats = []
        for seed, m in enumerate((1, 2, 4, 5, 8)):
            for mask_p in (0.0, 0.3, 0.9):
                ref, got, kw = self._run(seed=seed * 11 + int(mask_p * 10), m=m, h=16, w=128, k2=512, mask_p=mask_p)
                stats.append(self._check(ref, got, kw))
        print("identical fraction min %.5f, worst rel dev max %.2e" % (min(s[0] for s in stats), max(s[1] for s in stats)))

    def test_production_head_count_32_and_a_partial_second_head_group(self):
        for h in (32, 24, 17):
            for m in (1, 4):
                ref, got, kw = self._run(seed=h * 3 + m, m=m, h=h, w=128, k2=512, mask_p=0.3)
                self._check(ref, got, kw)

    def test_other_shapes(self):
        for h in (1, 3, 8):
            for (w, k2) in ((37, 100), (128, 7), (5, 512)):
                ref, got, kw = self._run(seed=h * 5 + w, m=4, h=h, w=w, k2=k2, mask_p=0.2)
                self._check(ref, got, kw)

    def test_window_only_layers_without_a_compressed_source(self):
        for m in (1, 4):
            ref, got, kw = self._run(seed=m, m=m, h=16, w=128, k2=0, mask_p=0.25, with_kv2=False)
            self._check(ref, got, kw)

    def test_fully_masked_rows_agree(self):
        q, kv, sink, idx, kv2, split = _case(seed=2, m=4, h=16, w=128, k2=512, mask_p=0.0)
        idx = np.array(idx)
        idx[0, 2, :] = -1
        idx = mx.array(idx)
        scale = 512 ** -0.5
        SA._FUSED_DECODE = False
        ref = SA.sparse_attn(q, kv, sink, idx, scale, kv2=kv2, split=split, colsplit=128)
        SA._FUSED_DECODE = True
        got = SA.sparse_attn(q, kv, sink, idx, scale, kv2=kv2, split=split, colsplit=128)
        mx.eval(ref, got)
        np.testing.assert_array_equal(_np(ref)[0, 2], _np(got)[0, 2])

    def test_unsupported_shapes_and_the_gate_keep_the_reference_path(self):
        q, kv, sink, idx, kv2, split = _case(seed=1, m=4, h=16, w=128, k2=512, mask_p=0.1)
        self.assertTrue(SF.supported(q, kv, kv2, idx))
        self.assertFalse(SF.supported(q.astype(mx.float16), kv, kv2, idx))
        self.assertFalse(SF.supported(q[:, :, :, :256], kv, kv2, idx))
        self.assertFalse(SF.supported(mx.zeros((1, 9, 16, 512), dtype=mx.bfloat16), kv, kv2, idx))
        self.assertFalse(SF.supported(mx.zeros((1, 4, 33, 512), dtype=mx.bfloat16), kv, kv2, idx))
        calls = {"n": 0}
        orig = SF.fused_decode
        SF.fused_decode = lambda *a, **k: (calls.__setitem__("n", calls["n"] + 1), orig(*a, **k))[1]
        try:
            SA._FUSED_DECODE = False
            SA.sparse_attn(q, kv, sink, idx, 0.05, kv2=kv2, split=split, colsplit=128)
            self.assertEqual(calls["n"], 0)
            SA._FUSED_DECODE = True
            SA.sparse_attn(q, kv, sink, idx, 0.05, kv2=kv2, split=split, colsplit=128)
            self.assertEqual(calls["n"], 1)
        finally:
            SF.fused_decode = orig


if __name__ == "__main__":
    unittest.main()