# LOCAL ADDITION (not vendored).
"""Decode / verify column-split gather of the sparse attention (``DSV41_SPARSE_DECODE_COLSPLIT``).

At decode the caller declares the column layout [window block | compressed top-k block]; each column is then gathered from ITS source once, instead of gathering both sources in full
and selecting with ``where``. Pinned here: the output is BIT-IDENTICAL to the where-select path, including -1 mask pads in either block, all-masked rows and uneven blocks, and the
gate switches the path (the declared boundary is only honoured for m <= the fence and when it lies strictly inside the key columns).
"""
import unittest

import mlx.core as mx
import numpy as np

from mlx_lm.models.deepseek_v41 import sparse_attention as SA


def _np(a: mx.array) -> np.ndarray:
    return np.array(a.astype(mx.float32) if a.dtype == mx.bfloat16 else a)


def _case(seed: int, m: int, w: int, k2: int, mask_p: float, d: int = 64, h: int = 4, wp: int = 5, comp: int = 40):
    rng = np.random.default_rng(seed)
    n_kv = wp + m                                   # window rows + this chunk = ``split``
    kv = mx.array(rng.normal(size=(1, n_kv, d)).astype(np.float32)).astype(mx.bfloat16)
    kv2 = mx.array(rng.normal(size=(1, comp, d)).astype(np.float32)).astype(mx.bfloat16)
    q = mx.array(rng.normal(size=(1, m, h, d)).astype(np.float32)).astype(mx.bfloat16)
    sink = mx.array(rng.normal(size=(h,)).astype(np.float32))
    win = rng.integers(0, n_kv, size=(1, m, w))
    cmp_ = n_kv + rng.integers(0, comp, size=(1, m, k2))
    for a in (win, cmp_):
        a[rng.random(a.shape) < mask_p] = -1
    idx = mx.array(np.concatenate([win, cmp_], axis=-1).astype(np.int32))
    return q, kv, sink, idx, kv2, n_kv


class DecodeColsplit(unittest.TestCase):
    def setUp(self) -> None:
        self._g = SA._DECODE_COLSPLIT

    def tearDown(self) -> None:
        SA._DECODE_COLSPLIT = self._g

    def _both(self, **kw):
        q, kv, sink, idx, kv2, split = _case(**kw)
        w = kw["w"]
        SA._DECODE_COLSPLIT = False
        ref = SA.sparse_attn(q, kv, sink, idx, 0.125, kv2=kv2, split=split, colsplit=w)
        SA._DECODE_COLSPLIT = True
        got = SA.sparse_attn(q, kv, sink, idx, 0.125, kv2=kv2, split=split, colsplit=w)
        mx.eval(ref, got)
        return ref, got

    def test_bit_identical_to_the_where_select_path(self) -> None:
        for seed in range(6):
            for m in (1, 2, 4, 5, 16):
                for mask_p in (0.0, 0.25, 0.9):
                    ref, got = self._both(seed=seed * 7 + m, m=m, w=8, k2=24, mask_p=mask_p)
                    self.assertEqual(ref.dtype, got.dtype)
                    np.testing.assert_array_equal(_np(ref), _np(got), err_msg=f"seed={seed} m={m} mask={mask_p}")

    def test_an_all_masked_row_and_odd_block_widths(self) -> None:
        q, kv, sink, idx, kv2, split = _case(seed=3, m=4, w=6, k2=11, mask_p=0.0)
        idx = np.array(idx)
        idx[0, 1, :] = -1                                            # a fully masked row
        idx = mx.array(idx)
        SA._DECODE_COLSPLIT = False
        ref = SA.sparse_attn(q, kv, sink, idx, 0.125, kv2=kv2, split=split, colsplit=6)
        SA._DECODE_COLSPLIT = True
        got = SA.sparse_attn(q, kv, sink, idx, 0.125, kv2=kv2, split=split, colsplit=6)
        mx.eval(ref, got)
        np.testing.assert_array_equal(_np(ref), _np(got))

    def test_the_gate_switches_the_path_and_bad_boundaries_are_ignored(self) -> None:
        q, kv, sink, idx, kv2, split = _case(seed=1, m=4, w=8, k2=16, mask_p=0.2)
        calls = {"cols": 0}
        orig = SA._gather_cols

        def spy(*a, **k):
            calls["cols"] += 1
            return orig(*a, **k)

        SA._gather_cols = spy
        try:
            SA._DECODE_COLSPLIT = True
            SA.sparse_attn(q, kv, sink, idx, 0.125, kv2=kv2, split=split, colsplit=8)
            self.assertEqual(calls["cols"], 1)
            for bad in (None, 0, 24, 99):                            # not declared / not strictly inside the 24 columns
                calls["cols"] = 0
                SA.sparse_attn(q, kv, sink, idx, 0.125, kv2=kv2, split=split, colsplit=bad)
                self.assertEqual(calls["cols"], 0, bad)
            calls["cols"] = 0
            SA._DECODE_COLSPLIT = False
            SA.sparse_attn(q, kv, sink, idx, 0.125, kv2=kv2, split=split, colsplit=8)
            self.assertEqual(calls["cols"], 0)
        finally:
            SA._gather_cols = orig


if __name__ == "__main__":
    unittest.main()
