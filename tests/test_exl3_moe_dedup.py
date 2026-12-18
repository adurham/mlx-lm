# Copyright © 2026 Adam Durham (hermes-gw)
"""EXL3 MoE decode DEDUP kernels (``EXL3_MOE_DEDUP``): bit-identity against the stock A2 / B2 kernels. Metal only (skipped elsewhere).

A small layer with the production structure (stacked [gate|up] trellis, per-expert sign vectors, silu_clamp, codebook mul1, hidden a multiple of 128) is called with
index sets that exercise every leader/follower shape: no shared expert, partial overlap between adjacent rows, every row on the same experts, the same expert in
non-adjacent rows only, 2 / 3 / 4 rows. The dedup output must equal the stock output BIT FOR BIT for each of the A-only (default), B-only and A+B variants, and the
engine dispatch (``_decode_fused2``) must route to it only for 2..DEDUP_NR rows.
"""

from __future__ import annotations

import unittest

import numpy as np
import mlx.core as mx

from mlx_lm.models.exl3 import exl3_moe as M
from mlx_lm.models.exl3.ref.codebook import CodebookMode

HAVE_METAL = bool(mx.metal.is_available())
D, H, E, K = 512, 256, 24, 3


def _glu(seed: int = 0):
    mx.random.seed(seed)
    rnd = lambda shape: mx.random.randint(0, 65536, shape).astype(mx.uint16)          # noqa: E731
    sign = lambda shape: (mx.random.randint(0, 2, shape) * 2 - 1).astype(mx.float16)  # noqa: E731
    g = M.EXL3SwitchGLU(
        gu_trellis=rnd((D // 16, E * 2 * (H // 16), K * 16)), gu_suh=sign((E, 2, D)), gu_svh=sign((E, 2 * H)),
        dn_trellis=rnd((H // 16, E * (D // 16), K * 16)), dn_suh=sign((E, H)), dn_svh=sign((E, D)),
        k=K, cb=CodebookMode.MUL1, activation="silu_clamp")
    mx.eval(g._gu_trellis, g._gu_suh, g._gu_svh, g._dn_trellis, g._dn_suh, g._dn_svh)
    return g


def _sets(rng, rows: int, kk: int = 6):
    out = []
    out.append(np.array([rng.choice(E, kk, replace=False) for _ in range(rows)], dtype=np.int32))        # mostly disjoint
    base = rng.choice(E, kk, replace=False)
    out.append(np.tile(base.astype(np.int32), (rows, 1)))                                                  # every row the same experts (order shuffled below)
    out[-1] = np.array([rng.permutation(base) for _ in range(rows)], dtype=np.int32)
    prev = rng.choice(E, kk, replace=False)
    sets = [prev]
    for _ in range(1, rows):                                                                               # adjacent rows share ~half their experts
        row = [e for e in prev if rng.random() < 0.5]
        while len(row) < kk:
            e = int(rng.integers(E))
            if e not in row:
                row.append(e)
        sets.append(np.array(rng.permutation(row)))
        prev = sets[-1]
    out.append(np.array(sets, dtype=np.int32))
    far = np.array([rng.choice(E, kk, replace=False) for _ in range(rows)], dtype=np.int32)
    far[rows - 1, 0] = far[0, 0]                                                                           # the same expert in the first and last row only
    if rows > 2:
        for r in range(1, rows - 1):
            while far[0, 0] in far[r]:
                far[r] = rng.choice(E, kk, replace=False)
    out.append(far)
    return out


@unittest.skipUnless(HAVE_METAL, "needs a Metal GPU")
class DedupBitIdentity(unittest.TestCase):
    def setUp(self) -> None:
        self._parts = M._DEDUP_PARTS
        self.glu = _glu()

    def tearDown(self) -> None:
        M._DEDUP_PARTS = self._parts

    def test_bit_identical_for_every_part_and_overlap(self) -> None:
        rng = np.random.default_rng(3)
        for parts in ("a", "b", "ab"):
            M._DEDUP_PARTS = parts
            for rows in (2, 3, 4):
                x = (mx.random.normal((rows, D)) * 0.5).astype(mx.float16)
                for idx_np in _sets(rng, rows):
                    idx = mx.array(idx_np)
                    ref = self.glu._decode_fused2(x, idx)
                    got = self.glu._decode_fused2_dedup(x, idx)
                    mx.eval(ref, got)
                    self.assertTrue(bool(mx.all(ref.view(mx.uint16) == got.view(mx.uint16))), (parts, rows, idx_np.tolist()))

    def test_every_slot_is_written(self) -> None:
        """No slot may be left uninitialised: a follower is served by its leader, a leader by itself (all outputs finite and non-zero rows)."""
        rng = np.random.default_rng(5)
        x = (mx.random.normal((4, D)) * 0.5).astype(mx.float16)
        for idx_np in _sets(rng, 4):
            y = self.glu._decode_fused2_dedup(x, mx.array(idx_np))
            mx.eval(y)
            a = np.array(y.astype(mx.float32))
            self.assertTrue(np.isfinite(a).all())
            self.assertTrue((np.abs(a).sum(axis=-1) > 0).all(), "a slot was never written")

    def test_dispatch_only_for_the_supported_row_counts(self) -> None:
        calls = []
        real = self.glu._decode_fused2_dedup
        self.glu._decode_fused2_dedup = lambda x, i: (calls.append(int(i.shape[0])), real(x, i))[1]
        old = M._MOE_DEDUP
        M._MOE_DEDUP = True
        try:
            rng = np.random.default_rng(7)
            for rows in (1, 2, 4, 5):
                x = (mx.random.normal((rows, D)) * 0.5).astype(mx.float16)
                idx = mx.array(np.array([rng.choice(E, 6, replace=False) for _ in range(rows)], dtype=np.int32))
                mx.eval(self.glu._decode_fused2(x, idx))
            self.assertEqual(calls, [2, 4], "the dedup path serves 2..EXL3_MOE_DEDUP_ROWS rows only")
        finally:
            M._MOE_DEDUP = old


if __name__ == "__main__":
    unittest.main()
