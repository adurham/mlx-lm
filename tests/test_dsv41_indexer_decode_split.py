# LOCAL ADDITION (not vendored).
"""Decode / verify query-row split of the indexer (``DSV41_INDEXER_QSPLIT_DECODE``).

Both TP ranks used to run the identical indexer for every verify row. With the split each rank handles ``ceil(n/2)`` rows (``query_band``) and one small padded all_sum per
index layer rebuilds the full selection. Pinned here, through the REAL ``Indexer.__call__`` for the three index roles (owner, candidate source, consumer):

* ``query_band`` -- two disjoint, ordered bands that cover [0, n) for 2 <= n <= 16, None for n = 1 / n > 16 / flag off / no group / a 1-rank group;
* EXACTNESS -- rank 0's rows ++ rank 1's rows == the replicated run's rows, bit for bit, with the candidate gather on / off, the tiled and untiled routes and (Metal) the
  fused score kernel on / off, for uneven splits too (n = 3, 5);
* one exchange (``_reconstruct_rows``) per index layer, never more.

The exchange itself is monkeypatched to the identity (the test compares the BAND rows against the replicated rows); its all_sum is the prefill split's, already covered.

Run (mlx-lm worktree root; the fused cases need a Mac with a GPU and are skipped elsewhere):

    PYTHONPATH=$PWD <venv>/bin/python -m pytest tests/test_dsv41_indexer_decode_split.py -q
"""

from __future__ import annotations

import unittest

import numpy as np

from mlx_lm.models.deepseek_v41 import indexer as IX
from mlx_lm.models.deepseek_v41.model import SharedState

from test_dsv41_indexer_fused import HAVE_METAL, _Fixture, _args, _call, _indexer, _inputs


class _Group:
    def __init__(self, rank: int, size: int = 2) -> None:
        self._r, self._s = rank, size

    def rank(self) -> int:
        return self._r

    def size(self) -> int:
        return self._s


class QueryBandTest(unittest.TestCase):
    def setUp(self) -> None:
        self._saved = (IX._QSPLIT_DECODE, IX._QSPLIT)
        IX._QSPLIT_DECODE, IX._QSPLIT = True, False

    def tearDown(self) -> None:
        IX._QSPLIT_DECODE, IX._QSPLIT = self._saved

    def test_two_disjoint_ordered_bands_cover_the_rows(self) -> None:
        for n in range(2, 17):
            b0, b1 = IX.query_band(n, _Group(0)), IX.query_band(n, _Group(1))
            self.assertIsNotNone(b0)
            self.assertIsNotNone(b1)
            self.assertEqual(b0[0], 0)
            self.assertEqual(b0[1], b1[0], n)
            self.assertEqual(b1[1], n)
            self.assertGreater(b0[1] - b0[0], 0)
            self.assertGreater(b1[1] - b1[0], 0)
            self.assertLessEqual(abs((b0[1] - b0[0]) - (b1[1] - b1[0])), 1)

    def test_no_band_outside_the_decode_regime(self) -> None:
        self.assertIsNone(IX.query_band(1, _Group(0)))
        self.assertIsNone(IX.query_band(17, _Group(0)))          # prefill-sized rows keep the prefill rule (flag off here)
        self.assertIsNone(IX.query_band(4, None))
        self.assertIsNone(IX.query_band(4, _Group(0, size=1)))
        self.assertIsNone(IX.query_band(4, _Group(0, size=4)))
        IX._QSPLIT_DECODE = False
        self.assertIsNone(IX.query_band(4, _Group(0)))


class DecodeSplitExactness(_Fixture):
    def setUp(self) -> None:
        super().setUp()
        self._extra = (IX._QSPLIT_DECODE, IX._reconstruct_rows, IX._FUSED_SCORE, IX._CAND_GATHER)
        IX._QSPLIT_DECODE = True
        self.exchanges = 0

        def _identity(banded, n_full, lo, hi, group):
            self.exchanges += 1
            return banded

        IX._reconstruct_rows = _identity

    def tearDown(self) -> None:
        IX._QSPLIT_DECODE, IX._reconstruct_rows, IX._FUSED_SCORE, IX._CAND_GATHER = self._extra
        super().tearDown()

    def _run(self, *, n: int, nb: int, seed: int, band, fused: bool, gather: bool, tiled: bool):
        args = _args()
        src, cons = _indexer(args, 0, seed), _indexer(args, 1, seed + 1)
        plain = _indexer(_args(candidate_source_layer=-1), 0, seed + 2)
        inp = _inputs(seed, args, n=n, nb=nb)
        IX._FUSED_SCORE, IX._CAND_GATHER = fused, gather
        self.route(tiled)
        kw = {} if band is None else {"band": band, "group": _Group(0)}
        sh = SharedState()
        out = {"src": _call(src, inp, sh, **kw), "cons": _call(cons, inp, sh, **kw),
               "plain": _call(plain, inp, SharedState(), **kw)}
        return out

    def _check(self, *, n: int, nb: int, seed: int, fused: bool, gather: bool, tiled: bool) -> None:
        rep = self._run(n=n, nb=nb, seed=seed, band=None, fused=fused, gather=gather, tiled=tiled)
        self.exchanges = 0
        b0, b1 = IX.query_band(n, _Group(0)), IX.query_band(n, _Group(1))
        r0 = self._run(n=n, nb=nb, seed=seed, band=b0, fused=fused, gather=gather, tiled=tiled)
        r1 = self._run(n=n, nb=nb, seed=seed, band=b1, fused=fused, gather=gather, tiled=tiled)
        self.assertEqual(self.exchanges, 6)                         # 3 index layers x 2 ranks: one exchange per layer
        for role in ("src", "cons", "plain"):
            np.testing.assert_array_equal(np.concatenate([r0[role], r1[role]], axis=1), rep[role],
                                          err_msg=f"{role} n={n} nb={nb} fused={fused} gather={gather} tiled={tiled}")

    def test_rows_equal_the_replicated_run_reference_path(self) -> None:
        for n in (2, 3, 4, 5, 16):
            for gather in (False, True):
                for tiled in (False, True):
                    self._check(n=n, nb=4096, seed=n * 7 + 1, fused=False, gather=gather, tiled=tiled)

    @unittest.skipUnless(HAVE_METAL, "needs a Metal GPU")
    def test_rows_equal_the_replicated_run_fused_kernel(self) -> None:
        for n in (2, 3, 4, 5):
            for gather in (False, True):
                self._check(n=n, nb=70001, seed=n * 11 + 3, fused=True, gather=gather, tiled=False)


if __name__ == "__main__":
    unittest.main()
