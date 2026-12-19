"""LazyEngramTable: the prefetch/lookup path, its decode stats and the switch-interval A/B arms (profiling knobs), on a synthetic table file.

The reference dequantisation is recomputed in numpy from the same bytes, so a stats / A/B change can never alter what the lookup returns."""
import io
import os
import sys
import tempfile
import unittest
from contextlib import redirect_stderr

import mlx.core as mx
import numpy as np

from mlx_lm.models.deepseek_v41 import exl3_build as B
from mlx_lm.models.deepseek_v41 import model as B_model

ROWS, WW = 300, 64                 # weight bytes per row (fp8 elements); one scale byte per 32 elements
WS = WW // 32


class _Shard:
    def __init__(self, fd, header):
        self._fd, self.header, self.base = fd, header, 0

    def _open(self):
        return self._fd


class _Ck:
    def __init__(self, fd, header):
        self._sh, self._h = _Shard(fd, header), header

    def header(self, name):
        return self._h[name]

    def _shard(self, name):
        return self._sh


def _fp8_ref(w_u8: np.ndarray) -> np.ndarray:
    return np.array(mx.from_fp8(mx.array(w_u8), mx.float32))


class EngramLookup(unittest.TestCase):
    def setUp(self):
        rng = np.random.default_rng(3)
        # e4m3 bytes without the NaN encodings (0x7f / 0xff) so the comparison is exact
        self.w = rng.integers(0, 0x70, size=(ROWS, WW), dtype=np.uint8)
        self.s = rng.integers(120, 134, size=(ROWS, WS), dtype=np.uint8)
        self.f = tempfile.NamedTemporaryFile(delete=False)
        self.f.write(self.w.tobytes() + self.s.tobytes()); self.f.flush()
        self.fd = os.open(self.f.name, os.O_RDONLY)
        hdr = {"layers.1.engram.embed.weight": {"data_offsets": [0, ROWS * WW], "shape": [ROWS, WW]},
               "layers.1.engram.embed.scale": {"data_offsets": [ROWS * WW, ROWS * (WW + WS)], "shape": [ROWS, WS]}}
        self.tbl = B.LazyEngramTable(_Ck(self.fd, hdr), 1)
        self._save = (B._ENGRAM_STATS, list(B._ENGRAM_AB), dict(B._AB), sys.getswitchinterval())

    def tearDown(self):
        B._ENGRAM_STATS, B._ENGRAM_AB = self._save[0], self._save[1]
        B._AB.clear(); B._AB.update(self._save[2])
        sys.setswitchinterval(self._save[3])
        os.close(self.fd); os.unlink(self.f.name)

    def _expect(self, ids):
        rows = _fp8_ref(self.w).reshape(ROWS, -1, 32) * np.power(2.0, self.s.astype(np.float32) - 127)[..., None]
        return rows.reshape(ROWS, WW)[ids]

    def test_prefetched_lookup_matches_reference(self):
        ids = np.array([[[5, 17, 5, 299], [0, 1, 2, 5]]], dtype=np.int64)         # [b=1, n=2, cols=4]
        self.tbl.prefetch(ids)
        got = np.array(self.tbl(ids))
        self.assertEqual(got.shape, ids.shape + (WW,))
        np.testing.assert_array_equal(got, self._expect(ids))

    def test_stats_and_ab_do_not_change_the_result_and_rotate_arms(self):
        B._ENGRAM_STATS, B._ENGRAM_AB = 4, [(5000, 0), (200, 0)]
        B._AB.update({"n": 0, "arm": 0, "leader": None})
        rng = np.random.default_rng(9)
        err = io.StringIO()
        seen_intervals = set()
        with redirect_stderr(err):
            for step in range(32):
                ids = rng.integers(0, ROWS, size=(1, 4, 8)).astype(np.int64)
                self.tbl.prefetch(ids)
                seen_intervals.add(int(round(sys.getswitchinterval() * 1e6 / 10.0)) * 10)     # CPython truncates to whole microseconds (200 -> 199)
                np.testing.assert_array_equal(np.array(self.tbl(ids)), self._expect(ids))
        self.assertEqual(seen_intervals, {5000, 200})
        out = err.getvalue()
        self.assertIn("[ENGRAM] layers.1.engram.embed.weight arm=5000us/16", out)
        self.assertIn("arm=200us/16", out)
        self.assertIn("hit=", out)
        # blocks of 8 forwards: 32 decode forwards = 2 blocks per arm
        self.assertEqual(self.tbl._stats[0]["calls"], 16)
        self.assertEqual(self.tbl._stats[1]["calls"], 16)

    def test_prefill_sized_calls_are_not_counted(self):
        B._ENGRAM_STATS, B._ENGRAM_AB = 1, [(5000, 0), (200, 0)]
        ids = np.random.default_rng(1).integers(0, ROWS, size=(1, 40, 4)).astype(np.int64)
        with redirect_stderr(io.StringIO()):
            self.tbl.prefetch(ids)
            self.tbl(ids)
        self.assertFalse(self.tbl.__dict__.get("_stats"))

    def test_unprefetched_lookup_is_read_synchronously(self):
        ids = np.array([[[3, 4, 3, 4]]], dtype=np.int64)
        np.testing.assert_array_equal(np.array(self.tbl(ids)), self._expect(ids))


class AdviseRead(EngramLookup):
    """The urgent (first-table, decode-sized) read: advise every row, then plain preadv in the calling thread."""

    def setUp(self):
        super().setUp()
        self._adv = (B._ENGRAM_ADVISE, B._ADVISE)

    def tearDown(self):
        B._ENGRAM_ADVISE, B._ADVISE = self._adv
        super().tearDown()

    def test_urgent_prefetch_reads_in_the_caller_and_matches_the_reference(self):
        ids = np.array([[[5, 17, 5, 299], [0, 1, 2, 5]]], dtype=np.int64)
        self.tbl.prefetch(ids, urgent=True)
        self.assertIsNone(self.tbl._pending[2])                    # no pool future: read in __call__
        np.testing.assert_array_equal(np.array(self.tbl(ids)), self._expect(ids))

    def test_the_advice_is_issued_for_every_row_of_both_tensors(self):
        calls = []
        B._ADVISE = lambda fd, off, ln: calls.append((off, ln))
        ids = np.array([[[3, 4, 3, 4]]], dtype=np.int64)           # unique rows: 3, 4
        self.tbl.prefetch(ids, urgent=True)
        self.assertEqual(sorted(calls), sorted([(3 * WW, WW), (4 * WW, WW), (ROWS * WW + 3 * WS, WS), (ROWS * WW + 4 * WS, WS)]))
        np.testing.assert_array_equal(np.array(self.tbl(ids)), self._expect(ids))

    def test_falls_back_to_the_pool_when_advice_is_unavailable_fails_or_is_off(self):
        ids = np.array([[[7, 8, 9, 7]]], dtype=np.int64)
        for name in ("none", "oserror", "off"):
            if name == "none":
                B._ADVISE = None
            elif name == "oserror":
                def bad(fd, off, ln):
                    raise OSError("EINVAL")
                B._ADVISE = bad
            else:
                B._ENGRAM_ADVISE = False
            self.tbl.prefetch(ids, urgent=True)
            self.assertIsNotNone(self.tbl._pending[2], name)       # a pool future
            np.testing.assert_array_equal(np.array(self.tbl(ids)), self._expect(ids))

    def test_non_urgent_and_prefill_sized_use_the_pool(self):
        ids = np.array([[[1, 2, 3, 4]]], dtype=np.int64)
        self.tbl.prefetch(ids)                                      # not urgent
        self.assertIsNotNone(self.tbl._pending[2])
        self.tbl(ids)
        big = np.random.default_rng(2).integers(0, ROWS, size=(1, 40, 4)).astype(np.int64)
        self.tbl.prefetch(big, urgent=True)                         # more than 16 rows
        self.assertIsNotNone(self.tbl._pending[2])
        self.tbl(big)

    def test_stats_count_the_advised_calls(self):
        B._ENGRAM_STATS = 2
        ids = np.array([[[1, 2, 3, 4]]], dtype=np.int64)
        with redirect_stderr(io.StringIO()) as err:
            for _ in range(4):
                self.tbl.prefetch(ids, urgent=True)
                self.tbl(ids)
        self.assertEqual(self.tbl._stats[-1]["adv"], 4)
        self.assertIn("adv=", err.getvalue())


class _Rec:
    def __init__(self, name, log):
        self.name, self.log = name, log

    def prefetch(self, hh, urgent=False):
        self.log.append(("prefetch", self.name))


def _layers(log, ids=(1, 14, 22), n_layers=24):
    from types import SimpleNamespace as NS
    out = []
    for lid in range(n_layers):
        if lid in ids:
            out.append(NS(engram=NS(embed=_Rec("t%d" % lid, log), layer_hash_index=ids.index(lid))))
        else:
            out.append(NS(engram=None))
    return out


class PrefetchPlan(unittest.TestCase):
    def setUp(self):
        self.log = []
        self.layers = _layers(self.log)
        self.hashes = np.zeros((1, 4, 3, 5), dtype=np.int64)

    def _run(self, n, enabled):
        issue_now, chain_next = B_model.engram_prefetch_plan(self.layers, self.hashes, n, enabled)
        for emb, hh in issue_now:
            emb.prefetch(hh)
        order = []
        for layer in self.layers:                    # the consumption loop of Model._forward
            if layer.engram is None:
                continue
            order.append(("use", layer.engram.embed.name))
            self.log.append(order[-1])
            nxt = chain_next.get(id(layer.engram.embed)) if chain_next else None
            if nxt is not None:
                nxt[0].prefetch(nxt[1])
        return issue_now, chain_next

    def test_decode_chains_the_tables_and_each_is_prefetched_before_its_use(self):
        issue_now, chain_next = self._run(4, True)
        self.assertEqual([e.name for e, _ in issue_now], ["t1"])
        self.assertEqual(len(chain_next), 2)
        self.assertEqual(self.log, [("prefetch", "t1"), ("use", "t1"), ("prefetch", "t14"), ("use", "t14"), ("prefetch", "t22"), ("use", "t22")])

    def test_prefill_and_disabled_keep_the_all_at_once_shape(self):
        for n, enabled in ((40, True), (4, False)):
            self.log.clear()
            issue_now, chain_next = self._run(n, enabled)
            self.assertEqual([e.name for e, _ in issue_now], ["t1", "t14", "t22"])
            self.assertEqual(chain_next, {})
            self.assertEqual(self.log[:3], [("prefetch", "t1"), ("prefetch", "t14"), ("prefetch", "t22")])

    def test_prefill_chain_flag_chains_a_prefill_forward_too(self):
        """DSV41_ENGRAM_CHAIN_PREFILL=1: a 1826-row prefill reads the first table alone and the next one right after the first is consumed (default off = the all-at-once test above)."""
        old = B_model._ENGRAM_CHAIN_PREFILL
        B_model._ENGRAM_CHAIN_PREFILL = True
        try:
            issue_now, chain_next = self._run(40, True)
            self.assertEqual([e.name for e, _ in issue_now], ["t1"])
            self.assertEqual(len(chain_next), 2)
            self.assertEqual(self.log, [("prefetch", "t1"), ("use", "t1"), ("prefetch", "t14"), ("use", "t14"), ("prefetch", "t22"), ("use", "t22")])
            self.log.clear()
            issue_now, chain_next = self._run(40, False)                  # DSV41_ENGRAM_CHAIN=0 still wins
            self.assertEqual([e.name for e, _ in issue_now], ["t1", "t14", "t22"])
            self.assertEqual(chain_next, {})
        finally:
            B_model._ENGRAM_CHAIN_PREFILL = old

    def test_single_table_is_unchanged(self):
        self.layers = _layers(self.log, ids=(1,))
        issue_now, chain_next = B_model.engram_prefetch_plan(self.layers, self.hashes, 4, True)
        self.assertEqual([e.name for e, _ in issue_now], ["t1"])
        self.assertEqual(chain_next, {})


class PrefillRead(EngramLookup):
    """Prefill-sized lookups: the optional advise-ahead and the stall log never change what is returned."""

    def setUp(self):
        super().setUp()
        self._pf_save = (B._ADVISE_PREFILL, B._PF_LOG, B._ADVISE_MAX_ROWS)

    def tearDown(self):
        B._ADVISE_PREFILL, B._PF_LOG, B._ADVISE_MAX_ROWS = self._pf_save
        super().tearDown()

    def _ids(self):
        return np.random.default_rng(5).integers(0, ROWS, size=(1, 40, 6)).astype(np.int64)      # n = 40 > 16: a prefill-sized lookup

    def test_advise_ahead_and_stall_log_leave_the_values_alone(self):
        ids = self._ids()
        for advise in (False, True):
            B._ADVISE_PREFILL, B._PF_LOG, B._ADVISE_MAX_ROWS = advise, True, 8
            err = io.StringIO()
            with redirect_stderr(err):
                self.tbl.prefetch(ids)
                got = np.array(self.tbl(ids))
            np.testing.assert_array_equal(got, self._expect(ids))
            out = err.getvalue()
            self.assertEqual(out.count("[ENGRAM-PF] layers.1.engram.embed.weight rows="), 1)
            self.assertIn("wait_ms=", out)
            self.assertIn("read_ms=", out)

    def test_nocache_flag_never_changes_the_values(self):
        ids = self._ids()
        save = (B._NOCACHE, set(B._NOCACHE_DONE))
        try:
            B._NOCACHE = True
            B._NOCACHE_DONE.clear()
            self.tbl.prefetch(ids)
            np.testing.assert_array_equal(np.array(self.tbl(ids)), self._expect(ids))
            self.assertIn(self.fd, B._NOCACHE_DONE)                       # applied once per descriptor (rejected silently off macOS)
        finally:
            B._NOCACHE, = (save[0],)
            B._NOCACHE_DONE.clear(); B._NOCACHE_DONE.update(save[1])

    def test_c_gather_returns_the_same_bytes_as_the_python_loop(self):
        ids = self._ids()
        save = B._CGATHER
        try:
            B._CGATHER = True
            if B._cgather_lib() is None:
                self.skipTest("no C compiler on this host")
            self.tbl.prefetch(ids)
            np.testing.assert_array_equal(np.array(self.tbl(ids)), self._expect(ids))            # prefill-sized (n=40), through the C path
            uniq = np.unique(ids.reshape(-1))
            B._CGATHER = False
            w_py, s_py = self.tbl._read(uniq)
            B._CGATHER = True
            w_c, s_c = self.tbl._read(uniq)
            np.testing.assert_array_equal(w_py, w_c)
            np.testing.assert_array_equal(s_py, s_c)
            self.assertEqual(w_c.shape, w_py.shape)
        finally:
            B._CGATHER = save

    def test_c_gather_is_off_by_default(self):
        self.assertFalse(B._CGATHER)

    def test_log_is_silent_by_default_and_for_decode_sized_lookups(self):
        B._PF_LOG = False
        err = io.StringIO()
        with redirect_stderr(err):
            self.tbl.prefetch(self._ids())
            self.tbl(self._ids())
        self.assertEqual(err.getvalue(), "")
        B._PF_LOG = True
        ids = np.array([[[3, 4, 3, 4]]], dtype=np.int64)                                         # n = 1: decode-sized
        with redirect_stderr(err):
            self.tbl.prefetch(ids)
            self.tbl(ids)
        self.assertNotIn("[ENGRAM-PF]", err.getvalue())


if __name__ == "__main__":
    unittest.main()