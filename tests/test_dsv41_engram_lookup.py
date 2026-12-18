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
        self.assertIn("[ENGRAM] layers.1.engram.embed.weight arm=5000us/64", out)
        self.assertIn("arm=200us/64", out)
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


class _Rec:
    def __init__(self, name, log):
        self.name, self.log = name, log

    def prefetch(self, hh):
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

    def test_single_table_is_unchanged(self):
        self.layers = _layers(self.log, ids=(1,))
        issue_now, chain_next = B_model.engram_prefetch_plan(self.layers, self.hashes, 4, True)
        self.assertEqual([e.name for e, _ in issue_now], ["t1"])
        self.assertEqual(chain_next, {})


if __name__ == "__main__":
    unittest.main()