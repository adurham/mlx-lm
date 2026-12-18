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
        B._ENGRAM_STATS, B._ENGRAM_AB = 4, [5000, 200]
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
        self.assertIn("[ENGRAM] layers.1.engram.embed.weight arm=5000us", out)
        self.assertIn("arm=200us", out)
        self.assertIn("hit=", out)
        # blocks of 8 forwards: 32 decode forwards = 2 blocks per arm
        self.assertEqual(self.tbl._stats[0]["calls"], 16)
        self.assertEqual(self.tbl._stats[1]["calls"], 16)

    def test_prefill_sized_calls_are_not_counted(self):
        B._ENGRAM_STATS, B._ENGRAM_AB = 1, [5000, 200]
        ids = np.random.default_rng(1).integers(0, ROWS, size=(1, 40, 4)).astype(np.int64)
        with redirect_stderr(io.StringIO()):
            self.tbl.prefetch(ids)
            self.tbl(ids)
        self.assertFalse(self.tbl.__dict__.get("_stats"))

    def test_unprefetched_lookup_is_read_synchronously(self):
        ids = np.array([[[3, 4, 3, 4]]], dtype=np.int64)
        np.testing.assert_array_equal(np.array(self.tbl(ids)), self._expect(ids))


if __name__ == "__main__":
    unittest.main()