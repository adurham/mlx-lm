# Copyright © 2026 Adam Durham (hermes-gw)
"""Fused small-n index scoring kernel (``DSV41_INDEXER_FUSED_SCORE``): Metal only (skipped elsewhere).

1. KERNEL -- ``indexer_fused.scores`` equals the reference expression to fp32 summation-order noise (max rel diff < 1e-5) and picks the same top-512 positions, for
   n in 1..6, pools that are / are not a multiple of 8 (the < 8-key tail goes through the reference), and a pool slice that does not start at a buffer boundary.
2. INDEXER -- through the REAL ``Indexer.__call__`` (production head geometry, 32 heads x 128, bf16 keys), gate on == gate off for the plain owner, the candidate
   source (rows AND published block mask) and a consumer, on the untiled and the tiled-by-budget route, with and without the candidate gather.
3. DEFAULTS / FALLBACKS -- gate off by default; fp32 keys, a prefill-sized n, a band and a small pool keep the reference path.

Run (mlx-lm worktree root, on a Mac with a GPU):

    PYTHONPATH=$PWD <venv>/bin/python -m pytest tests/test_dsv41_indexer_fused.py -q
"""

from __future__ import annotations

import unittest
from typing import Any

import numpy as np
import mlx.core as mx

from mlx_lm.models.deepseek_v41 import indexer as IX
from mlx_lm.models.deepseek_v41 import indexer_fused as F
from mlx_lm.models.deepseek_v41.config import ModelArgs
from mlx_lm.models.deepseek_v41.model import SharedState

HAVE_METAL = F.available()
_KNOBS = ("_FUSED_SCORE", "_FUSED_MIN_NB", "_CAND_GATHER", "_CAND_GATHER_MIN_NB", "_TILE", "_TILE_BUDGET", "_TILE_MIN_NB", "_TILE_FORCE",
          "_HIER", "_QSPLIT", "_L2_FULL", "_SMALLN_ROW_BF16", "_SMALLN_WIDE_TILE", "_TILED_IMPL", "_FENCE_MIN_ROWS")


def _args(**over: Any) -> ModelArgs:
    base: dict[str, Any] = dict(
        dim=256, n_layers=3, n_heads=4, head_dim=64, rope_head_dim=16, q_lora_rank=128, o_lora_rank=32, o_groups=4, window_size=8,
        compress_ratios=(2, 2, 2), kv_source_layers=(0,), index_source_layers=(0, 1), index_n_heads=32, index_head_dim=128, index_topk=64,
        max_seq_len=1 << 20, candidate_source_layer=0, candidate_topk_blocks=64, candidate_block_size=8)
    base.update(over)
    return ModelArgs(**base)


def _indexer(args: ModelArgs, layer_id: int, seed: int) -> IX.Indexer:
    mx.random.seed(seed)
    idx = IX.Indexer(args, layer_id)
    mx.eval(idx.parameters())
    return idx


def _inputs(seed: int, args: ModelArgs, *, n: int, nb: int, key_dtype=mx.bfloat16):
    mx.random.seed(seed)
    x = mx.random.normal((1, n, args.dim)).astype(mx.bfloat16)
    qr = mx.random.normal((1, n, args.q_lora_rank)).astype(mx.bfloat16)
    k = (mx.random.normal((1, nb, args.index_head_dim)) * 0.5).astype(key_dtype)
    fv = mx.array([1.0 - 0.99 * i / 7 for i in range(args.rope_head_dim // 2)], dtype=mx.float32)
    mx.eval(x, qr, k, fv)
    return x, qr, 2 * nb - n, fv, k


def _call(idx: IX.Indexer, inp, shared: SharedState, **kw) -> np.ndarray:
    x, qr, sp, fv, ik = inp
    out = idx(x, qr, sp, 0, fv, ik, shared, **kw)
    mx.eval(out)
    return np.array(out)


@unittest.skipUnless(HAVE_METAL, "needs a Metal GPU")
class KernelTest(unittest.TestCase):
    def test_matches_reference(self) -> None:
        for n in (1, 2, 4, 5, 6):
            for nb in (4096, 65531, 65536 + 24, 100003):
                mx.random.seed(n * 31 + nb)
                q = mx.random.normal((n, 32, 128)).astype(mx.bfloat16)
                k = (mx.random.normal((nb, 128)) * 0.5).astype(mx.bfloat16)
                w = mx.random.uniform(shape=(n, 32)) * 0.1
                ref = F.reference(q, k, w)
                got = F.scores(q, k, w)
                mx.eval(ref, got)
                self.assertEqual(tuple(got.shape), (n, nb))
                rel = float(mx.max(mx.abs(got - ref) / (mx.abs(ref) + 1e-3)))
                self.assertLess(rel, 1e-5, (n, nb))
                kk = 512 if nb > 4096 else 64
                ia = mx.sort(mx.argpartition(-ref, kk - 1, axis=-1)[..., :kk], axis=-1)
                ib = mx.sort(mx.argpartition(-got, kk - 1, axis=-1)[..., :kk], axis=-1)
                self.assertTrue(bool(mx.all(ia == ib)), (n, nb))

    def test_pool_slice_view(self) -> None:
        """The engine hands the kernel ``pool[:, :compress_len][0]``, a prefix view of a bigger buffer."""
        mx.random.seed(3)
        pool = (mx.random.normal((1, 70000, 128)) * 0.5).astype(mx.bfloat16)
        q = mx.random.normal((4, 32, 128)).astype(mx.bfloat16)
        w = mx.random.uniform(shape=(4, 32)) * 0.1
        view = pool[:, :66001][0]
        ref, got = F.reference(q, view, w), F.scores(q, view, w)
        mx.eval(ref, got)
        self.assertLess(float(mx.max(mx.abs(got - ref) / (mx.abs(ref) + 1e-3))), 1e-5)

    def test_supported_guard(self) -> None:
        self.assertTrue(F.supported(4, 32, 128, mx.bfloat16))
        self.assertFalse(F.supported(4, 32, 128, mx.float32))
        self.assertFalse(F.supported(17, 32, 128, mx.bfloat16))
        self.assertFalse(F.supported(4, 16, 128, mx.bfloat16))
        self.assertFalse(F.supported(4, 32, 64, mx.bfloat16))


class _Fixture(unittest.TestCase):
    def setUp(self) -> None:
        self._saved = {k: getattr(IX, k) for k in _KNOBS}
        IX._HIER, IX._QSPLIT = True, False
        IX._L2_FULL, IX._SMALLN_ROW_BF16 = True, False
        IX._TILED_IMPL, IX._TILE_FORCE = "buffer", False
        IX._FUSED_MIN_NB, IX._CAND_GATHER_MIN_NB = 1024, 1024

    def tearDown(self) -> None:
        for k, v in self._saved.items():
            setattr(IX, k, v)

    def route(self, tiled: bool) -> None:
        if tiled:
            IX._TILE, IX._TILE_BUDGET, IX._TILE_MIN_NB, IX._SMALLN_WIDE_TILE = 64, 1 << 20, 0, True
        else:
            IX._TILE = 0


@unittest.skipUnless(HAVE_METAL, "needs a Metal GPU")
class IndexerIdentityTest(_Fixture):
    def _pair(self, *, n: int, nb: int, seed: int, tiled: bool, gather: bool):
        args = _args()
        src, cons = _indexer(args, 0, seed), _indexer(args, 1, seed + 1)
        plain = _indexer(_args(candidate_source_layer=-1), 0, seed + 2)
        inp = _inputs(seed, args, n=n, nb=nb)
        res = {}
        for fused in (False, True):
            IX._FUSED_SCORE, IX._CAND_GATHER = fused, gather
            self.route(tiled)
            sh = SharedState()
            r_src = _call(src, inp, sh)
            mask = np.array(sh.candidates)
            r_cons = _call(cons, inp, sh)
            r_plain = _call(plain, inp, SharedState())
            res[fused] = (r_src, mask, r_cons, r_plain)
        return res

    def _check(self, **kw) -> None:
        res = self._pair(**kw)
        names = ("source rows", "source candidate mask", "consumer rows", "plain owner rows")
        for name, a, b in zip(names, res[False], res[True]):
            self.assertTrue(np.array_equal(a, b), f"{name} differ with the fused kernel on: {kw}")

    def test_untiled_route(self) -> None:
        for n in (1, 4):
            for nb in (6003, 9000):
                self._check(n=n, nb=nb, seed=1, tiled=False, gather=False)

    def test_tiled_route_is_bypassed_not_changed(self) -> None:
        for n in (1, 4):
            self._check(n=n, nb=9000, seed=2, tiled=True, gather=False)

    def test_with_candidate_gather(self) -> None:
        for n in (1, 4):
            self._check(n=n, nb=9000, seed=3, tiled=False, gather=True)
            self._check(n=n, nb=9000, seed=4, tiled=True, gather=True)


class DefaultsAndFallbacks(_Fixture):
    def test_gate_defaults_off(self) -> None:
        import os
        import subprocess
        import sys
        root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
        env = {k: v for k, v in os.environ.items() if not k.startswith("DSV41_INDEXER_FUSED")}
        env["PYTHONPATH"] = root + os.pathsep + env.get("PYTHONPATH", "")
        out = subprocess.run([sys.executable, "-c", "from mlx_lm.models.deepseek_v41 import indexer as I;print(I._FUSED_SCORE, I._FUSED_MIN_NB)"],
                             env=env, capture_output=True, text=True, check=True).stdout.split()[-2:]
        self.assertEqual(out, ["False", "32768"])

    def test_fallbacks_keep_the_reference_path(self) -> None:
        """fp32 keys, a small pool, a prefill-sized n: the kernel is never called."""
        calls: list[int] = []
        real = F.scores
        F.scores = lambda *a, **k: (calls.append(1), real(*a, **k))[1]
        try:
            IX._FUSED_SCORE = True
            args = _args()
            idx = _indexer(args, 0, 1)
            self.route(False)
            _call(idx, _inputs(1, args, n=4, nb=9000, key_dtype=mx.float32), SharedState())     # fp32 keys
            IX._FUSED_MIN_NB = 10_000
            _call(idx, _inputs(1, args, n=4, nb=9000), SharedState())                           # pool below the minimum
            IX._FUSED_MIN_NB = 1024
            IX._FENCE_MIN_ROWS = 2
            _call(idx, _inputs(1, args, n=4, nb=9000), SharedState())                           # n above the small-n guard
            self.assertEqual(calls, [])
            if HAVE_METAL:
                IX._FENCE_MIN_ROWS = 16
                _call(idx, _inputs(1, args, n=4, nb=9000), SharedState())
                self.assertEqual(len(calls), 1, "control: the kernel must run when nothing forbids it")
        finally:
            F.scores = real


if __name__ == "__main__":
    unittest.main()
