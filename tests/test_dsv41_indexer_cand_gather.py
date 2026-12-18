# Copyright © 2026 Adam Durham (hermes-gw)
"""Candidate-gather consumers (``DSV41_INDEXER_CAND_GATHER``): small-n decode / verify.

Layer 20 (the candidate source) keeps the ``candidate_topk_blocks`` best blocks of
``candidate_block_size`` positions per query row; layers 24..36 rank only inside
them. The default small-n fallback scores the whole pool and masks afterwards. With
the gate on, the source also publishes its block ids (``shared.candidate_ids``) and a
consumer gathers exactly those blocks' key rows, scores them with the same fp32
expression and takes the top-k among them.

What these tests pin, all through the REAL ``Indexer.__call__``:

1. IDENTITY -- consumer output (gate on) == consumer output (gate off, the masked
   full-width path) on random keys, for n in 1..16, pools that are / are not a multiple
   of the block size, short visibility (rows whose newest block sits mid-pool), on both
   the untiled and the tiled fallback of the source.
2. PUBLISH -- the source publishes ids only when the gate is on, the shape is small-n,
   the pool is large enough and nothing else (band / bf16 row) forbids it.
3. DEFAULT OFF -- the gate off leaves ``shared.candidate_ids`` unset and the consumer on
   the old path (same outputs, no gather).
4. FALLBACKS -- a pool below ``_CAND_GATHER_MIN_NB`` and a prefill-sized n never gather.

Run (mlx-lm worktree root):

    PYTHONPATH=$PWD <venv>/bin/python -m pytest tests/test_dsv41_indexer_cand_gather.py -q
"""

from __future__ import annotations

import unittest
from typing import Any

import numpy as np
import mlx.core as mx

from mlx_lm.models.deepseek_v41 import indexer as IX
from mlx_lm.models.deepseek_v41.config import ModelArgs
from mlx_lm.models.deepseek_v41.model import SharedState

H = 8                                         # index_n_heads in the toy config (2 would leave most scores at 0)
BUDGET = 49_152                              # bytes: the tiled fallback engages at a few thousand columns
TILE_SMALL = 64
# k is small against the candidate set (as in production: 512 of 16,384) and there are
# enough heads that the k-th score is clearly positive. A k that cuts INSIDE a group of
# positions scoring exactly 0 after the ReLU (few heads, mostly-negative dot products)
# makes any two correct top-k implementations differ in which tied position they keep.
TOPK = 24

_KNOBS = ("_CAND_GATHER", "_CAND_GATHER_MIN_NB", "_TILE", "_TILE_BUDGET", "_TILE_MIN_NB",
          "_TILE_FORCE", "_HIER", "_QSPLIT", "_L2_FULL", "_SMALLN_ROW_BF16",
          "_SMALLN_WIDE_TILE", "_TILED_IMPL", "_FENCE_MIN_ROWS")


def _args(**over: Any) -> ModelArgs:
    base: dict[str, Any] = dict(
        dim=64, n_layers=3, n_heads=4, head_dim=128, rope_head_dim=16,
        q_lora_rank=32, o_lora_rank=32, o_groups=4, window_size=8,
        compress_ratios=(2, 2, 2), kv_source_layers=(0,), index_source_layers=(0, 1),
        index_n_heads=H, index_head_dim=32, index_topk=TOPK, max_seq_len=1 << 16,
        candidate_source_layer=0, candidate_topk_blocks=32, candidate_block_size=8)
    base.update(over)
    return ModelArgs(**base)


def _indexer(args: ModelArgs, layer_id: int, seed: int) -> IX.Indexer:
    mx.random.seed(seed)
    idx = IX.Indexer(args, layer_id)
    mx.eval(idx.parameters())
    return idx


def _inputs(seed: int, args: ModelArgs, *, n: int, nb: int, visible: int | None = None):
    """x, qr, start_pos, freqvec, index keys. ``visible`` (<= nb) is how many pool
    positions the LAST row sees (ratio 2: start_pos = 2 * visible - n)."""
    rng = np.random.default_rng(seed)
    x = mx.array(rng.standard_normal((1, n, args.dim)).astype(np.float32))
    qr = mx.array(rng.standard_normal((1, n, args.q_lora_rank)).astype(np.float32))
    k = rng.standard_normal((nb, args.index_head_dim)).astype(np.float32)
    fv = mx.array(np.linspace(1.0, 0.01, args.rope_head_dim // 2).astype(np.float32))
    vis = nb if visible is None else visible
    return x, qr, 2 * vis - n, fv, mx.array(k[None])


def _call(idx: IX.Indexer, inp, shared: SharedState) -> np.ndarray:
    x, qr, sp, fv, ik = inp
    out = idx(x, qr, sp, 0, fv, ik, shared)
    mx.eval(out)
    return np.array(out)


class _Fixture(unittest.TestCase):
    def setUp(self) -> None:
        self._saved = {k: getattr(IX, k) for k in _KNOBS}
        IX._HIER, IX._QSPLIT = True, False
        IX._L2_FULL, IX._SMALLN_ROW_BF16 = True, False
        IX._TILED_IMPL = "buffer"
        IX._TILE_FORCE = False

    def tearDown(self) -> None:
        for k, v in self._saved.items():
            setattr(IX, k, v)

    def route(self, tiled: bool) -> None:
        """Untiled reference branch, or the tiled buffer branch at toy sizes."""
        if tiled:
            IX._TILE, IX._TILE_BUDGET, IX._TILE_MIN_NB = TILE_SMALL, BUDGET, 0
            IX._SMALLN_WIDE_TILE = True
        else:
            IX._TILE = 0

    def pair(self, *, n: int, nb: int, seed: int, tiled: bool, visible: int | None = None,
             min_nb: int = 256):
        """(reference consumer rows, gathered consumer rows, shared of the gathered run)."""
        args = _args()
        src, cons = _indexer(args, 0, seed), _indexer(args, 1, seed + 1)
        inp = _inputs(seed, args, n=n, nb=nb, visible=visible)
        self.route(tiled)
        IX._CAND_GATHER, IX._CAND_GATHER_MIN_NB = False, min_nb
        sh_ref = SharedState()
        _call(src, inp, sh_ref)
        ref = _call(cons, inp, sh_ref)
        IX._CAND_GATHER = True
        sh = SharedState()
        _call(src, inp, sh)
        got = _call(cons, inp, sh)
        return ref, got, sh_ref, sh


class IdentityTest(_Fixture):
    def _check(self, **kw) -> None:
        ref, got, sh_ref, sh = self.pair(**kw)
        self.assertIsNone(sh_ref.candidate_ids, "gate off must not publish ids")
        self.assertIsNotNone(sh.candidate_ids, f"gate on published no ids: {kw}")
        ids, ok = sh.candidate_ids
        self.assertEqual(tuple(ids.shape), (1, kw["n"], min(32, -(-kw["nb"] // 8))), kw)
        self.assertEqual(ids.dtype, mx.int32)
        self.assertEqual(ok.dtype, mx.bool_)
        self.assertTrue(np.array_equal(ref, got),
                        f"gathered consumer rows differ from the masked full-width path: {kw}\n"
                        f"ref={ref[0, 0, :12]} got={got[0, 0, :12]}")
        # non-vacuous: the consumer really returned positions, and not all of them
        self.assertTrue((got >= 0).any(), kw)

    def test_random_keys_untiled(self) -> None:
        for n in (1, 2, 4, 8, 16):
            for nb in (1000, 1203, 4096, 4099):
                for seed in (1, 2):
                    self._check(n=n, nb=nb, seed=seed, tiled=False)

    def test_random_keys_tiled_source(self) -> None:
        for n in (1, 4, 8):
            for nb in (1203, 4096, 4099):
                self._check(n=n, nb=nb, seed=3, tiled=True)

    def test_short_visibility_newest_block_mid_pool(self) -> None:
        """The last row sees only part of the pool: blocks past its visibility are
        invalid candidates and the pinned newest block sits mid-pool."""
        for tiled in (False, True):
            for visible in (300, 777, 2001):
                self._check(n=4, nb=4096, seed=5, tiled=tiled, visible=visible)

    def test_fewer_blocks_than_the_candidate_budget(self) -> None:
        """Pool smaller than candidate_topk_blocks * block_size: every block is a candidate."""
        for nb in (160, 250, 256):
            self._check(n=4, nb=nb, seed=7, tiled=False, min_nb=64)


class PublishAndFallbackTest(_Fixture):
    def test_default_off_publishes_nothing(self) -> None:
        args = _args()
        src = _indexer(args, 0, 1)
        inp = _inputs(1, args, n=4, nb=2048)
        self.route(False)
        IX._CAND_GATHER = False
        sh = SharedState()
        _call(src, inp, sh)
        self.assertIsNone(sh.candidate_ids)
        self.assertIsNotNone(sh.candidates)

    def test_env_default_is_off(self) -> None:
        import os
        import subprocess
        import sys
        root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
        env = {k: v for k, v in os.environ.items() if not k.startswith("DSV41_INDEXER_CAND")}
        env["PYTHONPATH"] = root + os.pathsep + env.get("PYTHONPATH", "")
        out = subprocess.run(
            [sys.executable, "-c",
             "from mlx_lm.models.deepseek_v41 import indexer as I;"
             "print(I._CAND_GATHER, I._CAND_GATHER_MIN_NB)"],
            env=env, capture_output=True, text=True, check=True).stdout.split()[-2:]
        self.assertEqual(out, ["False", "65536"])
        env["DSV41_INDEXER_CAND_GATHER"] = "1"
        out = subprocess.run(
            [sys.executable, "-c",
             "from mlx_lm.models.deepseek_v41 import indexer as I;print(I._CAND_GATHER)"],
            env=env, capture_output=True, text=True, check=True).stdout.split()[-1:]
        self.assertEqual(out, ["True"])

    def test_pool_below_min_nb_never_gathers(self) -> None:
        ref, got, _sh_ref, sh = self.pair(n=4, nb=1000, seed=2, tiled=False, min_nb=5000)
        self.assertIsNone(sh.candidate_ids)
        self.assertTrue(np.array_equal(ref, got))

    def test_prefill_sized_n_never_gathers(self) -> None:
        IX._FENCE_MIN_ROWS = 4                           # n=8 is "prefill" now
        ref, got, _sh_ref, sh = self.pair(n=8, nb=2048, seed=4, tiled=False)
        self.assertIsNone(sh.candidate_ids)
        self.assertTrue(np.array_equal(ref, got))

    def test_bf16_small_n_row_never_gathers(self) -> None:
        """The gather ranks in fp32; with the small-n row forced to bf16 (a diagnostic)
        the masked path rounds scores first, so the gate stays out of the way."""
        IX._SMALLN_ROW_BF16 = True
        args = _args()
        src = _indexer(args, 0, 1)
        inp = _inputs(1, args, n=4, nb=2048)
        self.route(False)
        IX._SMALLN_ROW_BF16 = True
        IX._CAND_GATHER, IX._CAND_GATHER_MIN_NB = True, 256
        sh = SharedState()
        _call(src, inp, sh)
        self.assertIsNone(sh.candidate_ids)


if __name__ == "__main__":
    unittest.main()
