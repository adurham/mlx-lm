# Vendored from PipeNetwork/deepseek-v41-mlx (Apache-2.0), upstream a9567ae plus the
# node-local MTP/DSpark port edits (exo docs phase 3). See README.md here.
"""The sparse-attention indexer — a second attention deciding what the first reads.

The eight ``index_source_layers`` own one. Only the four that are *also*
``kv_source_layers`` (2, 8, 14, 20) own index **keys** (``wk``/``k_norm`` + a key
cache): keys are derived from the compressor's pre-RoPE latent. Index sources
that are not kv sources (24, 28, 32, 36) score with their own ``wq_b`` /
``weights_proj`` against the *most recent owner's* key cache (layer 20's).

Two-level selection: layer 20 is the candidate source — it scores all latents,
keeps the ``candidate_topk_blocks`` best blocks of ``candidate_block_size`` (the
block holding the newest position is pinned in), and publishes the boolean mask.
Sources after it (24..36) mask their own scores with those candidates before the
final per-query top-``index_topk``.

Queries and keys are FP4 fake-quantized (blocks of 32, power-of-two scales), no
Hadamard rotation (a V4 feature V4.1 dropped). Scores are ReLU'd, then collapsed
over heads by ``weights_proj(x) * head_dim**-0.5 * n_heads**-0.5``.

Reference artifact worth knowing (documented in docs/upstream-notes.md): the
reference reads keys through a process-global pointer that the *last* owner set.
During decode, a ratio-2 owner whose group is incomplete therefore scores
against layer 20's keys. This port always reads the owner's own cache.

Long-context tiling (local change, exo phase 19 prefill fix; reworked round 2)
-----------------------------------------------------------------------------
The pre-head-sum score tensor is ``[b, n, index_n_heads, nb]`` fp32: at an n=512
chunk and nb=16384 that is 1.07 GB for one index layer, and four index layers sit
in one lazy prefill graph — the allocation that drives the Metal GPU watchdog.
At ``nb >= DSV41_INDEXER_TILE_MIN_NB`` (default 8192) the columns are scored in
``DSV41_INDEXER_TILE``-wide chunks, so only one ``[b, n, heads, tile]`` transient
exists at a time (33 MB at tile=512, n=512), and the tile shrinks further to
honour ``DSV41_INDEXER_TILE_MB`` (default 128 MB).

Each tile's collapse is fenced (``mx.eval``) and kept as a 1 MB ``[b, n, t]``
row; the layer's top-k is then ONE exact ``argpartition`` over the whole row
(:func:`_tiled_scores_buffer`) — at nb=16384, n=512 that is ~2 ms where the
previous per-tile running merge spent ~7 ms re-partitioning 512-row windows, and
the candidate block selection (layer 20) is one global pass over per-tile block
maxima instead of a per-tile merge (measured 41.8 -> ~18 ms for the whole layer
call at nb=16384). ``DSV41_INDEXER_TILED_IMPL=merge`` restores the previous
per-tile running merge (:func:`_tiled_scores_merge`), kept for A/B and rollback.

Exactness. Score elements come from the same expressions on the same data, and
the per-tile score is bitwise equal to the untiled path at the widths
``pB_indexer_test.py parity`` exercises -- NOT universally: MLX picks the GEMM
kernel by shape, and idxprof5 measured 2-5 fp32 row elements (|d| <= 1.5e-8)
differing across widths at some deep shapes (incl. 512 vs untiled at nb=1M).
Each width is deterministic run-to-run and rank-identical, also under the
per-shape compiled score body (``DSV41_INDEXER_COMPILE``, default on, per-shape
key so a width change cannot silently mismatch). With one global exact top-k
over those values,
the selected *value* multiset equals the untiled top-k; selected *indices* can
differ only where equal scores straddle the k-th boundary (argpartition's tie
pick is implementation-defined, the same class round 1 documented). Measured 0
differing rows on synthetic tensors (nb 4096..20000, tiles 256..1024) and on
real activations (49152 rows, ``wsB-ab``).

Row precision (local change, exo phase 20 prefill quick-win). The stored
``[b, n, nb]`` score row is **bf16** by default (``DSV41_INDEXER_ROW_BF16=0``
restores the fp32 row); bf16 halves the row (8.6 GB -> 4.3 GB per index layer
at n=2048, nb=1M — full context) and routes the score GEMM through 16-bit
paths. The per-tile ``[b, n, heads, tile]`` transient that feeds the head-sum
stays **fp32** — softmax-style accumulations in reduced precision are where
quality dies; only the *stored* row is bf16. This is NOT bit-exact: scores
that round to the same bf16 value can flip which of them lands in the top-k.
Recall, not bitwise equality, is the gate; the near-tie flip rate is measured
by ``tests/test_dsv41_indexer_bf16_row.py``.

``DSV41_INDEXER_TILE=0`` restores the untiled path for any nb;
``DSV41_INDEXER_TILE_MIN_NB=0`` runs tiled at any nb (used by parity tests).
"""

from __future__ import annotations

import os
import sys
from typing import Protocol, cast

import mlx.core as mx
import mlx.nn as nn

from .config import ModelArgs
from .fakequant import fake_quant_fp4_ue8m0
from .layers import RMSNorm, cos_sin_at, cos_sin_groups, cos_sin_rows, pos_memo, rope_tail
from . import collective as _coll
from . import donation_probe as _donation
from . import indexer_hierarchical as _hier
from . import indexer_fused as _fused
from ._gates import _FENCE_MIN_ROWS
from ...profiler import span

NEG_INF = float("-inf")
POS_INF = float("inf")

# --- tiled score path settings ----------------------------------------------
# DSV41_INDEXER_TILE_MIN_NB default 0 since 2026-10-02: always take the tiled
# path (bit-exact, max|dlogit|=0; -1.7 GB prefill peak). Set 8192 for the old gate.
_TILE = int(os.environ.get("DSV41_INDEXER_TILE", "512"))
_TILE_MIN_NB = int(os.environ.get("DSV41_INDEXER_TILE_MIN_NB", "0"))
_TILE_BUDGET = int(float(os.environ.get("DSV41_INDEXER_TILE_MB", "128")) * (1 << 20))
# Test hook: run the tiled path for every nb that exceeds one tile, ignoring the
# size gate entirely (parity / NLL gates force the new path at short context).
_TILE_FORCE = os.environ.get("DSV41_INDEXER_TILE_FORCE", "0") == "1"
# Selection structure: "buffer" (default) = one global exact top-k over the
# per-tile score row; "merge" = the previous per-tile running merge (A/B only).
_TILED_IMPL = os.environ.get("DSV41_INDEXER_TILED_IMPL", "buffer")
# Score body under mx.compile, keyed per (b, s, h, d, tile-width) so a width
# change can never silently reuse a mismatched pipeline. The body is a single
# einsum + relu*scale + head-sum; compiled it is ~15% faster per tile and
# bitwise equal to the eager expression (verified at every width the parity
# harness exercises). DSV41_INDEXER_COMPILE=0 falls back to the eager expression.
_INDEXER_COMPILE = os.environ.get("DSV41_INDEXER_COMPILE", "1") == "1"
_COMPILED_BODIES: dict = {}
# Stored score-row precision. bf16 (default) halves the [b, n, nb] row and its
# GEMM; fp32 restores the exact-precision row for A/B. Read once at import, so
# flipping it needs a process restart. The per-tile head-sum transient stays
# fp32 regardless (see _tiled_scores_buffer).
_ROW_DTYPE = (mx.float32 if os.environ.get("DSV41_INDEXER_ROW_BF16", "1") == "0"
              else mx.bfloat16)
# Small-n wide tile (R-B, idxprof5/6). For forwards with n <= _FENCE_MIN_ROWS
# (decode / verify; n is the FULL chunk's rows, D3) that exceed the budget,
# tile_width() returns the aligned budget cap instead of min(_TILE, cap): same
# tiled branch, same budget, same row dtype and top-k, but 2-4 host fences per
# call instead of ceil(nb/512) (~100 ms per verify-round call at 300K live).
# Deterministic and rank-identical; NOT bit-identical to the 512-wide row (ulp
# diffs in a few elements; index sets identical in every offline case).
# "0" restores the previous min(_TILE, cap) rule byte-for-byte. Read at import.
_SMALLN_WIDE_TILE = os.environ.get("DSV41_INDEXER_SMALLN_WIDE_TILE", "1") == "1"

# --- L2-full: small-n full-width fp32 row (lever-2 ship design) --------------
# WHY. The row-count guard (`n > _FENCE_MIN_ROWS`) sends decode (n=1) and verify
# (n=4) through the full-width fallback instead of the hierarchical pass. That
# fallback's STORED row is `_ROW_DTYPE` (bf16 by default) while the hierarchical
# path's exact re-score is fp32; at the k-th boundary bf16 rounds distinct fp32
# scores into exact ties that fp32 does not have, and the two sides break them
# differently (measured: `fallback(fp32 row) vs hier = 0 diffs/165,924 slots`,
# `fallback(bf16 row) vs hier = 264 diffs`). L2-full removes that precision
# mismatch at small n only: the fallback row is stored in fp32, exactly the
# precision the hierarchical exact pass ranks, so both branches run the SAME
# top-k op (`_tiled_scores_buffer`'s global `topk_from_row`) over a bitwise-
# identical fp32 row and select identical indices -- including under exact ties.
# It is trivially sound: at n<=16 the full-width row is small, so nothing is
# pruned and there is no overfetch heuristic to trust.
#
# SCOPE. Engages only for `_HIER`-on forwards with `n <= _FENCE_MIN_ROWS` (the
# same predicate the guard already uses); large-n keeps `_ROW_DTYPE` bf16 (there
# the hierarchical path's bounded row is the whole point). With the guard
# disabled (`DSV41_SPARSE_FENCE_MIN_ROWS=0`) it never engages, so every historical
# config stays reproducible for A/B.
#   DSV41_INDEXER_L2_FULL=0        -> revert to the plain `_ROW_DTYPE` row at
#                                     small n (the pre-L2-full behaviour).
#   DSV41_INDEXER_SMALLN_ROW_BF16=1 -> force the small-n row back to `_ROW_DTYPE`
#                                     (diagnostic; re-creates the ties).
_L2_FULL = os.environ.get("DSV41_INDEXER_L2_FULL", "1") == "1"

# --- candidate-gather consumers (decode / verify, n <= _FENCE_MIN_ROWS) ------
# WHY. Layer 20 is the candidate source: it scores EVERY compressed position, keeps
# the ``candidate_topk_blocks`` (2048) best blocks of ``candidate_block_size`` (8)
# per query row (16,384 positions = 3% of a 500K pool) and publishes a bool mask.
# Layers 24/28/32/36 then rank only inside that mask -- but at small n the fallback
# above scores the WHOLE pool first (key cast to fp32, [n, heads, nb] GEMM, two
# elementwise passes, head sum: ~2.3 KB of traffic per position, per layer, per
# round) and masks afterwards. At 500K that is 4 x 500K positions of work to rank
# 4 x 16K of them: ~60% of the indexer's depth-proportional cost.
# WHAT. With the gate on, layer 20 also publishes the selected block ids
# (``shared.candidate_ids``: [b, n, K] int32 + validity), and each consumer gathers
# exactly those blocks' key rows, scores them (same fp32 arithmetic: q . k, relu,
# * w, head sum), and takes the top-k among them. The selected set is the one the
# masked full-width path selects (the mask is the same blocks); only the order of
# the fp32 accumulation inside a GEMM can differ, so exact score ties at the k-th
# boundary may break differently. Rank-identical (both ranks run the same ops).
#   DSV41_INDEXER_CAND_GATHER=1          enable (default OFF)
#   DSV41_INDEXER_CAND_GATHER_MIN_NB=N   only when the pool has >= N positions
_CAND_GATHER = os.environ.get("DSV41_INDEXER_CAND_GATHER", "0") == "1"
_CAND_GATHER_MIN_NB = int(os.environ.get("DSV41_INDEXER_CAND_GATHER_MIN_NB", "65536"))

# --- fused small-n scoring kernel (decode / verify, n <= _FENCE_MIN_ROWS) -----
# WHY. The reference score pass casts the keys to fp32, writes an fp32 [rows * heads, pool]
# einsum intermediate and re-reads it twice (relu * w, then the head sum): ~1.7 GB of memory
# traffic per 500K-entry layer for 16 GFLOP of arithmetic, i.e. the pass is bandwidth-bound
# and costs ~10 us per 1K pool entries, every index layer, every round.
# WHAT. ``indexer_fused.scores`` reads the bf16 keys once and keeps everything else in
# registers (simdgroup MMA, fp32 accumulate). Same values up to the ORDER of the fp32 sum
# (max |diff| ~1e-6); it has no big transient, so the tiled route (and its host fences) is
# not needed either. The visibility mask, candidate selection and top-k are unchanged.
#   DSV41_INDEXER_FUSED_SCORE=1          enable (default OFF; Metal only, bf16 keys, 32 heads x 128)
#   DSV41_INDEXER_FUSED_MIN_NB=N         only when the pool has >= N positions (default 32768)
_FUSED_SCORE = os.environ.get("DSV41_INDEXER_FUSED_SCORE", "0") == "1"
_FUSED_MIN_NB = int(os.environ.get("DSV41_INDEXER_FUSED_MIN_NB", "32768"))
_SMALLN_ROW_BF16 = os.environ.get("DSV41_INDEXER_SMALLN_ROW_BF16", "0") == "1"


class _DistributedGroup(Protocol):
    """The slice of ``mx.distributed.Group`` this module touches.

    ``mlx.core.distributed`` is a nanobind extension with no stubs, so ``Group``
    is ``Any`` and every ``.size()`` / ``.rank()`` reads would otherwise leak
    ``Unknown`` through the band arithmetic. Narrowing once here (the house
    "one typed accessor per attribute" rule) keeps the band code fully typed.
    """

    def size(self) -> int: ...

    def rank(self) -> int: ...


# --- query-band split across the TP ranks (P20-P1, default OFF) -------------
# DSV41_INDEXER_QSPLIT splits the indexer's QUERY side across the 2 tensor-parallel
# ranks: each rank scores, top-ks and emits half the chunk's query rows, while the
# KEY side (``index_k`` + the compressor/``wkv``/``wq_a`` that feed it) stays FULL on
# every rank so the keys stay coherent. A small ``cidx`` [b, n, index_topk] int32
# exchange reconstructs the full selection on both ranks, so ``sparse_attn`` and the
# window/compressed consumer are unchanged. The collect is the zero-padded
# ``all_sum`` (the v4-default, ARQ-reliable path -- see deepseek_v4.py's seq-split
# reconstruction and exl3_build.ShardedHead, which notes the JACCL mesh rejects some
# all_gather sizes; int32 all_sum is supported by the jaccl Int32 reducer). Read once
# at import, like the neighbouring DSV41_INDEXER_* knobs; the EFFECTIVE value is
# logged once to stderr (the runner's root logger filters mlx_lm INFO records).
_QSPLIT = os.environ.get("DSV41_INDEXER_QSPLIT", "0") == "1"
#: DSV41_INDEXER_QSPLIT_UNEVEN=1: let the prefill split engage for ODD row counts on a 2-rank group (rank 0 takes ceil(n/2) rows, rank 1 floor(n/2): the decode split's rule). The original gate needed
#: ``n % world == 0``, so whether a delta prefill was split depended on the PARITY of its row count (a 1773-row delta ran the indexer replicated on both ranks, a 1826-row one split). Every op after the
#: full-row projections is row-local, so an uneven band is as exact as an even one (tests/test_dsv41_indexer_qsplit.py::UnevenBandTest compares the 2-rank reconstruction to the replicated run byte for byte).
_QSPLIT_UNEVEN = os.environ.get("DSV41_INDEXER_QSPLIT_UNEVEN", "0") == "1"
print(f"[DSV41] indexer qsplit: DSV41_INDEXER_QSPLIT="
      f"{'1' if _QSPLIT else '0'} DSV41_INDEXER_QSPLIT_UNEVEN={'1' if _QSPLIT_UNEVEN else '0'} (effective at import)",
      file=sys.stderr, flush=True)


#: DSV41_INDEXER_QSPLIT_DECODE=1: the same query-row split for DECODE / VERIFY forwards (2 <= rows <= DSV41_SPARSE_FENCE_MIN_ROWS). Both TP ranks used to run the
#: IDENTICAL indexer (project, score the whole pool, top-k, candidate blocks) for every verify row; with the split each rank does ceil(n/2) rows and one small padded
#: int32 ``all_sum`` per index layer (n x index_topk x 4 B, one UC message) rebuilds the full selection. Every op after the (full-row) projections is row-local and the
#: fused score kernel computes each row independently of the row count, so the rows are bit-identical to the replicated run (tests/test_dsv41_indexer_decode_split.py).
_QSPLIT_DECODE = os.environ.get("DSV41_INDEXER_QSPLIT_DECODE", "0") == "1"


def query_band(n: int, group: _DistributedGroup | None) -> tuple[int, int] | None:
    """This rank's contiguous query-row band for the indexer split, or ``None``.

    Decode / verify (``DSV41_INDEXER_QSPLIT_DECODE``): ``ceil(n/2)`` rows to rank 0, the rest to rank 1, for 2 <= n <= ``_FENCE_MIN_ROWS`` on a 2-rank group.

    ``None`` means replicated -- the byte-identical default, and the only outcome
    unless ``DSV41_INDEXER_QSPLIT`` is on. The band engages only when *all* hold:
    the gate is set, a TP group is present (``world >= 2``), the rows divide evenly
    across ranks, and THIS rank's BAND is prefill-sized (``n // world >
    _FENCE_MIN_ROWS``).

    D2 (audit p20-idxsplit-audit-report): the fence is applied to the BAND's row
    count (``n // world``), NOT the full ``n``. Every downstream regime/path
    decision (the ``_HIER`` routing and ``_row_dtype``) keys on the band's row
    count, so gating on the full ``n`` while routing on the band's would put a band
    of ``n <= _FENCE_MIN_ROWS`` rows on the small-n fp32 fallback while the
    replicated run took the hier/bf16 path -- breaking the "band == full slice,
    byte-exact" invariant for ``_FENCE_MIN_ROWS < n <= _FENCE_MIN_ROWS * world``.
    Testing the same predicate on the band's own rows keeps the band on the SAME
    regime the replicated run would take; decode m=1 / verify m=4 stay replicated,
    value-identical.
    """
    if _QSPLIT_DECODE and group is not None and group.size() == 2 and 2 <= n <= _FENCE_MIN_ROWS:
        rows = -(-n // 2)
        lo = group.rank() * rows
        return (min(lo, n), min(lo + rows, n))
    if not _QSPLIT or group is None:
        return None
    world = group.size()
    if world < 2 or n // world <= _FENCE_MIN_ROWS:
        return None
    if n % world:
        if not (_QSPLIT_UNEVEN and world == 2):
            return None
        rows = -(-n // 2)
        lo = group.rank() * rows
        return (lo, min(lo + rows, n))
    rows = n // world
    lo = group.rank() * rows
    return (lo, lo + rows)


def _reconstruct_rows(banded: mx.array, n_full: int, lo: int, hi: int,
                      group: _DistributedGroup | None) -> mx.array:
    """Rebuild the full ``[b, n_full, ...]`` tensor from this rank's row band.

    Zero-pad the band to the full query axis and issue one ``all_sum`` on the TP
    group: the two bands cover disjoint row ranges, so every row has exactly one
    non-zero contributor and ``0 + x == x`` elementwise (exact for int32, including
    the ``-1`` masked/padding sentinel). Batch (axis 0) is preserved throughout --
    the pad is applied to axis 1 only, which is why the exchange is batch-safe.
    """
    full = mx.zeros((banded.shape[0], n_full, *banded.shape[2:]),
                    dtype=banded.dtype)
    full[:, lo:hi, :] = banded
    return cast(mx.array, _coll.all_sum(full, group=group))


def _finish_rows(cidx: mx.array, band: tuple[int, int] | None, n_full: int,
                 group: _DistributedGroup | None) -> mx.array:
    """``cidx`` as-is, or the full-row tensor rebuilt from this rank's band."""
    if band is None:
        return cidx
    lo, hi = band
    return _reconstruct_rows(cidx, n_full, lo, hi, group)


def _row_dtype(n: int):
    """Stored score-row dtype for a forward with ``n`` query rows.

    Returns fp32 for small-n fallback forwards (decode n=1 / verify n=4) when
    L2-full is active, so the fallback row matches the hierarchical path's fp32
    exact re-score; otherwise the shipped :data:`_ROW_DTYPE` (bf16 by default).
    The row size this feeds (:func:`tile_width` / :func:`tiled`) is measured in
    this dtype, so a large-n forward is unaffected (``n > _FENCE_MIN_ROWS``).
    """
    if _L2_FULL and n <= _FENCE_MIN_ROWS:
        return _ROW_DTYPE if _SMALLN_ROW_BF16 else mx.float32
    return _ROW_DTYPE

# --- hierarchical / streamed exact pass (M2) --------------------------------
# DSV41_INDEXER_HIER (default "1" = ON since the 2026-10-06 A/B+battery; "0"
# forces OFF for A/B) replaces the [b, n, nb] score row's
# materialization for the exact-top-k owner roles (2/8/14/20, layer 20's
# candidate publishing fused off the same coarse maxima) and composes it with
# shared.candidates for the consumer roles (24..36). With the gate OFF the
# production path is byte-for-byte what it was (no code below it runs). Read
# once at import, like the DSV41_INDEXER_TILE* neighbours.
#
# ROW-COUNT GUARD (deploy/next18, lever-2 code fix). The hierarchical path's
# coarse-pass + streamed-exact machinery exists to bound the huge [b, n, nb]
# row at LARGE n (prefill). At decode (n=1) and 4-row verify (n=4) the fallback's
# score row is a single/small row and the hierarchy is pure overhead (measured
# ~29 ms/round at 91K agentic on next17, PHASE3B §6). So the entry is gated
# ``_HIER and n > _FENCE_MIN_ROWS`` -- mirroring the lever-1 C1 guard in
# sparse_attention.py, and reading the SAME threshold symbol from the shared
# ``_gates`` module so the two levers can never disagree. ``n`` is the forward's
# query-row count (== the ``m`` lever-1 guards on); the candidate-source layers
# (2/8/14/20) and the consumer layers (24..36) all see the same ``n`` within one
# forward, so this single predicate keeps the published ``shared.candidates``
# mask produced and consumed on the same path. ``DSV41_SPARSE_FENCE_MIN_ROWS=0``
# restores always-HIER (historical); ``DSV41_INDEXER_HIER=0`` still forces off.
_HIER = os.environ.get("DSV41_INDEXER_HIER", "1") == "1"
_HIER_BLOCK = int(os.environ.get("DSV41_INDEXER_HIER_BLOCK", "8"))
# Coarse score transient: [b, n, strip] bf16 (ranking only, so wide is cheap).
_HIER_STRIP = int(os.environ.get("DSV41_INDEXER_HIER_STRIP", "4096"))
_HIER_OVERFETCH = int(os.environ.get("DSV41_INDEXER_HIER_OVERFETCH", "16"))
# Exact-pass budget (MiB) for the key-gather limiter (see hier_strip_for_budget).
# Default mirrors DSV41_INDEXER_TILE_MB so the two paths share one memory target.
_HIER_EXACT_MB = float(os.environ.get("DSV41_INDEXER_HIER_EXACT_MB",
                                      os.environ.get("DSV41_INDEXER_TILE_MB", "128")))
# Column budget for the exact pass's key gather, overridable directly. 0 = derive
# it per call from _HIER_EXACT_MB and the shape (the (6d+4) formula).
_HIER_EXACT_STRIP = int(os.environ.get("DSV41_INDEXER_HIER_EXACT_STRIP", "0"))
# Consumer layers (24..36) score only the candidate blocks in the coarse pass
# instead of all nb columns then masking (bit-identical block maxima, so the
# selected top-k is unchanged). Default ON; "0" restores the full-width coarse
# sweep for A/B. Only meaningful with DSV41_INDEXER_HIER on.
_HIER_CONSUMER_SKIP = os.environ.get("DSV41_INDEXER_CONSUMER_SKIP", "1") == "1"


def hier_strip_for_budget(bsz: int, n: int, head_dim: int, budget_bytes: int,
                          block: int = _HIER_BLOCK) -> int:
    """Exact-pass column-strip width from the **key-budget** (M1 design §5/§9).

    The exact pass's memory limiter is the per-row key gather ``[b, n, c, d]``
    in both its gathered (bf16, 2 B/elt) and fp32 working-cast (4 B/elt) forms,
    plus the ``[b, n, c]`` fp32 score — i.e. ``c <= M / (b*n*(6d + 4))``. The
    old ``4 + 4d`` (score + fp32-only keys) underestimates it by ~1.5x; this is
    the M1-review correction. Returns a column count rounded **down** to a
    multiple of ``block`` (so a strip is a whole number of blocks), floored at
    ``block``. At ``n=2048, d=128, b=1, M=128 MiB`` that is ~87 columns ⇒ ~10-11
    blocks per strip (NOT the 15 a score-only bound would give).
    """
    per_col = max(1, int(bsz) * int(n) * (6 * int(head_dim) + 4))
    cols = max(1, int(budget_bytes) // per_col)
    cols = max(int(block), (cols // int(block)) * int(block))
    return cols


_GEOMETRY_LOGGED: set = set()


def _log_hier_geometry(bsz: int, n: int, head_dim: int, estrip: int,
                       block: int) -> None:
    """Emit the resolved exact-pass geometry once per (shape, strip) key.

    The strip width sets the per-strip blocking-eval count: strips per layer
    = ceil((k+overfetch)/ (estrip/block)), 2 evals each before the eval-merge
    (1 after). A one-line census makes the deployed geometry checkable from
    the runner log — the mechanism gate for any strip-size A/B.
    """
    key = (int(bsz), int(n), int(head_dim), int(estrip), int(block))
    if key in _GEOMETRY_LOGGED:
        return
    _GEOMETRY_LOGGED.add(key)
    bp = max(1, int(estrip) // max(1, int(block)))
    strips = -(-(int(_HIER_OVERFETCH) + 512) // bp)  # k+overfetch at k=512
    evals = strips * 1  # merged: one blocking eval per strip
    # stderr, not logging: the runner's root logger filters mlx_lm INFO
    # records, while stderr is captured verbatim (same channel as the
    # [PROFILER] table). One line per geometry key, first call only.
    print(
        f"[DSV41] hier geometry: exact_mb={_HIER_EXACT_MB:g} estrip={estrip} "
        f"block={block} bp={bp} strips/indexer-layer={strips} "
        f"evals/indexer-layer={evals} (merged)",
        file=sys.stderr, flush=True,
    )


def tile_width(bsz: int, n: int, n_heads: int, nb: int, align: int) -> int:
    """Column-tile width for a score pass, or ``nb`` for the untiled path.

    ``align`` keeps tiles block-aligned for the candidate path's block merge.
    This is the raw width; use :func:`tiled` for the routing decision.

    Large n: ``min(_TILE, cap)`` aligned. Small n (``n <= _FENCE_MIN_ROWS``,
    ``n`` = the full chunk's rows, D3) with ``DSV41_INDEXER_SMALLN_WIDE_TILE``
    on (default): the aligned budget ``cap`` itself (R-B), so a tiled small-n
    call runs a few budget-sized tiles instead of ceil(nb/512) fenced ones.
    A pure function of (bsz, n, n_heads, nb, align, env): static and
    identical on every rank.
    """
    if _TILE <= 0:
        return nb
    # bsz*n*nb elements of the row dtype (``_row_dtype(n)``; bf16 large-n, fp32
    # small-n under L2-full) per head-sum output; the tile transient is
    # bsz*n*n_heads*tile elements of fp32 (the head-sum accumulation stays fp32).
    row_size = _row_dtype(n).size
    cap = max(align, _TILE_BUDGET // max(1, bsz * n * (n_heads * 4 + row_size)))
    if _SMALLN_WIDE_TILE and n <= _FENCE_MIN_ROWS and not _TILE_FORCE:
        # R-B (idxprof5): at small n a _TILE-wide tile is ~10 us of GPU work
        # behind a ~135 us blocking host fence, so the loop is fence-bound
        # (8-50x slower than untiled). Use the whole aligned budget cap: still
        # one budget-sized transient per tile, but only ceil(nb/cap) fences.
        # (Not under the _TILE_FORCE test hook, whose contract is "tiled at
        # _TILE for any nb > one tile": a cap >= nb would silently un-tile it.)
        t = max(align, (cap // align) * align)
    else:
        t = max(align, (min(_TILE, cap) // align) * align)
    return min(nb, t)


def tiled(bsz: int, n: int, n_heads: int, nb: int, align: int = 1) -> int:
    """Tile width if this shape takes the tiled path, else ``nb`` (untiled).

    Tiling engages only when both hold:

    * ``nb >= DSV41_INDEXER_TILE_MIN_NB`` (default 8192) — below it the
      argpartition path is kept exactly as it was; and
    * the untiled ``[b, n, heads, nb]`` fp32 transient would exceed
      ``DSV41_INDEXER_TILE_MB`` (default 128 MB) — so *decode* (n=1) stays on
      the fast path even at 100K context, where the transient is only a few MB
      and a tile loop would add ``nb/tile`` graph synchronizations per step.

    The decision itself is independent of ``DSV41_INDEXER_SMALLN_WIDE_TILE``:
    that switch changes only the WIDTH a tiled small-n call uses
    (:func:`tile_width`), never whether it is tiled.
    """
    tile = tile_width(bsz, n, n_heads, nb, align)
    if nb < _TILE_MIN_NB or tile >= nb:
        return nb
    # untiled peak ~= the [b, n, heads, nb] fp32 transient + the [b, n, nb] row
    # (row dtype = _row_dtype(n): bf16 large-n, fp32 small-n under L2-full).
    if not _TILE_FORCE and bsz * n * nb * (n_heads * 4 + _row_dtype(n).size) <= _TILE_BUDGET:
        return nb
    return tile


def merge_topk(best_v: mx.array, best_i: mx.array, tile_v: mx.array,
               tile_i: mx.array, k: int) -> tuple[mx.array, mx.array]:
    """Exact running top-k: the k largest values of (running best ∪ tile).

    ``best_v`` [..., k], ``tile_v`` [..., t] -> ([..., k], [..., k]). The values
    returned are exactly the k largest of everything merged so far, and the
    indices are the distinct columns they came from (``-inf``-valued slots carry
    an unusable padding index; callers filter on the value).

    Kept for the ``DSV41_INDEXER_TILED_IMPL=merge`` rollback path and the parity
    harness; the default buffer path does not use it.
    """
    v = mx.concatenate([best_v, tile_v], axis=-1)
    i = mx.concatenate([best_i, tile_i], axis=-1)
    part = mx.argpartition(-v, k - 1, axis=-1)[..., :k]
    return mx.take_along_axis(v, part, axis=-1), mx.take_along_axis(i, part, axis=-1)


def topk_from_row(s: mx.array, k: int) -> tuple[mx.array, mx.array]:
    """Exact top-k of a full ``[..., nb]`` score row, in position order.

    Returns ``(values [..., k], indices [..., k] int32)``; slots beyond the
    finite columns hold ``-inf`` and a caller-checkable index.
    """
    i = mx.argpartition(-s, k - 1, axis=-1)[..., :k].astype(mx.int32)
    i = mx.sort(i, axis=-1)                                  # position order
    v = mx.take_along_axis(s, i, axis=-1)
    return v, i


def _score_body(bsz: int, n: int, n_heads: int, head_dim: int, tile: int):
    """The per-tile score body: einsum(q, k) -> relu * w -> head sum.

    One entry per (b, s, h, d, tile-width) in a process-local cache, wrapping
    ``mx.compile`` of the eager expression. Compiled per tile width on purpose:
    a **shapeless** ``mx.compile`` of this einsum mis-tracks the output's final
    axis as soon as a second tile width arrives (``[reshape] Cannot reshape
    array of size ...`` — measured on this MLX build, widths 512/1024/128/2048),
    so the default path must not use it; a non-shapeless compile handles a new
    width by recompiling internally (MLX keys its own cache per input shape, so
    the ragged final tile costs one extra pipeline per width, bounded).
    ``DSV41_INDEXER_COMPILE=0`` returns the eager expression, bitwise identical.
    """
    if not _INDEXER_COMPILE:
        return _score_body_eager
    key = (bsz, n, n_heads, head_dim, tile)
    fn = _COMPILED_BODIES.get(key)
    if fn is None:
        fn = mx.compile(_score_body_eager)
        _COMPILED_BODIES[key] = fn
    return fn


def _score_body_eager(q32: mx.array, kt: mx.array, w32: mx.array) -> mx.array:
    """Score one tile: ``[b, n, h, t] -> relu -> * w -> head-sum -> [b, n, t]``.

    Elementwise-identical to the untiled path's expression (same ops, same order,
    same fp32 operands), so per-tile scores stay bitwise equal to the untiled
    score matrix (checked by the parity harness at every width).
    """
    s = mx.einsum("bshd,btd->bsht", q32, kt)
    s = mx.maximum(s, 0.0) * w32[..., None]
    return mx.sum(s, axis=2)


def _tiled_scores_buffer(q32: mx.array, index_k: mx.array, w32: mx.array,
                         lens: mx.array, nb: int, k: int, tile: int, *,
                         cand_mask=None, cand_src=None, ids_out: list | None = None):
    """One pass over the nb columns, buffering the per-tile score row.

    ``q32`` [b, n, h, d] fp32, ``index_k`` [b, nb, d], ``w32`` [b, n, h] fp32,
    ``lens`` [n, 1]. ``cand_mask`` [b, n, nb] bool restricts columns (consumer
    layers 24..36); ``cand_src=(topk_blocks, block_size)`` makes this layer the
    candidate source (layer 20).

    Per tile: score ([b, n, h, tile] **fp32** transient, fenced), mask
    visibility, append the ``[b, n, tile]`` collapse to a ``[b, n, nb]`` row.
    The row is bf16 by default (:data:`_ROW_DTYPE`): at nb=16384, n=512 the
    untiled ``[b, n, h, nb]`` 1.07 GB fp32 transient becomes a 168 MB bf16 row;
    at n=2048, nb=1M (full context) the fp32 row would be 8.6 GB and the bf16
    row 4.3 GB — one index layer each. The tile transient stays fp32 (reduced-
    precision head-sum accumulation is where quality dies); only the *stored*
    row is bf16. The top-k and the candidate block selection are then each ONE
    exact global pass over that row / over the per-tile block maxima.

    Returns ``(top_v [b,n,k], top_i [b,n,k], block_mask [b,n,nb] bool or None)``.
    ``top_i`` slots whose ``top_v`` is ``-inf`` are padding: drop them.
    """
    bsz, n = q32.shape[0], q32.shape[1]
    cand = cand_src is not None
    topk_blocks, block_size = cand_src if cand else (0, 1)
    body = _score_body(bsz, n, q32.shape[2], q32.shape[3], tile)
    row_dtype = _row_dtype(n)

    # ``zeros`` (not ``empty``): in this MLX build ``mx.empty`` is a pure
    # alias of ``mx.zeros`` (no uninitialized allocation exists), and older
    # dev builds lack the alias entirely -- so zeros is the portable spelling
    # and fills every row element before the loop overwrites it. The per-tile
    # head-sum ``s`` stays fp32 (see module docstring); only the stored row is
    # _ROW_DTYPE, and the fp32->bf16 slice-assign cast is the entire change.
    row = mx.zeros((bsz, n, nb), dtype=row_dtype)
    for c0 in range(0, nb, tile):
        c1 = min(c0 + tile, nb)
        s = body(q32, index_k[:, c0:c1].astype(mx.float32), w32)
        cols = mx.arange(c0, c1, dtype=mx.int32)
        s = mx.where(cols[None, :] < lens, s, NEG_INF)
        # Materialize this tile's collapse BEFORE building the next one: MLX's
        # lazy evaluation would otherwise keep every tile's [b,n,heads,t]
        # pre-collapse transient alive until the end of the call, so the peak
        # would equal the untiled path and the whole exercise be pointless.
        # (Same finding, same fix as deepseek_v4.py _indexer_score_tiled.)
        mx.eval(s)
        # s is fp32; the slice assign casts to _ROW_DTYPE (bf16 by default).
        row[:, :, c0:c1] = s
    # The candidate selection is ONE exact global pass over the completed row —
    # the same two-level block max / top-k the untiled path runs, just fed from
    # the buffered row instead of the full [b, n, heads, nb] tensor. This is
    # what took layer 20's call from ~42 ms (per-tile block merge) to ~20 ms.
    # Runs natively in _ROW_DTYPE: max and comparison of *stored* scores are
    # exact-in-dtype, so the block bookkeeping cannot drift.
    if cand:
        mask = select_candidate_blocks(row, lens, topk_blocks, block_size, ids_out)
    else:
        mask = None
    if cand_mask is not None:
        row = mx.where(cand_mask, row, NEG_INF)          # -inf is bf16-exact
    v, i = topk_from_row(row, k)
    return v, i, mask


def select_candidate_blocks(scores: mx.array, lens: mx.array, topk_blocks: int,
                            block_size: int, ids_out: list | None = None) -> mx.array:
    """Level one of the two-level top-k. scores [b, n, nb] with unreachable
    positions already at -inf; lens [n, 1] (positions visible per query).
    Returns a bool mask shaped like scores. ``ids_out`` (a list) additionally
    receives ``(block_ids [b, n, K] int32, block_valid [b, n, K] bool)`` for the
    candidate-gather consumers."""
    width = scores.shape[-1]
    pad = (-width) % block_size
    if pad:
        scores_p = mx.concatenate(
            [scores, mx.full((*scores.shape[:-1], pad), NEG_INF, dtype=scores.dtype)], axis=-1)
    else:
        scores_p = scores
    blocks = scores_p.reshape(*scores.shape[:-1], -1, block_size).max(axis=-1)  # [b, n, NB]
    nb_blocks = blocks.shape[-1]

    # pin the block holding each query's newest position: it is only partly
    # filled and could otherwise be outscored by an older, full block
    last = (lens - 1) // block_size                                # [n, 1]
    pin = mx.arange(nb_blocks)[None, :] == last                    # [n, NB]
    blocks = mx.where(pin[None], POS_INF, blocks)

    k = min(topk_blocks, nb_blocks)
    top_idx = mx.argpartition(-blocks, k - 1, axis=-1)[..., :k]
    top_val = mx.take_along_axis(blocks, top_idx, axis=-1)
    keep = mx.zeros(blocks.shape, dtype=mx.bool_)
    keep = mx.put_along_axis(keep, top_idx, top_val > NEG_INF, axis=-1)
    if ids_out is not None:
        ids_out.append((top_idx.astype(mx.int32), top_val > NEG_INF))
    return mx.repeat(keep, block_size, axis=-1)[..., :width]


def _tiled_scores_merge(q32: mx.array, index_k: mx.array, w32: mx.array,
                        lens: mx.array, nb: int, k: int, tile: int, *,
                        cand_mask=None, cand_src=None):
    """Round-1 structure: per-tile running merge for both top-k and blocks.

    Kept verbatim for ``DSV41_INDEXER_TILED_IMPL=merge`` (A/B and rollback).
    ``q32`` [b, n, h, d] fp32, ``index_k`` [b, nb, d], ``w32`` [b, n, h] fp32,
    ``lens`` [n, 1]. ``cand_mask`` [b, n, nb] bool restricts columns (consumer
    layers 24..36); ``cand_src=(topk_blocks, block_size)`` makes this layer the
    candidate source (layer 20).

    Returns ``(top_v [b,n,k], top_i [b,n,k], block_mask [b,n,nb] bool or None)``.
    ``top_i`` entries whose ``top_v`` is -inf are padding: drop them.
    ``block_mask`` is ``None`` unless this layer is the candidate source.
    """
    bsz, n = q32.shape[0], q32.shape[1]
    best_v = mx.full((bsz, n, k), NEG_INF, dtype=mx.float32)
    best_i = mx.zeros((bsz, n, k), dtype=mx.int32)

    cand = cand_src is not None
    topk_blocks, block_size = cand_src if cand else (0, 1)
    nblocks = -(-nb // block_size) if cand else 0
    kb = min(topk_blocks, nblocks) if cand else 0
    # padding slots hold index `nblocks` (out of range) and write to a spare
    # bit, so a -inf-valued block can never be kept by a padding write
    keep_all = mx.zeros((bsz, n, nblocks + 1), dtype=mx.bool_)
    blk_v = mx.full((bsz, n, kb), NEG_INF, dtype=mx.float32)
    blk_i = mx.full((bsz, n, kb), nblocks, dtype=mx.int32)
    last = (lens - 1) // block_size if cand else None             # [n, 1]

    for c0 in range(0, nb, tile):
        c1 = min(c0 + tile, nb)
        t = c1 - c0
        s = mx.einsum("bshd,btd->bsht", q32, index_k[:, c0:c1].astype(mx.float32))
        s = mx.maximum(s, 0.0) * w32[..., None]
        s = mx.sum(s, axis=2)                                    # [b, n, t] fp32

        # visibility: group j is visible to query i once the query passed its
        # last token (the same per-column test the untiled path applies)
        cols = mx.arange(c0, c1, dtype=mx.int32)
        s = mx.where(cols[None, :] < lens, s, NEG_INF)
        if cand_mask is not None:
            s = mx.where(cand_mask[:, :, c0:c1], s, NEG_INF)
        # Materialize this tile's collapse BEFORE building the next one: MLX's
        # lazy evaluation would otherwise keep every tile's [b,n,heads,t]
        # pre-collapse transient alive until the end of the call, so the peak
        # would equal the untiled path and the whole exercise be pointless.
        # (Same finding, same fix as deepseek_v4.py _indexer_score_tiled.)
        mx.eval(s)

        best_v, best_i = merge_topk(
            best_v, best_i, s,
            mx.broadcast_to(cols[None, None, :], (bsz, n, t)), k)
        # and materialize the running best before the next tile: without this the
        # per-tile concat/argpartition outputs of every tile stay pending (their
        # inputs are pinned alive by the graph), which costs the win again
        # (measured at nb=16384, n=512, tile=512: 368 MB -> 48 MB peak).
        mx.eval(best_v, best_i)

        if cand and kb > 0:
            b0 = c0 // block_size
            nt = -(-t // block_size)                             # blocks in this tile
            pad = nt * block_size - t
            sp = s if not pad else mx.concatenate(
                [s, mx.full((bsz, n, pad), NEG_INF, dtype=s.dtype)], axis=-1)
            bv = sp.reshape(bsz, n, nt, block_size).max(axis=-1)  # [b, n, nt]
            bidx = mx.arange(b0, b0 + nt, dtype=mx.int32)
            bv = mx.where(bidx[None, :] == last, POS_INF, bv)     # newest block pinned
            blk_v, blk_i = merge_topk(
                blk_v, blk_i, bv,
                mx.broadcast_to(bidx[None, None, :], (bsz, n, nt)), kb)
            mx.eval(blk_v, blk_i)

    mask = None
    if cand:
        keep_all = mx.put_along_axis(keep_all, blk_i, blk_v > NEG_INF, axis=-1)
        mask = mx.repeat(keep_all[..., :nblocks], block_size, axis=-1)[..., :nb]
    return best_v, best_i, mask


def _row0(a: mx.array) -> mx.array:
    """``a[0]`` of a ``[1, n, d]`` pool view WITHOUT the copy integer indexing makes.

    ``pool[:, :n][0]`` materializes the whole slice (measured on a bf16 [1, 741982, 128] pool sliced to 491K rows: 1.3-1.6 ms for 126 MB), once per index layer per decode round, while
    the same rows through ``reshape`` are a view (0.1 ms) and every consumer reads the identical values. With the consumers' row gather it was 0.94 ms vs 0.20 ms, the fused
    scoring kernel 2.3-2.8 ms vs 1.6 ms."""
    return a.reshape(a.shape[1], a.shape[2]) if a.shape[0] == 1 else a[0]


class Indexer(nn.Module):
    def __init__(self, args: ModelArgs, layer_id: int):
        super().__init__()
        self.layer_id = layer_id
        self.owns_k = layer_id in args.kv_source_layers
        self.ratio = args.compress_ratio(layer_id)
        self.is_candidate_source = layer_id == args.candidate_source_layer
        self.uses_candidates = 0 <= args.candidate_source_layer < layer_id
        self.candidate_topk_blocks = args.candidate_topk_blocks
        self.candidate_block_size = args.candidate_block_size
        self.n_heads = args.index_n_heads
        self.head_dim = args.index_head_dim
        self.rope_head_dim = args.rope_head_dim
        self.index_topk = args.index_topk
        self.softmax_scale = self.head_dim ** -0.5

        self.wq_b = nn.Linear(args.q_lora_rank, self.n_heads * self.head_dim, bias=False)
        self.weights_proj = nn.Linear(args.dim, self.n_heads, bias=False)
        if self.owns_k:
            self.wk = nn.Linear(args.head_dim, self.head_dim, bias=False)
            self.k_norm = RMSNorm(self.head_dim, args.norm_eps)

    def publish_keys(self, latents: mx.array, start_pos: int, freqvec: mx.array, cache):
        """Turn this chunk's pre-RoPE latents into index keys and cache them.

        Must run before Attention overwrites the latents with their RoPE'd,
        quantized form. ``latents`` [b, g, head_dim] for groups g0.., where
        g0 = start_pos // ratio; a latent's rope position is its group's first
        token, g*ratio. ``freqvec`` is the per-layer YaRN frequency vector:
        cos/sin are computed for exactly the non-contiguous group positions
        (no dense cos/sin table is threaded through).
        """
        rd = self.rope_head_dim
        g0 = start_pos // self.ratio
        g = latents.shape[1]
        k = self.k_norm(self.wk(latents))
        k = rope_tail(k, rd, *cos_sin_groups(freqvec, g0, g, self.ratio))
        k = fake_quant_fp4_ue8m0(k, 32)
        if _donation.ENABLED:
            _donation.check("index_k.pre", cache.index_k, g, -1, start_pos)      # what is still pending on the pool BEFORE this write (e.g. last round's rollback update)
        cache.index_k[:k.shape[0], g0:g0 + g] = k
        if _donation.ENABLED:
            _donation.check("index_k", cache.index_k, g, -1, start_pos)

    def _score_candidates(self, q32: mx.array, w32: mx.array, index_k: mx.array,
                          lens: mx.array, cand) -> tuple[mx.array, mx.array]:
        """Top-``index_topk`` among the candidate blocks' positions only.

        ``q32`` [1, n, h, d], ``w32`` [1, n, h], ``index_k`` [1, nb, d], ``lens``
        [n, 1], ``cand`` = (block ids [1, n, K] int32, block valid [1, n, K] bool)
        from the candidate source's :func:`select_candidate_blocks`. Returns
        ``(positions [1, n, k] int32 in position order, scores [1, n, k] fp32)``;
        slots without a finite score hold ``-inf`` (callers filter on it).

        Per query row it gathers its own K blocks' ``bs`` key rows each (the rows
        differ: each query has its own candidate set), scores them with the SAME
        expression as the full-width path (fp32 q . k, relu, * w, head sum), masks
        positions beyond the row's visibility / the pool / invalid blocks, and takes
        the exact top-k of that [n, K*bs] row.
        """
        ids, ok = cand
        bs = self.candidate_block_size
        n, nb, d = q32.shape[1], index_k.shape[1], index_k.shape[2]
        kb = ids.shape[-1]
        t = kb * bs
        ent = (ids[0][:, :, None] * bs
               + mx.arange(bs, dtype=mx.int32)[None, None, :]).reshape(n, t)       # positions
        ent_ok = (mx.broadcast_to(ok[0][:, :, None], (n, kb, bs)).reshape(n, t)
                  & (ent < nb) & (ent < lens))
        ent_c = mx.minimum(ent, nb - 1)
        kg = mx.take(_row0(index_k), ent_c.reshape(-1), axis=0).reshape(n, t, d)
        s = mx.einsum("nhd,ntd->nht", q32[0], kg.astype(mx.float32))
        s = mx.maximum(s, 0.0) * w32[0][:, :, None]
        s = mx.sum(s, axis=1)                                                      # [n, t] fp32
        s = mx.where(ent_ok, s, NEG_INF)
        k = min(self.index_topk, t)
        pos = mx.argpartition(-s, k - 1, axis=-1)[..., :k]
        idx = mx.take_along_axis(ent_c, pos, axis=-1).astype(mx.int32)
        val = mx.take_along_axis(s, pos, axis=-1)
        order = mx.argsort(idx, axis=-1)                                            # position order
        return (mx.take_along_axis(idx, order, axis=-1)[None],
                mx.take_along_axis(val, order, axis=-1)[None])

    def __call__(self, x: mx.array, qr: mx.array, start_pos: int, offset: int,
                 freqvec: mx.array, index_k: mx.array, shared,
                 *, band: tuple[int, int] | None = None,
                 group: _DistributedGroup | None = None) -> mx.array:
        """Score and pick top-k compressed positions for each query.

        x [b, n, dim] (post-attn-norm), qr [b, n, q_lora_rank],
        index_k [b, nb, head_dim] — the owner's key cache, already sliced to the
        nb = (start_pos+n)//ratio complete groups. Returns [b, n, k] int32
        indices into the concatenated window+compressed KV, -1 = masked.

        ``band`` (with ``group``) engages the DSV41_INDEXER_QSPLIT query-row split:
        this rank computes only the rows ``[lo, hi)`` of the QUERY axis and the full
        selection is rebuilt from both ranks' bands by one padded ``all_sum``. The
        KEY side (``index_k``) is full on every rank. ``band is None`` (the default,
        and every decode/verify forward) keeps the replicated, byte-identical path.
        """
        bsz, n_full, _ = x.shape
        ratio, rd = self.ratio, self.rope_head_dim
        nb = index_k.shape[1]

        # The two query projections ALWAYS run on the full chunk (M = n_full rows),
        # banded or not. Neither GEMM is row-count invariant: ``wq_b`` is an
        # EXL3Linear whose kernel is chosen by the row count (exl3_linear.py:
        # <=16 fused simd GEMM, <=FUSED_GEMM_ROW_LIMIT=64 fused trellis GEMM,
        # else decode_full + native matmul), and MLX's native bf16 matmul
        # (``weights_proj``, 4096x64) picks an M-dependent kernel too. Projecting
        # only the band's rows therefore produced a DIFFERENT q / w for the same
        # row than the replicated run (n=78 -> band 39 crosses the 64-row EXL3
        # crossover: 2027 differing q elements; n=2048 -> band 1024: 41 differing
        # weights_proj rows), the fp4 fake-quant amplified it, and the k=512
        # boundary flipped -- the identity_3 live divergence (postmortem
        # 2026-10-11). Slicing AFTER the projections makes every band row bitwise
        # the replicated run's row: everything downstream (rope, fp4 quant, the
        # score, the top-k) is row-local. Cost: the band re-runs the two small
        # projections on the other rank's rows (~2*n*1024*8192 + 2*n*4096*64
        # FLOPs) -- the n*nb*heads*d score pass, the part the split exists to
        # halve, stays at half the rows.
        q_full = self.wq_b(qr)
        w_full = self.weights_proj(x)
        # Query-band split: slice the query axis (never batch) and shift the rope
        # positions to the band's absolute range. With ``band is None`` these two
        # branches collapse to the original expressions (arange(start, start+n)).
        if band is None:
            q0, q1 = start_pos, start_pos + n_full
        else:
            lo, hi = band
            q_full, w_full = q_full[:, lo:hi, :], w_full[:, lo:hi, :]
            q0, q1 = start_pos + lo, start_pos + hi
        n = q1 - q0

        q = q_full.reshape(bsz, n, self.n_heads, self.head_dim)
        # Query rows: exactly this rank's n positions, computed on demand.
        q = rope_tail(q, rd, *cos_sin_rows(freqvec, q0, q1))
        q = fake_quant_fp4_ue8m0(q, 32)

        w = w_full * (self.softmax_scale * self.n_heads ** -0.5)

        # visibility: group j is visible to query i once the query passed its last token
        if n <= 16:
            lens = pos_memo(("ilens", q0, q1, ratio), lambda: ((mx.arange(q0, q1) + 1) // ratio)[:, None])     # [n, 1]
        else:
            lens = ((mx.arange(q0, q1) + 1) // ratio)[:, None]                                                  # [n, 1]

        align = self.candidate_block_size if self.is_candidate_source else 1
        # D3 (audit p20-idxsplit-audit2, REPORT.md): key the tiled/untiled ROUTE on
        # the FULL chunk's row count, not the band's. The replicated run routes on
        # ``n_full``; routing a band on its own smaller ``n`` let it take a
        # different path (UNTILED vs TILED) than the run it must reproduce. The two
        # paths differ on CONSUMER layers (L1: untiled has no ``isfinite`` guard), so
        # at HIER=0 the band's consumer selection diverged (audit: 5/84 shapes; prod
        # n=78, start_pos~26.6K-53K). ``n_full`` gives the band the identical
        # route/geometry; ``band is None`` is unchanged, and this line is never the
        # one consumed under HIER=1 (the hier branch above returns first for
        # ``n > _FENCE_MIN_ROWS``), so the production path is untouched.
        tile = tiled(bsz, n_full, self.n_heads, nb, align)
        # Fused small-n scoring (DSV41_INDEXER_FUSED_SCORE): no big transient, so no tiled route.
        fused = (_FUSED_SCORE and bsz == 1 and n_full <= _FENCE_MIN_ROWS
                 and nb >= _FUSED_MIN_NB and _row_dtype(n_full) == mx.float32
                 and _fused.supported(n, self.n_heads, self.head_dim, index_k.dtype))
        if fused:
            tile = nb

        if _HIER and n > _FENCE_MIN_ROWS:
            # ---- hierarchical / streamed exact pass (M2), env-gated -----------
            # Large-n only (see the row-count guard note above): the hierarchy
            # bounds the [b, n, nb] row at prefill. Small n (decode 1 / verify 4)
            # falls through to the tiled/untiled fallback below, value-identical
            # (proven by test_dsv41_indexer_smallm_hier.py).
            # Replaces the [b, n, nb] row materialization for every exact-top-k
            # role: coarse (bf16, block maxima, stripped) -> top-(k+overfetch)
            # blocks -> streamed fp32 re-score of only those blocks' columns.
            # Layer 20's candidate mask is published off the SAME coarse maxima
            # buffer (fused; no second row pass); consumer layers (24..36)
            # compose within shared.candidates. Never allocates [b, n, nb]; the
            # exact-pass strip is sized from the KEY budget (6d+4), not the row.
            k = min(self.index_topk, nb)
            # Block size for the coarse stage == candidate_block_size when this
            # layer publishes candidates (the mask is derived from the coarse
            # block maxima, so the two grids must coincide). Verified once here.
            hier_block = _HIER_BLOCK
            if self.is_candidate_source:
                assert self.candidate_block_size == hier_block, (
                    f"DSV41_INDEXER_HIER_BLOCK ({hier_block}) must equal "
                    f"candidate_block_size ({self.candidate_block_size}) on the "
                    f"candidate-source layer")
            cmask = shared.candidates if (self.uses_candidates
                                          and shared.candidates is not None) else None
            if cmask is not None:
                # The consumer coarse pass relies on the published mask being
                # block-constant on the SAME grid as the coarse blocks (the
                # source layer derives it from block maxima at hier_block).
                # A mismatch is a configuration error: refuse loudly rather
                # than rank on a straddling block grid.
                assert self.candidate_block_size == hier_block, (
                    f"DSV41_INDEXER_HIER_BLOCK ({hier_block}) must equal "
                    f"candidate_block_size ({self.candidate_block_size}) on "
                    f"candidate-consumer layer {self.layer_id}")
            estrip = (_HIER_EXACT_STRIP if _HIER_EXACT_STRIP > 0
                      else hier_strip_for_budget(bsz, n, self.head_dim,
                                                 int(_HIER_EXACT_MB * (1 << 20)),
                                                 block=hier_block))
            _log_hier_geometry(bsz, n, self.head_dim, estrip, hier_block)
            hier_ids = [] if (_hier._CAND_KERNEL and self.is_candidate_source) else None
            with span("attn.indexer.score"):
                v, i, blk = _hier.hierarchical_topk_prod(
                    q.astype(mx.float32), index_k, w.astype(mx.float32), lens,
                    k, hier_block, _HIER_STRIP, estrip, _HIER_OVERFETCH,
                    cand_mask=cmask,
                    cand_src=((self.candidate_topk_blocks, self.candidate_block_size)
                              if self.is_candidate_source else None),
                    consumer_skip=_HIER_CONSUMER_SKIP,
                    cand_ids=(getattr(shared, "candidate_ids", None) if (self.uses_candidates and cmask is not None) else None),
                    ids_out=hier_ids)
            if self.is_candidate_source:
                shared.candidates = blk
                shared.candidate_ids = hier_ids[0] if hier_ids else None   # published only with DSV41_HIER_CAND_KERNEL (the consumer kernel path); otherwise None as before
            valid = mx.isfinite(v) & (i < lens.astype(mx.int32)[None])
            return _finish_rows(mx.where(valid, i + offset, mx.array(-1, mx.int32)),
                                band, n_full, group)

        # ---- candidate-gather (DSV41_INDEXER_CAND_GATHER), small n only ------
        # ``gather_src``: this layer publishes its selected block ids. A consumer
        # whose forward found ids ranks inside those blocks' key rows only.
        gather_src = (_CAND_GATHER and self.is_candidate_source
                      and bsz == 1 and n_full <= _FENCE_MIN_ROWS
                      and nb >= _CAND_GATHER_MIN_NB and _row_dtype(n_full) == mx.float32)
        if (_CAND_GATHER and self.uses_candidates and bsz == 1
                and n_full <= _FENCE_MIN_ROWS and nb >= _CAND_GATHER_MIN_NB
                and _row_dtype(n_full) == mx.float32
                and getattr(shared, "candidate_ids", None) is not None):
            with span("attn.indexer.score"):
                gidx, gval = self._score_candidates(
                    q.astype(mx.float32), w.astype(mx.float32), index_k, lens,
                    shared.candidate_ids)
            visible = mx.isfinite(gval) & (gidx < lens.astype(mx.int32)[None])
            return _finish_rows(mx.where(visible, gidx + offset, mx.array(-1, mx.int32)),
                                band, n_full, group)

        if tile < nb:
            # ---- tiled path: one [b, n, heads, tile] score transient at a time
            k = min(self.index_topk, nb)
            mask = shared.candidates if (self.uses_candidates
                                         and shared.candidates is not None) else None
            impl = _tiled_scores_merge if _TILED_IMPL == "merge" else _tiled_scores_buffer
            ids = [] if (gather_src and _TILED_IMPL != "merge") else None
            extra = {"ids_out": ids} if ids is not None else {}
            with span("attn.indexer.score"):
                v, i, blk = impl(
                    q.astype(mx.float32), index_k, w.astype(mx.float32), lens, nb, k, tile,
                    cand_mask=mask,
                    cand_src=((self.candidate_topk_blocks, self.candidate_block_size)
                              if self.is_candidate_source else None), **extra)
            if self.is_candidate_source:
                shared.candidates = blk
                shared.candidate_ids = ids[0] if ids else None
            if _TILED_IMPL == "merge":
                # round-1 result order: value-descending with finite slots first
                order = mx.argsort(i, axis=-1)
                i = mx.take_along_axis(i, order, axis=-1)
                v = mx.take_along_axis(v, order, axis=-1)
            valid = mx.isfinite(v) & (i < lens.astype(mx.int32)[None])
            return _finish_rows(mx.where(valid, i + offset, mx.array(-1, mx.int32)),
                                band, n_full, group)

        # ---- untiled reference path ----
        with span("attn.indexer.score"):
            if fused:
                # q is on the fp4 grid and the keys are bf16: both exact in bf16, products exact in fp32.
                scores = _fused.scores(q[0].astype(mx.bfloat16), _row0(index_k),
                                       w[0].astype(mx.float32))[None]     # [1, n, nb] fp32
            else:
                scores = mx.einsum("bshd,btd->bsht", q.astype(mx.float32),
                                   index_k.astype(mx.float32))
                scores = mx.maximum(scores, 0.0) * w[..., None].astype(mx.float32)
                # head-sum stays fp32; the STORED row takes the same precision as the
                # tiled path's buffer (``_row_dtype(n)``: bf16 by default, fp32 at
                # small n under L2-full) so the two paths and the
                # DSV41_INDEXER_ROW_BF16 A/B are directly comparable.
                scores = mx.sum(scores, axis=2).astype(_row_dtype(n))     # [b, n, nb]

            vis = mx.arange(nb)[None, :] < lens                            # [n, nb]
            scores = mx.where(vis[None], scores, NEG_INF)

            if self.is_candidate_source:
                ids = [] if gather_src else None
                shared.candidates = select_candidate_blocks(
                    scores, lens, self.candidate_topk_blocks, self.candidate_block_size, ids)
                shared.candidate_ids = ids[0] if ids else None
            elif self.uses_candidates and shared.candidates is not None:
                scores = mx.where(shared.candidates, scores, NEG_INF)

            k = min(self.index_topk, nb)
            idx = mx.argpartition(-scores, k - 1, axis=-1)[..., :k].astype(mx.int32)
            idx = mx.sort(idx, axis=-1)                              # position order
        visible = idx < lens.astype(mx.int32)[None]
        return _finish_rows(mx.where(visible, idx + offset, mx.array(-1, mx.int32)),
                            band, n_full, group)