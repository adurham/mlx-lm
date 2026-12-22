# Vendored from PipeNetwork/deepseek-v41-mlx (Apache-2.0), upstream a9567ae plus the
# node-local MTP/DSpark port edits (exo docs phase 3). See README.md here.
"""DeepSeek-V4.1 block and full model (text stack).

The block wires Hyper-Connections in V4.1's *staggered* form: the coefficient
set a sub-layer computes is consumed by the **next** sub-layer's collapse.
Attention collapses with the previous layer's FFN ``pre`` (identity one-hot at
the start), the FFN collapses with this layer's attention ``pre``, and the LM
head collapses with the last layer's FFN ``pre``.

Cross-layer sharing flows through a per-forward :class:`SharedState`, mirroring
the reference's process-global ``SharedAttentionRuntime``: kv sources publish
their compressed-KV cache and index-key cache, index sources publish their
top-k selection, the candidate source publishes its block mask, and every layer
in between consumes the most recent value. Layers run top-down, so every source
writes before its consumers read.

Engram layers apply their gated n-gram lookup to the hc-expanded stream
*before* the block runs, exactly as the reference does in ``Transformer.forward``.
"""

from __future__ import annotations

import numpy as np
import mlx.core as mx
import mlx.nn as nn

from .attention import Attention
from .cache import ModelCache
from .config import ModelArgs
from .engram import Engram, EngramHasher
from .hyper_connections import hc_mixes, hc_post, hc_pre, make_identity_pre_mix
from .layers import RMSNorm
from . import donation_probe as _donation
from . import moe as _moe
from . import subprof as _sp
from .moe import MoE
from .hc_fused import hc_expand, mixes_and_collapse
from ...profiler import span

import logging
import contextlib
import os
from collections.abc import Callable

# Fused hyper-connection kernels (hc_fused.py). "0" selects the reference ops.
_HC_FUSED = os.environ.get("DSV41_HC_FUSED", "1") == "1"
# Queue each block's GPU work as soon as it is built (same results, earlier start).
_ASYNC_EVAL = os.environ.get("DSV41_ASYNC_EVAL", "1") == "1"
#: DSV41_ENGRAM_CHAIN=0 restores the old shape (every engram table prefetched at the top of a decode forward).
_ENGRAM_CHAIN = os.environ.get("DSV41_ENGRAM_CHAIN", "1") == "1"
#: EXO_DSV41_DOT_LAYER_AT=N (diagnostic, default off): on the Nth decode / verify forward (<= 16 rows) write the lazy graph of the layers in EXO_DSV41_DOT_LAYERS (default
#: 0,1,2,3,5,20,24,42) to /tmp/dsv41_layer<L>_pid<PID>.dot just before each is submitted -- an exact per-layer kernel-launch inventory (mx.export_to_dot).
_DOT_LAYER_AT = int(os.environ.get("EXO_DSV41_DOT_LAYER_AT", "0") or 0)
_DOT_LAYERS = {int(x) for x in os.environ.get("EXO_DSV41_DOT_LAYERS", "0,1,2,3,5,20,24,42").split(",") if x.strip()}
_DOT_FWD = [0]
#: DSV41_DUMMY_LAUNCH=K (PROFILING ONLY, default 0): after every layer of a decode / verify forward run K dependent no-op adds (``h + 0``) -- K extra tiny kernel launches per layer, so
#: (round_ms(K) - round_ms(0)) / (K * n_layers) is the marginal cost of one small dependent launch in this pipeline.
_DUMMY_LAUNCH = int(os.environ.get("DSV41_DUMMY_LAUNCH", "0") or 0)
#: DSV41_ENGRAM_CHAIN_PREFILL=1 (default OFF) applies the same chain to PREFILL forwards: only the first table is read at the top of the forward, the second right after the first is consumed. A 1826-row delta
#: needs ~175K preads (two tables x weight + scale, ~44K unique rows each) and the layer-1 lookup WAITS 0.39 s for them (EXO_PREFILL_LAYER_PROF=split: L01 attention half wall 479 ms, GPU 91 ms) because
#: both tables' reads compete for the same pool and SSD; the second table is not needed until layer 14, 2.5 s later.
_ENGRAM_CHAIN_PREFILL = os.environ.get("DSV41_ENGRAM_CHAIN_PREFILL", "0") == "1"
#: DSV41_ENGRAM_DEFER=0 restores the old order (host read of the verify ids, hashing and prefetch BEFORE layer 0 is built).
_ENGRAM_DEFER = os.environ.get("DSV41_ENGRAM_DEFER", "1") == "1"
#: DSV41_PREFILL_ASYNC_COLLECTIVES=1 (default OFF): once ``DSV41_PREFILL_ASYNC_AFTER`` (6) deep forwards (>= DSV41_PREFILL_ASYNC_MIN_ROWS = 512 rows, warmup chunks included) have completed in this process, prefill forwards
#: stop host-syncing every collective (``collective.sync_collectives``): all_sum results feed the next op through the graph like in decode, the engine's every-2-layers fence bounds how far a rank can run ahead (<= 2 layers),
#: and the host no longer drains the GPU, waits for the CPU-stream all_sum and re-encodes behind it 80 times per prefill. The always-sync rule exists for first-use JIT skew (a rank compiling a kernel for 4-7 s while its peer's
#: command buffer waits past the Metal watchdog): by the sixth deep forward every prefill kernel has compiled on both ranks. Anything shallower or earlier keeps the host-synchronised path.
_PREFILL_ASYNC = os.environ.get("DSV41_PREFILL_ASYNC_COLLECTIVES", "0") == "1"
_PREFILL_ASYNC_AFTER = int(os.environ.get("DSV41_PREFILL_ASYNC_AFTER", "6") or 6)
_PREFILL_ASYNC_MIN_ROWS = int(os.environ.get("DSV41_PREFILL_ASYNC_MIN_ROWS", "512") or 512)
_DEEP_FORWARDS = [0]


_ASYNC_LOGGED = [0]


def _prefill_async_ok(rows: int) -> bool:
    ok = _PREFILL_ASYNC and rows >= _PREFILL_ASYNC_MIN_ROWS and _DEEP_FORWARDS[0] >= _PREFILL_ASYNC_AFTER
    if ok:
        _ASYNC_LOGGED[0] += 1
        if _ASYNC_LOGGED[0] <= 3:                      # visible proof in the lane log that the unsynced path is the one being measured
            logging.getLogger(__name__).warning("[prefill-async] collectives NOT host-synced for this %d-row forward (deep forwards so far: %d, after=%d)",
                                                rows, _DEEP_FORWARDS[0], _PREFILL_ASYNC_AFTER)
    return ok


def engram_prefetch_plan(layers, hashes, n: int, chain_enabled: bool):
    """Which engram row reads to issue at the top of a forward, and which to issue later.

    Returns ``(issue_now, chain_next)``: ``issue_now`` is a list of ``(table, hashes_for_that_table)``; ``chain_next`` maps ``id(table)`` to the ``(table, hashes)`` to prefetch right after
    ``table`` has been consumed. Decode / verify forwards (n <= 16 rows) with more than one table issue ONLY the first read now: issued together, the later tables' reads (needed 30+ ms
    later) queue on the same worker pool as the first (needed ~2 ms later) and slow it about 2x. Prefill chunks keep the all-at-once shape (the reads there are large and the layers slow)."""
    chain = []
    for layer in layers:
        emb = getattr(layer.engram, "embed", None) if layer.engram is not None else None
        if hasattr(emb, "prefetch"):
            chain.append((emb, hashes[:, :, layer.engram.layer_hash_index]))
    if chain_enabled and (n <= 16 or _ENGRAM_CHAIN_PREFILL) and len(chain) > 1:
        return chain[:1], {id(chain[i][0]): chain[i + 1] for i in range(len(chain) - 1)}
    return chain, {}

# Module logger for the once-only fence-hook failure report.
logger = logging.getLogger(__name__)


def image_rows(vl_mask, start_pos: int, b: int, n: int):
    """This forward's slice of the turn's image-row mask, or None.

    ``vl_mask`` is (1, S) bool over absolute positions (True = image-span row)
    or None. Returns a (b, n) bool array when any row of
    [start_pos, start_pos + n) is an image row, else None -- so a text forward,
    a later prefill piece past the span, and every decode row take the
    unmasked path, op for op identical to a model without vision.
    """
    if vl_mask is None:
        return None
    vl = np.asarray(vl_mask, dtype=bool).reshape(1, -1)
    if start_pos >= vl.shape[1]:
        return None
    seg = np.zeros((b, n), dtype=bool)
    part = vl[:, start_pos:start_pos + n]
    seg[:, :part.shape[1]] = part
    return seg if seg.any() else None


class SharedState:
    """What attention layers hand down the stack instead of recomputing.

    Fresh per forward; every source writes before its consumers read."""

    def __init__(self):
        self.kv_src_cache = None       # LayerCache of the most recent kv source
        self.index_src_cache = None    # LayerCache of the most recent index-key owner
        self.topk_idxs = None          # [b, n, k] from the most recent index source
        self.candidates = None         # [b, n, nb] bool from the candidate source
        self.candidate_ids = None      # ([b, n, K] block ids, [b, n, K] valid) from the candidate source, small-n gather only
        self.image_mask = None         # [b, n] bool, True on image-span rows (VL routing bias)


# Profiling hook (exo EXO_PREFILL_LAYER_PROF=split): when set, a multi-row forward evaluates the layer's residual stream right after the attention half and right after the FFN half and calls
# ``_SPLIT_HOOK(layer_id, "attn" | "ffn")`` so the caller can read the GPU-busy time of each half. None (the default) costs one global read per layer.
_SPLIT_HOOK: "Callable[[int, str], None] | None" = None


def set_split_hook(fn: "Callable[[int, str], None] | None") -> None:
    global _SPLIT_HOOK
    _SPLIT_HOOK = fn


class Block(nn.Module):
    def __init__(self, layer_id: int, args: ModelArgs):
        super().__init__()
        self.layer_id = layer_id
        self.norm_eps = args.norm_eps
        self.hc_mult = args.hc_mult
        self.hc_iters = args.hc_sinkhorn_iters
        self.hc_eps = args.hc_eps

        self.attn = Attention(layer_id, args)
        self.ffn = MoE(args)
        self.ffn.layer_id = layer_id
        self.attn_norm = RMSNorm(args.dim, args.norm_eps)
        self.ffn_norm = RMSNorm(args.dim, args.norm_eps)

        mix_hc = (2 + args.hc_mult) * args.hc_mult
        hc_dim = args.hc_mult * args.dim
        self.hc_attn_fn = mx.zeros((mix_hc, hc_dim), dtype=mx.float32)
        self.hc_ffn_fn = mx.zeros((mix_hc, hc_dim), dtype=mx.float32)
        self.hc_attn_base = mx.zeros((mix_hc,), dtype=mx.float32)
        self.hc_ffn_base = mx.zeros((mix_hc,), dtype=mx.float32)
        self.hc_attn_scale = mx.zeros((3,), dtype=mx.float32)
        self.hc_ffn_scale = mx.zeros((3,), dtype=mx.float32)

        if layer_id in args.engram_layer_ids:
            self.engram = Engram(args, args.engram_layer_ids.index(layer_id))
        else:
            self.engram = None

    def __call__(self, x: mx.array, pre_mix: mx.array, start_pos: int,
                 cache, shared):
        """x [b, s, hc, d]; pre_mix [b, s, hc] from the previous sub-layer.
        Returns (x, ffn_pre) — ffn_pre feeds the next layer (or the head)."""
        if _HC_FUSED and self.hc_mult == 4:
            return self._fused_call(x, pre_mix, start_pos, cache, shared)
        residual = x
        attn_pre, attn_post, attn_comb = hc_mixes(
            x, self.hc_attn_fn, self.hc_attn_scale, self.hc_attn_base,
            self.hc_mult, self.hc_iters, self.norm_eps, self.hc_eps)
        h = hc_pre(x, pre_mix)
        with span("attn"):
            h = self.attn(self.attn_norm(h), start_pos, cache, shared)
        x = hc_post(h, residual, attn_post, attn_comb)

        residual = x
        ffn_pre, ffn_post, ffn_comb = hc_mixes(
            x, self.hc_ffn_fn, self.hc_ffn_scale, self.hc_ffn_base,
            self.hc_mult, self.hc_iters, self.norm_eps, self.hc_eps)
        h = hc_pre(x, attn_pre)
        with span("ffn"):
            h = self.ffn(self.ffn_norm(h), getattr(shared, "image_mask", None))
        x = hc_post(h, residual, ffn_post, ffn_comb)
        return x, ffn_pre

    def _fused_call(self, x, pre_mix, start_pos, cache, shared):
        pol = _moe._ACTIVE_POLICY
        dup_hc = bool(pol is not None and "dup_hc" in pol.ablate and x.shape[1] <= 16)       # PROFILING ONLY: numerically identical, executed twice
        h, attn_pre, attn_post, attn_comb = mixes_and_collapse(
            x, self.hc_attn_fn, self.hc_attn_scale, self.hc_attn_base, pre_mix,
            self.hc_iters, self.norm_eps, self.hc_eps)
        if dup_hc:
            h = h + 0.0 * mixes_and_collapse(x, self.hc_attn_fn, self.hc_attn_scale, self.hc_attn_base, pre_mix,
                                             self.hc_iters, self.norm_eps, self.hc_eps)[0]
        _bis = _donation.LAYERS and x.shape[1] <= 16          # DIAGNOSTIC (DSV41_DONATION_PROBE=layers): forced eval between blocks, prints blocks that needed a big transient
        lid = getattr(self, "layer_id", -1)
        if _bis:
            _donation.seg("n=%d L%d b1 mixes_collapse(attn)" % (x.shape[1], lid), h, attn_pre, attn_post, attn_comb)
        with span("attn"):
            h = self.attn(self.attn_norm(h), start_pos, cache, shared)
        if _bis:
            _donation.seg("n=%d L%d b2 attn" % (x.shape[1], lid), h)
        x = hc_expand(h, x, attn_post, attn_comb)
        if dup_hc:
            x = x + 0.0 * hc_expand(h, x, attn_post, attn_comb)
        if _SPLIT_HOOK is not None and x.shape[1] > 16:
            mx.eval(x)
            _SPLIT_HOOK(lid, "attn")
        if _bis:
            _donation.seg("n=%d L%d b3 hc_expand(attn)" % (x.shape[1], lid), x)
        h, ffn_pre, ffn_post, ffn_comb = mixes_and_collapse(
            x, self.hc_ffn_fn, self.hc_ffn_scale, self.hc_ffn_base, attn_pre,
            self.hc_iters, self.norm_eps, self.hc_eps)
        if dup_hc:
            h = h + 0.0 * mixes_and_collapse(x, self.hc_ffn_fn, self.hc_ffn_scale, self.hc_ffn_base, attn_pre,
                                             self.hc_iters, self.norm_eps, self.hc_eps)[0]
        if _bis:
            _donation.seg("n=%d L%d b4 mixes_collapse(ffn)" % (x.shape[1], lid), h, ffn_pre, ffn_post, ffn_comb)
        with span("ffn"):
            h = self.ffn(self.ffn_norm(h), getattr(shared, "image_mask", None))
        if _bis:
            _donation.seg("n=%d L%d b5 ffn" % (x.shape[1], lid), h)
        x_in = x
        x = hc_expand(h, x, ffn_post, ffn_comb)
        if dup_hc:
            x = x + 0.0 * hc_expand(h, x_in, ffn_post, ffn_comb)
        if _SPLIT_HOOK is not None and x.shape[1] > 16:
            mx.eval(x)
            _SPLIT_HOOK(lid, "ffn")
        return x, ffn_pre


class Model(nn.Module):
    """embed -> expand to hc copies -> blocks -> collapse (last ffn_pre) -> logits."""

    model_args = ModelArgs

    def __init__(self, args: ModelArgs, token_map=None):
        super().__init__()
        self.args = args
        self.hc_mult = args.hc_mult
        self.embed = nn.Embedding(args.vocab_size, args.dim)
        self.layers = [Block(i, args) for i in range(args.n_layers)]
        self.norm = RMSNorm(args.dim, args.norm_eps)
        self.head = nn.Linear(args.dim, args.vocab_size, bias=False)
        self.mtp = None
        if args.n_mtp_layers:
            from .mtp import DSparkHead
            self.mtp = DSparkHead(args)
        self.engram_hasher = None
        if args.engram_layer_ids and token_map is not None:
            self.set_token_map(token_map)
        # test hook: remap which source each consumer reads (negative control)
        self._break_sharing = False
        # prefill orchestration (prefill.py): commit the chunk every N layers of
        # a multi-row forward by evaluating (h, pre_mix). 0 disables. Set only
        # by prefill.prefill()/warmup(); single-row forwards are never fenced.
        self._fence_every = 0
        # Liveness hook keyed to the fence (design: Fix A). Optional callable,
        # invoked after each fence eval of a multi-row forward. Observation-only:
        # implementors must not take locks, touch model state, or call mx.*.
        # Resolved once per forward; set/restored by prefill.prefill()/warmup().
        self._fence_hook: Callable[[], None] | None = None
        # Latched if the hook ever raises, so a broken hook cannot repeat.
        self._fence_hook_failed = False

    def set_token_map(self, token_map):
        self.engram_hasher = EngramHasher(self.args, token_map)

    def make_cache(self, bsz: int = 1, max_seq_len: int | None = None,
                   dtype=mx.float32) -> ModelCache:
        return ModelCache(self.args, bsz, max_seq_len, dtype)

    def __call__(self, input_ids: mx.array, cache: ModelCache,
                 last_logit_only: bool = False, return_taps: bool = False,
                 argmax: bool = False, logprobs: int = 0):
        # First calls per input shape host-sync every collective, so a rank
        # still JIT-building kernels for the shape cannot leave its peer's
        # GPU waiting inside a command buffer past the Metal watchdog
        # (collective.py). Keyed on (rows, flags); decode/verify shapes warm
        # after 2 calls each.
        from . import collective as _coll
        key = ("body", int(input_ids.shape[1]), bool(last_logit_only),
               bool(return_taps), bool(argmax), int(logprobs), _moe.policy_key())
        # Multi-row forwards (prefill chunks) always host-sync their
        # collectives: each chunk runs ~0.1 s/layer, so a rank that falls a few
        # layers behind leaves its peer's command buffer waiting past the Metal
        # watchdog (measured: 1.9K-token prompt, 512-row pieces, rank 0 timed
        # out on the third 512-row piece once warm_guard had stopped syncing).
        # Cost is negligible at this granularity; decode/verify (<=16 rows)
        # keep the fast in-graph path after warmup.
        rows = int(input_ids.shape[1])
        if rows > 16:
            guard = contextlib.nullcontext() if _prefill_async_ok(rows) else _coll.sync_collectives()
        else:
            guard = _coll.warm_guard(key)
        with guard:
            out = self._forward(input_ids, cache, last_logit_only=last_logit_only,
                                return_taps=return_taps, argmax=argmax,
                                logprobs=logprobs)
        if rows >= _PREFILL_ASYNC_MIN_ROWS:
            _DEEP_FORWARDS[0] += 1
        return out

    def _engram_hashes(self, input_ids, start_pos: int, cache, img, n: int):
        """Host side of the engram lookup: n-gram hash ids for these rows (reads the ids back from the device), and the row-read prefetches.
        Returns ``(hashes, chain_next)`` (see ``engram_prefetch_plan``)."""
        ids_np = np.array(input_ids, dtype=np.int64)
        hashes = self.engram_hasher(ids_np, start_pos, cache.engram_ids,
                                    None if img is None else ~img)
        chain_next = {}
        if getattr(self, "_host_engram", False):
            issue_now, chain_next = engram_prefetch_plan(self.layers, hashes, n, _ENGRAM_CHAIN)
            for emb, hh in issue_now:
                emb.prefetch(hh, urgent=True)
        else:
            hashes = mx.array(hashes)                # [b, n, n_engram_layers, cols]
        return hashes, chain_next

    def _forward(self, input_ids: mx.array, cache: ModelCache,
                 last_logit_only: bool = False, return_taps: bool = False,
                 argmax: bool = False, logprobs: int = 0):
        """input_ids [b, n] continue the sequence at cache.offset. Advances the cache.

        ``return_taps`` additionally returns ``{layer_id: hc_mean_hidden}`` for
        every layer in ``args.dspark_target_layer_ids`` -- the DSpark context
        feed. Production captures the same quantity (``h.mean(axis=2)`` after
        each tapped layer) into a module-level side channel; returning it is the
        same information without the global.
        """
        start_pos = cache.offset
        b, n = input_ids.shape
        dot_now = False
        if _DOT_LAYER_AT and n <= 16:
            _DOT_FWD[0] += 1
            dot_now = _DOT_FWD[0] == _DOT_LAYER_AT

        # Image-span rows of THIS forward (reference Transformer.forward:
        # image_mask = token_types >= 0). ``vl_mask`` is installed by the caller
        # for an image-carrying turn (absolute positions, True = image row);
        # rows past it, every text forward and every decode row get None, so
        # the text path is unchanged op for op.
        img = image_rows(getattr(self, "vl_mask", None), start_pos, b, n)

        hashes = None
        chain_next = {}
        defer_hash = False
        if self.engram_hasher is not None:
            if _ENGRAM_DEFER and getattr(self, "_host_engram", False) and n <= 16:
                # Decode / verify: the ids are the draft head's lazy output, and reading them on the host blocks until the draft has run -- with nothing queued behind it,
                # the host then hashes, prefetches and builds layer 0 while the GPU idles. Start the draft now and do the host read at the FIRST ENGRAM LAYER: the layers
                # before it are built and queued behind the draft while the GPU is still busy. Same ops, same values.
                mx.async_eval(input_ids)
                defer_hash = True
            else:
                hashes, chain_next = self._engram_hashes(input_ids, start_pos, cache, img, n)
        elif self.args.engram_layer_ids:
            raise RuntimeError(
                "model has engram layers but no token map — call "
                "set_token_map() (load.py builds it from the release tokenizer)")

        h = self.embed(input_ids)
        h = mx.broadcast_to(h[:, :, None, :], (b, n, self.hc_mult, h.shape[-1]))

        pre_mix = make_identity_pre_mix(b, n, self.hc_mult)
        shared = SharedState()
        engram_mask = None
        if img is not None:
            shared.image_mask = mx.array(img)
            engram_mask = mx.array(~img)
        tap_ids = set(self.args.dspark_target_layer_ids) if return_taps else set()
        taps = {}
        _sp.fence(0, "pre", n, h)                    # split2 profile: embed + engram hashing/prefetch issue (inert without a profiler hook)
        # Prefill fence (prefill.py): during a multi-row forward, commit the
        # chunk every ``_fence_every`` layers. Same ops, same dtypes -- only the
        # command-buffer boundaries move, so results are bit-identical to an
        # unfenced run; the point is to bound the transient memory a chunk's
        # lazy graph holds (indexer scores / sparse-attn gathers).
        fence = getattr(self, "_fence_every", 0) if n > 1 else 0
        # Liveness hook, resolved ONCE per forward (design: Fix A). A plain
        # Python callable invoked after each fence eval; see the contract in
        # __init__. `fence` is already 0 for single-row forwards, so a decode
        # never resolves or calls it.
        hook = getattr(self, "_fence_hook", None) if fence else None
        for layer in self.layers:
            if defer_hash and layer.engram is not None and hashes is None:
                hashes, chain_next = self._engram_hashes(input_ids, start_pos, cache, img, n)
            if layer.engram is not None and not (_moe._ACTIVE_POLICY is not None and "engram" in _moe._ACTIVE_POLICY.ablate and n <= 16):   # abl=engram: PROFILING ONLY
                h_in = h
                h = layer.engram(h, hashes[:, :, layer.engram.layer_hash_index],
                                 engram_mask)
                _sp.fence(layer.layer_id, "engr", n, h)     # split2 profile: the engram layer's lookup wait + GPU work
                if _donation.LAYERS and n <= 16:      # DIAGNOSTIC: is the big temporary inside the engram call or in the rest of the layer?
                    _donation.seg("n=%d L%d engram" % (n, layer.layer_id), h)
                if chain_next:
                    nxt = chain_next.get(id(getattr(layer.engram, "embed", None)))
                    if nxt is not None:
                        nxt[0].prefetch(nxt[1])
                if _moe._ACTIVE_POLICY is not None and "dup_engram" in _moe._ACTIVE_POLICY.ablate and n <= 16:      # PROFILING ONLY
                    h = h + 0.0 * layer.engram(h_in, hashes[:, :, layer.engram.layer_hash_index], engram_mask)
            # the draft head reads the INPUT of its target layers (reference
            # Transformer.forward), not their output
            if layer.layer_id in tap_ids:
                taps[layer.layer_id] = h.mean(axis=2)
            if self._break_sharing and not layer.attn.is_kv_source and layer.attn.ratio:
                shared_use = SharedState()           # sever the link: consumers see nothing
                shared_use.kv_src_cache = shared.kv_src_cache
                shared_use.index_src_cache = shared.index_src_cache
                shared_use.image_mask = shared.image_mask
                zero = mx.full(shared.topk_idxs.shape, -1, dtype=mx.int32) \
                    if shared.topk_idxs is not None else None
                shared_use.topk_idxs = zero
                h, pre_mix = layer(h, pre_mix, start_pos, cache, shared_use)
            else:
                h, pre_mix = layer(h, pre_mix, start_pos, cache, shared)
            if _DUMMY_LAUNCH and n <= 16:
                for _ in range(_DUMMY_LAUNCH):
                    h = h + 0
            if _donation.LAYERS and n <= 16:      # DIAGNOSTIC (DSV41_DONATION_PROBE=layers): forced eval per layer, prints layers that needed a big temporary
                _donation.seg("n=%d L%d" % (n, layer.layer_id), h, pre_mix)
            if dot_now and layer.layer_id in _DOT_LAYERS:
                try:
                    mx.export_to_dot("/tmp/dsv41_layer%d_pid%d.dot" % (layer.layer_id, os.getpid()), h, pre_mix)
                except Exception:
                    pass
            if _ASYNC_EVAL:
                mx.async_eval(h, pre_mix)
            if fence and layer.layer_id % fence == fence - 1:
                mx.eval(h, pre_mix)
                # Liveness beat, keyed to committed compute. Observation-only:
                # a hook bug must NEVER propagate into Model.__call__ nor repeat
                # every fence, so it is logged once and disabled on failure.
                if hook is not None:
                    self._fence_layer = layer.layer_id   # read by observation hooks (EXO_PREFILL_LAYER_PROF); costs one attribute store per fence
                    try:
                        hook()
                    except Exception:
                        logger.warning(
                            "prefill fence liveness hook raised; disabling it "
                            "for this model", exc_info=True)
                        self._fence_hook = None
                        self._fence_hook_failed = True
                        hook = None

        h = hc_pre(h, pre_mix)                       # collapse with the last ffn_pre
        h = self.norm(h)
        if last_logit_only:
            h = h[:, -1:]
        lp = None
        if argmax and logprobs:
            # ``logprobs`` = top-k count: also return exact log-probs (selected
            # token + top-k) next to the greedy ids, as an extra return value.
            hh = h.astype(mx.float32)
            if hasattr(self.head, "topk_logprobs"):
                logits, lp = self.head.topk_logprobs(hh, int(logprobs))
            else:
                from . import logprobs as _lp
                y = self.head(hh)
                ids, sel, tid, tlp = _lp.from_logits(y, int(logprobs))
                shp = y.shape[:-1]
                logits = ids.reshape(shp)
                lp = {"selected": sel.reshape(shp),
                      "top_ids": tid.reshape(*shp, tid.shape[-1]),
                      "top_logprobs": tlp.reshape(*shp, tlp.shape[-1])}
        elif argmax and hasattr(self.head, "argmax"):
            logits = self.head.argmax(h.astype(mx.float32))   # token ids [b, n]
        elif argmax:
            logits = mx.argmax(self.head(h.astype(mx.float32)), axis=-1).astype(mx.int32)
        else:
            logits = self.head(h.astype(mx.float32))   # fp32 logits, as the reference
            if _moe._ACTIVE_POLICY is not None and "dup_head" in _moe._ACTIVE_POLICY.ablate and n <= 16:       # PROFILING ONLY
                logits = logits + 0.0 * self.head(h.astype(mx.float32))
        _sp.fence(0, "head", n, logits)                 # split2 profile: final collapse + norm + head
        cache.offset = start_pos + n
        if lp is not None:
            return (logits, taps, lp) if return_taps else (logits, lp)
        if return_taps:
            return logits, taps
        return logits