# Vendored from PipeNetwork/deepseek-v41-mlx (Apache-2.0), upstream a9567ae plus the
# node-local MTP/DSpark port edits (exo docs phase 3). See README.md here.
"""V4.1 attention — MLA over a sliding window plus shared compressed positions.

One layer:

* queries through a low-rank bottleneck (``wq_a`` -> ``q_norm`` -> ``wq_b``),
  rope on the last 64 channels (no per-head q normalization — that was V4);
* a **single** shared 512-d KV vector per position (key and value are the same
  tensor), FP8 fake-quantized whole — rope tail included — before caching;
* every layer attends over the last ``window_size`` tokens; layers with
  ``compress_ratio > 0`` additionally attend over ``index_topk`` compressed
  positions. Only kv_source layers *produce* the compressed cache and only
  index_source layers *select* — everything else consumes through the per-forward
  ``shared`` state, exactly mirroring the reference's SharedAttentionRuntime;
* the attention output gets the rope **inverse** applied to its tail, then the
  grouped block-diagonal ``wo_a`` (einsum over a reshape — which is why wo_a can
  never be MLX-quantized) and the shared ``wo_b``.

Rope: compressing layers use YaRN on ``compress_rope_theta``; pure sliding-window
layers use the base theta with YaRN off. One freqs table serves the queries, the
window KV, the compressed latents (at each group's first-token position), the
indexer, and the inverse on the way out.

The forward is chunk-general: full prefill, chunked prefill and 1-token decode
are the same code path.
"""

from __future__ import annotations

import os

import mlx.core as mx

from . import collective as _coll
from . import donation_probe as _donation
from . import moe as _moe
from . import subprof as _sp
import mlx.nn as nn

from .compressor import Compressor
from .config import ModelArgs
from .fakequant import fake_quant_fp4_e4m3, fake_quant_fp8_ue8m0
from .indexer import Indexer, query_band
from .layers import (RMSNorm, cos_sin_at, cos_sin_groups, cos_sin_rows, pos_memo, rope_freqs, rope_tail,
                     shared_rope_freqs)
from .sparse_attention import sparse_attn
from ...profiler import span

# Prefill query-row cap handed to ``sparse_attn``'s tiled loop. The loop fences
# (mx.eval) once per query tile, so this is BOTH the compile/tile size and the
# per-call sync count at prefill: at 2048-row chunks, chunk=64 => 32 tiles+syncs
# per layer per call; chunk=256 => 8. Read once at import (like the sparse
# module's own knobs). Does NOT touch decode: the fence is skipped for
# single-row forwards regardless. A/B knob: DSV41_SPARSE_PREFILL_CHUNK.
_PREFILL_CHUNK = int(os.environ.get("DSV41_SPARSE_PREFILL_CHUNK", "256"))
# C1 column-partitioned gather gate, read here (same env, same import-time
# read) so the DEFAULT call site is byte-identical: colsplit is passed to
# sparse_attn ONLY when the gate is set. sparse_attention re-derives and
# re-checks the boundary regardless, so a mismatched value cannot mis-gather.
#
# WHY THE DEFAULTS DISAGREE (documented foot-gun; twin gate in
# sparse_attention.py). This gate defaults OFF while sparse_attention's own
# ``_COLSPLIT`` gate defaults ON (that module ships the C1 gather). At the
# production env (DSV41_SPARSE_COLSPLIT unset) this module therefore passes
# ``colsplit=None``, and sparse_attention used to reach ``_column_boundary``'s
# derivation branch -- ``int(mx.min(...))`` plus ``bool(mx.all(...).item())``,
# TWO host round-trips -- on EVERY compressing layer of EVERY decode (m=1) and
# 4-row verify forward, for nothing. That is safe again only because
# sparse_attention now gates the whole boundary derivation+check on the call's
# row count (``m > _FENCE_MIN_ROWS``). Keeping THIS default OFF stays correct
# (the default call site is byte-identical); it was never what needed changing.
_COLSPLIT = os.environ.get("DSV41_SPARSE_COLSPLIT", "0") == "1"
_DECODE_COLSPLIT = os.environ.get("DSV41_SPARSE_DECODE_COLSPLIT", "1") == "1"   # decode / verify: declare the [window | compressed] column boundary (see sparse_attention)


#: DSV41_ATTN_ALLSUM_SPLIT=P (default 1 = off): a PREFILL attention output of at least DSV41_ATTN_ALLSUM_SPLIT_MIN_ROWS (512) rows is projected (wo_a / wo_b) and all-summed in P row chunks. The all_sum is a CPU-stream
#: primitive (JACCL: ~7.4 ms for the 18 MB of a 1826-row delta, the GPU idles behind it); with chunks the collective of chunk i runs while the GPU projects chunk i+1, so only the LAST chunk's collective (1/P of the
#: payload) is exposed. Every row is projected and summed exactly as before (rows are independent in both the GEMMs and the element-wise bf16 sum): bit-identical output.
_ALLSUM_SPLIT = int(os.environ.get("DSV41_ATTN_ALLSUM_SPLIT", "1") or 1)
_ALLSUM_SPLIT_MIN_ROWS = int(os.environ.get("DSV41_ATTN_ALLSUM_SPLIT_MIN_ROWS", "512") or 512)


def _rows_pipelined_allsum(o, fn, group, parts: int):
    """all_sum of ``fn(rows)`` over ``parts`` contiguous row chunks of ``o`` ([b, n, ...]), concatenated back along axis 1."""
    n = int(o.shape[1])
    bounds = [(i * n) // parts for i in range(parts + 1)]
    outs = [_coll.all_sum(fn(o[:, a:b]), group=group) for a, b in zip(bounds, bounds[1:]) if b > a]
    return outs[0] if len(outs) == 1 else mx.concatenate(outs, axis=1)


def window_idx_matrix(wp: int, n: int, window: int) -> mx.array:
    """[n, W_eff] window indices into concat([prev_window(wp), chunk(n)]).

    Query i (concat end position wp+i) sees the last ``window`` concat positions
    that exist; -1 pads. W_eff = min(window, wp+n).
    """
    w_eff = min(window, wp + n)
    end = mx.arange(n) + wp
    start = mx.maximum(end - window + 1, 0)
    idx = start[:, None] + mx.arange(w_eff)[None, :]
    return mx.where(idx > end[:, None], mx.array(-1, mx.int32), idx.astype(mx.int32))


_POS_MEMO_ROWS = 16


def _concat_idxs(shared, idxs: mx.array, cidx: mx.array) -> mx.array:
    """``concatenate([window idxs, compressed top-k])``, built once per forward for the layers that share both operands (the non-index layers between two index layers)."""
    if idxs.shape[1] > _POS_MEMO_ROWS:
        return mx.concatenate([idxs, cidx], axis=-1)
    memo = shared.__dict__.setdefault("idx_memo", [])
    for a, b, r in memo:
        if a is idxs and b is cidx:
            return r
    r = mx.concatenate([idxs, cidx], axis=-1)
    memo.append((idxs, cidx, r))
    return r


class Attention(nn.Module):
    def __init__(self, layer_id: int, args: ModelArgs):
        super().__init__()
        self.layer_id = layer_id
        self.dim = args.dim
        self.n_heads = args.n_heads
        self.head_dim = args.head_dim
        self.rope_head_dim = args.rope_head_dim
        self.q_lora_rank = args.q_lora_rank
        self.o_lora_rank = args.o_lora_rank
        self.n_groups = args.o_groups
        self.window_size = args.window_size
        self.ratio = args.compress_ratio(layer_id)
        self.eps = args.norm_eps
        self.softmax_scale = args.head_dim ** -0.5

        self.attn_sink = mx.zeros((self.n_heads,), dtype=mx.float32)
        self.wq_a = nn.Linear(self.dim, self.q_lora_rank, bias=False)
        self.q_norm = RMSNorm(self.q_lora_rank, self.eps)
        self.wq_b = nn.Linear(self.q_lora_rank, self.n_heads * self.head_dim, bias=False)
        self.wkv = nn.Linear(self.dim, self.head_dim, bias=False)
        self.kv_norm = RMSNorm(self.head_dim, self.eps)
        self.wo_a = nn.Linear(self.n_heads * self.head_dim // self.n_groups,
                              self.n_groups * self.o_lora_rank, bias=False)
        self.wo_b = nn.Linear(self.n_groups * self.o_lora_rank, self.dim, bias=False)

        # Tensor-parallel group; set when heads / wo_a groups / wo_b inputs
        # hold one rank's slice (n_heads and n_groups are then per-rank).
        self.group = None
        self.is_kv_source = layer_id in args.kv_source_layers
        self.is_index_source = layer_id in args.index_source_layers
        if self.is_kv_source:
            self.compressor = Compressor(args, layer_id)
        if self.is_index_source:
            self.indexer = Indexer(args, layer_id)

        if self.ratio:
            orig_len, theta = args.original_seq_len, args.compress_rope_theta
        else:
            orig_len, theta = 0, args.rope_theta
        self._rope = (args.rope_head_dim, orig_len, theta, args.rope_factor,
                      args.beta_fast, args.beta_slow)
        # One [32] fp32 YaRN frequency vector per layer (was a [2*end_pos, 32]
        # cos/sin table per layer -- ~21 GiB at 1M context). cos/sin are now
        # computed per call for exactly the positions the call needs.
        self._freqvec = shared_rope_freqs(*self._rope)        # one array per distinct parameter set: layers share it (and its memoized cos/sin)

        # test hooks (negative controls)
        self._break_rope_inverse = False
        self._break_sink = False

    def _cos_sin(self, positions: mx.array):
        """cos/sin for an arbitrary token-position array (bit-exact vs the table)."""
        return cos_sin_at(self._freqvec, positions)

    def __call__(self, x: mx.array, start_pos: int, cache, shared) -> mx.array:
        """x [b, n, dim] (post attn_norm), absolute positions [start_pos, start_pos+n)."""
        bsz, n, _ = x.shape
        rd = self.rope_head_dim
        end_pos = start_pos + n
        _pol = _moe._ACTIVE_POLICY
        abl = _pol.ablate if (_pol is not None and _pol.ablate and n <= 16) else frozenset()   # PROFILING ONLY (RoutePolicy abl=...)
        # Query rows: exactly the n positions this forward's rows occupy.
        c_q, s_q = cos_sin_rows(self._freqvec, start_pos, end_pos)

        def _proj():
            # --- queries ---
            qr_ = self.q_norm(self.wq_a(x))
            _sp.fence(self.layer_id, "q.a", n, qr_)                 # split2 profile only: x collapse/norm already done, wq_a + q_norm
            q_ = self.wq_b(qr_).reshape(bsz, n, self.n_heads, self.head_dim)
            q_ = rope_tail(q_, rd, c_q, s_q)
            _sp.fence(self.layer_id, "q.b", n, q_)                  # wq_b + rope

            # --- window KV: rope tail, FP8 fake-quant over the whole vector ---
            kv_ = self.kv_norm(self.wkv(x))
            kv_ = rope_tail(kv_, rd, c_q, s_q)
            kv_ = fake_quant_fp8_ue8m0(kv_, 32)
            return qr_, q_, kv_

        with span("attn.proj_qkv"):
            qr, q, kv = _proj()
            if "dup_qkv" in abl:                                       # PROFILING ONLY: identical values, executed twice
                qr2, q2, kv2_ = _proj()
                qr, q, kv = qr + 0.0 * qr2, q + 0.0 * q2, kv + 0.0 * kv2_

        _sp.fence(self.layer_id, "qkv", n, qr, q, kv)

        with span("attn.kv_cache"):
            lc = cache.layers[self.layer_id]
            prev = lc.window_chrono(start_pos)                      # [b, Wp, hd]
            wp = prev.shape[1]
            kv_all = mx.concatenate([prev.astype(kv.dtype), kv], axis=1) if wp else kv
            if "dup_kvwin" in abl and wp:                           # PROFILING ONLY
                kv_all = kv_all + 0.0 * mx.concatenate([lc.window_chrono(start_pos).astype(kv.dtype), kv], axis=1)
            w_eff = min(self.window_size, wp + n)
            if n <= _POS_MEMO_ROWS:
                idxs = pos_memo(("widxb", wp, n, self.window_size, bsz), lambda: mx.broadcast_to(
                    window_idx_matrix(wp, n, self.window_size)[None], (bsz, n, w_eff)))
            else:
                idxs = mx.broadcast_to(window_idx_matrix(wp, n, self.window_size)[None],
                                       (bsz, n, w_eff))
            # The window block is idxs' leading w_eff columns; the compressed
            # top-k (when present) is concatenated after it. That is exactly the
            # column layout sparse_attn's C1 gate needs declared (DSV41_SPARSE_
            # COLSPLIT): columns [0, n_window) index concat-space rows < offset.
            n_window = int(w_eff)
            lc.write_window(start_pos, kv)
        offset = wp + n                                          # compressed entries follow

        kv2 = None                                               # second K/V source
        if self.ratio:
            src = shared.kv_src_cache                            # the source layer's LayerCache
            compress_len = end_pos // self.ratio

            latents = None
            if self.is_kv_source:
                with span("attn.compressor"):
                    latents = self.compressor(x, start_pos, lc.comp_state)
                shared.kv_src_cache = src = lc
                if latents is not None:
                    _sp.fence(self.layer_id, "comp", n, latents)

            # indexer runs on the pre-RoPE latents, before the cache write
            if self.is_index_source:
                if self.indexer.owns_k:
                    if latents is not None:
                        self.indexer.publish_keys(latents, start_pos, self._freqvec, lc)
                    shared.index_src_cache = lc   # an owner always reads its own keys
                if compress_len == 0:
                    cidx = mx.zeros((bsz, n, 0), dtype=mx.int32)
                else:
                    index_k = shared.index_src_cache.index_k[:bsz, :compress_len]
                    # Query-band split (DSV41_INDEXER_QSPLIT, default OFF):
                    # query_band returns None unless the gate is on, a TP group
                    # exists and this rank's BAND is prefill-sized, so the default
                    # call passes NO band keyword at all and stays byte-identical.
                    # The band is computed from the SAME (n, group) at every
                    # index-source layer (candidate source 20 and consumers
                    # 24/28/32/36), so the published candidate mask is produced and
                    # consumed on one band.
                    #
                    # D1 (audit p20-idxsplit-audit-report): the kwargs are passed
                    # ONLY when band is not None. An always-present ``band=None``
                    # would still bind the keyword and raise TypeError against a
                    # FIXED positional-signature monkeypatch of Indexer.__call__
                    # (bench/next18_capture.py's capture hook, installed by the
                    # supported DSV41_NEXT18_CAPTURE path) even with the flag OFF.
                    band = query_band(n, self.group)
                    _sp.CUR[0] = self.layer_id
                    with span("attn.indexer"):
                        if "indexer" in abl:
                            cidx = mx.zeros((bsz, n, self.indexer.topk), dtype=mx.int32) if hasattr(self.indexer, "topk") else mx.zeros((bsz, n, 512), dtype=mx.int32)
                        elif band is None:
                            cidx = self.indexer(x, qr, start_pos, offset,
                                                self._freqvec, index_k, shared)
                            if "dup_indexer" in abl:
                                cidx = cidx + 0 * self.indexer(x, qr, start_pos, offset, self._freqvec, index_k, shared)
                        else:
                            cidx = self.indexer(x, qr, start_pos, offset,
                                                self._freqvec, index_k, shared,
                                                band=band, group=self.group)
                shared.topk_idxs = cidx
                _sp.fence(self.layer_id, "idx", n, cidx)
            else:
                cidx = shared.topk_idxs

            if latents is not None:
                g0 = start_pos // self.ratio
                g = latents.shape[1]
                # The compressor's NON-contiguous latent positions (group j at
                # position j*ratio), computed on demand (no table row lookup).
                l_cos, l_sin = cos_sin_groups(self._freqvec, g0, g, self.ratio)
                latents = rope_tail(latents, rd, l_cos, l_sin)
                latents = fake_quant_fp4_e4m3(latents, 16)
                if _donation.ENABLED:
                    _donation.check("comp_kv.pre", lc.comp_kv, n, getattr(self, "layer_id", -1), start_pos)
                lc.comp_kv[:bsz, g0:g0 + g] = latents.astype(lc.dtype)
                if _donation.ENABLED:
                    _donation.check("comp_kv", lc.comp_kv, n, getattr(self, "layer_id", -1), start_pos)

            if compress_len:
                # Gather-direct: hand the shared comp_kv to sparse_attn as a
                # second source addressed by cidx (which the indexer emitted in
                # the concat space via `offset`) instead of materializing
                # `concat(kv_all, comp)` per layer per forward. comp row i is
                # concat position offset+i, and |kv_all| == offset (split).
                idxs = _concat_idxs(shared, idxs, cidx)
                kv2 = src.comp_kv[:bsz, :compress_len]
        sink = mx.zeros_like(self.attn_sink) if self._break_sink else self.attn_sink
        with span("attn.sdpa"):
            # C1: declare the window-block width as the column boundary ONLY when
            # the gate is on, so the default call stays byte-identical.
            extra = {"colsplit": n_window} if (_COLSPLIT or (_DECODE_COLSPLIT and n <= 16)) else {}
            if "sdpa" in abl:
                o = mx.zeros_like(q)
            else:
                o = sparse_attn(q, kv_all, sink, idxs, self.softmax_scale,
                                chunk=_PREFILL_CHUNK, kv2=kv2, split=offset, **extra)
                if "dup_sdpa" in abl:
                    o = o + 0.0 * sparse_attn(q, kv_all, sink, idxs, self.softmax_scale,
                                              chunk=_PREFILL_CHUNK, kv2=kv2, split=offset, **extra)

        _sp.fence(self.layer_id, "sdpa", n, o)

        # --- inverse rope, grouped block-diagonal output LoRA ---
        def _oproj_rows(o):                                      # rope already applied; any row chunk
            rows = o.shape[1]
            o = o.reshape(bsz, rows, self.n_groups, -1)
            if isinstance(self.wo_a, nn.Linear):
                wo_a = self.wo_a.weight.reshape(self.n_groups, self.o_lora_rank, -1)
                o = mx.einsum("bsgd,grd->bsgr", o.astype(mx.float32), wo_a.astype(mx.float32))
            else:
                o = self.wo_a(o)                                 # grouped module -> [b, s, g, r]
            _sp.fence(self.layer_id, "o.a", rows, o)             # split2 profile only: rope inverse + wo_a
            return self.wo_b(o.reshape(bsz, rows, -1).astype(x.dtype))

        def _oproj(o):
            if not self._break_rope_inverse:
                o = rope_tail(o, rd, c_q, s_q, inverse=True)
            return _oproj_rows(o)

        if self.group is not None and not abl and _ALLSUM_SPLIT > 1 and n >= _ALLSUM_SPLIT_MIN_ROWS and bsz == 1:
            with span("attn.o_proj"):
                o_r = o if self._break_rope_inverse else rope_tail(o, rd, c_q, s_q, inverse=True)
                return _rows_pipelined_allsum(o_r, _oproj_rows, self.group, _ALLSUM_SPLIT)
        with span("attn.o_proj"):
            if "oproj" in abl:
                out = mx.zeros((bsz, n, x.shape[-1]), dtype=x.dtype)
            else:
                out = _oproj(o)
                if "dup_oproj" in abl:
                    out = out + 0.0 * _oproj(o)
        if self.group is not None and "attn_allsum" not in abl:   # heads sharded: sum partials
            with span("attn.all_sum"):
                red = _coll.all_sum(out, group=self.group)
                if "dup_attn_allsum" in abl:
                    red = red + 0.0 * _coll.all_sum(out, group=self.group)
                out = red
        _sp.fence(self.layer_id, "oproj", n, out)
        return out