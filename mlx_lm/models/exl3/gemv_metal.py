# Vendored from PonyExl3 (https://github.com/beamivalice/PonyExl3; Apache-2.0,
# see LICENSE and NOTICE alongside this file).
# Local change vs upstream: absolute `ponyexl3.*` imports rewritten to relative
# imports. Numerical code is unchanged unless noted below.
# Numerical changes vs upstream (see README.md): v4 ALU optimizations (SWAR codeword
# decode, direct-read shuffle broadcast) defaulted ON.
"""Fused Metal GEMV/GEMM: on-the-fly trellis decode + dot (Phase 2b/3b)."""

from __future__ import annotations

import os
from collections.abc import Callable
from typing import Any

import numpy as np
import mlx.core as mx

from .ref.codebook import CodebookMode
from .ref.perm import tensor_core_perm, tensor_core_perm_inverse

_GEM_THREADS = 128
_fwd_perm_mx: mx.array | None = None
_inv_perm_mx: mx.array | None = None
_gem_kernels: dict[tuple[int, int, int, bool], Any] = {}


def _fwd_perm_u32() -> mx.array:
    """Row-major tile position for each kernel-order weight index."""
    global _fwd_perm_mx
    if _fwd_perm_mx is None:
        _fwd_perm_mx = mx.array(tensor_core_perm().astype(np.uint32))
    return _fwd_perm_mx


def _inv_perm_u32() -> mx.array:
    """Kernel-order weight index for each row-major tile position."""
    global _inv_perm_mx
    if _inv_perm_mx is None:
        _inv_perm_mx = mx.array(tensor_core_perm_inverse().astype(np.uint32))
    return _inv_perm_mx


def _decode_expr(cb: CodebookMode, *, cw_in: str = "cw") -> str:
    """Inline ``decode_3inst``; reads ``cw_in``, writes ``dq_val``."""
    if cb == CodebookMode.DEFAULT:
        return f"""
            uint dq_cw = {cw_in} * 89226354u + 64248484u;
            // lop3.b32 imm 0x6A == c ^ (a & b): exponent forced to 011xx, never NaN/inf
            uint dq_r = (dq_cw & 0x8FFF8FFFu) ^ 0x3B603B60u;
            // half add, matching CUDA __hadd (one rounding, fewer converts)
            half2 dq_h2 = as_type<half2>(dq_r);
            float dq_val = float(dq_h2.x + dq_h2.y);
"""
    if cb == CodebookMode.MCG:
        return f"""
            uint dq_cw = {cw_in} * 0xCBAC1FEDu;
            // lop3.b32 imm 0x6A == c ^ (a & b): exponent forced to 011xx, never NaN/inf
            uint dq_r = (dq_cw & 0x8FFF8FFFu) ^ 0x3B603B60u;
            // half add, matching CUDA __hadd (one rounding, fewer converts)
            half2 dq_h2 = as_type<half2>(dq_r);
            float dq_val = float(dq_h2.x + dq_h2.y);
"""
    return f"""
            uint dq_cw = {cw_in} * 0x83DCD12Du;
            uint dq_sum = 0x6400u;
            for (uint dq_lane = 0u; dq_lane < 4u; dq_lane++) {{
                uint ai = (dq_cw >> (8u * dq_lane)) & 0xFFu;
                dq_sum += ai;
            }}
            half dq_h = as_type<half>(ushort(dq_sum & 0xFFFFu));
            half dq_k_inv = as_type<half>(ushort(0x1EEEu));
            half dq_k_bias = as_type<half>(ushort(0xC931u));
            float dq_val = float(dq_h * dq_k_inv + dq_k_bias);
"""


# --- phase 9 spike: env-gated, bit-identical mul1 decode (EXL3_DECODE_SWAR,
# default on). The 4-iteration byte-sum loop becomes two packed half-sums;
# integer addition is associative and nothing overflows (max 0x6400 + 4*0xFF).
# Verified md5-identical to the loop form on node 1, E=384, R=1/4/6/8;
# measured R=1 1.031 -> 1.000 ms alone (see phase9 doc).
_EXL3_DECODE_SWAR = __import__("os").environ.get("EXL3_DECODE_SWAR", "1") == "1"
_decode_expr_stock = _decode_expr


def _decode_expr(cb: CodebookMode, *, cw_in: str = "cw") -> str:  # noqa: F811
    """Env-gated mul1 fast path; otherwise the stock implementation."""
    if _EXL3_DECODE_SWAR and cb == CodebookMode.MUL1:
        return f"""
            uint dq_cw = {cw_in} * 0x83DCD12Du;
            uint dq_t = (dq_cw & 0x00FF00FFu) + ((dq_cw >> 8u) & 0x00FF00FFu);
            uint dq_sum = 0x6400u + (dq_t & 0xFFFFu) + (dq_t >> 16u);
            half dq_h = as_type<half>(ushort(dq_sum & 0xFFFFu));
            half dq_k_inv = as_type<half>(ushort(0x1EEEu));
            half dq_k_bias = as_type<half>(ushort(0xC931u));
            float dq_val = float(dq_h * dq_k_inv + dq_k_bias);
"""
    return _decode_expr_stock(cb, cw_in=cw_in)


_HAD_SCALE_LIT = "0.08838834764831845f"  # 1/sqrt(128)


def _had_prologue(nb: int) -> str:
    """Cooperative in-place 128-point Hadamard over this split's x range.

    Replaces the separate prep dispatch (and its serial GPU gap): loads raw x,
    multiplies by suh and the Hadamard scale, then runs the 7-stage butterfly
    with pair ownership (thread owns (i, i|bit) — disjoint writes, one barrier
    per stage). The GPU is idle between dependent dispatches anyway, so the
    extra ALU is free.
    """
    return f"""
    threadgroup float tg_xh[{nb}];
    uint nx = (tk_end - tk_begin) * 16u;
    for (uint idx = tid; idx < nx; idx += 128u) {{
        uint gidx = tk_begin * 16u + idx;
        tg_xh[idx] = float(xh[gidx]) * float(suh[sub * in_features + gidx])
                   * {_HAD_SCALE_LIT};
    }}
    for (uint s_ = 0u; s_ < 7u; s_++) {{
        threadgroup_barrier(mem_flags::mem_threadgroup);
        uint bit = 1u << s_;
        for (uint p = tid; p < nx / 2u; p += 128u) {{
            uint blk = p >> 6u;
            uint w = p & 63u;
            uint i = blk * 128u + (((w & ~(bit - 1u)) << 1u) | (w & (bit - 1u)));
            uint jj = i + bit;
            float a = tg_xh[i];
            float b = tg_xh[jj];
            tg_xh[i] = a + b;
            tg_xh[jj] = a - b;
        }}
    }}
    threadgroup_barrier(mem_flags::mem_threadgroup);
"""


def _gemv_simd_source(k: int, cb: CodebookMode, mt: int = 1, had_nb: int = 0) -> str:
    """v12: simdgroup-cooperative GEMV (M=1), ds4/llama.cpp mat-vec pattern.

    One out-tile (16 cols) per threadgroup; NSG simdgroups stride the in-tile
    range independently — ZERO barriers in the hot loop. Within a simdgroup,
    lane ``l`` owns 1-2 trellis words and the x value for row ``l & 15``; every
    lane decodes 4 codeword pairs, fetching words and x via ``simd_shuffle``
    (register speed, no threadgroup memory). The tile perm is tile-invariant,
    so each lane's 8 weights land at fixed (row, col): 8 register accumulators
    across the whole loop, one threadgroup reduction at the very end.
    """
    packed_u32 = k * 256 // 32
    decode = _decode_expr(cb, cw_in="cw")
    # Words are read directly from device (the ds4 pattern): a tile's
    # 128-256 B is L1-hot after the first touch, and direct reads beat the
    # two-word shuffle ladder needed for k >= 5 (measured).
    _word_load = ""
    _word_get = "words[i]"
    if had_nb:
        had_prologue = _had_prologue(had_nb)
        x_load = "tg_xh[(tk - tk_begin) * 16u + (lane & 15u)]"
    else:
        had_prologue = ""
        x_load = "float(xh[sub * in_features + tk * 16u + (lane & 15u)])"
    return f"""
#define PACKED_U32 {packed_u32}
#define K_BITS {k}
#define NSG 4u
#define MT {mt}u

    uint tn = threadgroup_position_in_grid.x;
    uint tid = thread_position_in_threadgroup.x;     // 0..127
    uint lane = tid & 31u;
    uint sg = tid >> 5u;
    uint in_tiles = dims[0];
    uint out_tiles = dims[1];
    uint batch = dims[2];
    uint n_splits = dims[3];
    uint in_features = in_tiles * 16u;
    uint out_features = out_tiles * 16u;

    uint n_sub = dims[4];
    uint sub = (n_sub > 1u) ? tile_sub[tn] : 0u;
    // MoE expert indirection: tn maps into a wider source trellis
    uint src_stride = (dims[5] > 0u) ? dims[5] : out_tiles;
    uint tn_src = (dims[5] > 0u) ? tile_map[tn] : tn;

    uint split = threadgroup_position_in_grid.z;
    uint tiles_per_split = (in_tiles + n_splits - 1u) / n_splits;
    uint tk_begin = split * tiles_per_split;
    uint tk_end = min(tk_begin + tiles_per_split, in_tiles);

    // Lane handles codeword pairs t = 4*lane .. 4*lane+3 (8 consecutive
    // codewords). All funnel geometry and output positions are tile-invariant.
    uint pos_[8];
    uint row_[8];
    for (uint j = 0u; j < 4u; j++) {{
        uint t = lane * 4u + j;
        pos_[j * 2u] = perm[t * 2u];
        pos_[j * 2u + 1u] = perm[t * 2u + 1u];
        row_[j * 2u] = pos_[j * 2u] >> 4u;
        row_[j * 2u + 1u] = pos_[j * 2u + 1u] >> 4u;
    }}

    float acc[8][MT];
    for (uint j = 0u; j < 8u; j++) {{
        for (uint mm = 0u; mm < MT; mm++) {{
            acc[j][mm] = 0.0f;
        }}
    }}

#if MT == 1
    // dq4 (exl3_dq.cuh): a 4-aligned group of 4 consecutive codewords spans
    // 3K+16 bits, which for K in {{1..6, 8}} always fits ONE 64-bit window of
    // exactly two words — half the loads and merges of per-pair funnels.
    uint ig0_[2];
    uint ig1_[2];
    uint s3_[2];
    for (uint g = 0u; g < 2u; g++) {{
        uint c0 = lane * 8u + g * 4u;                 // first codeword of group
        int e_last = int(c0 + 4u) * K_BITS + 256 * K_BITS;  // end of last window
        int i_end = (e_last - 1) / 32;
        ig1_[g] = uint(i_end) % PACKED_U32;
        ig0_[g] = uint(i_end - 1) % PACKED_U32;
        s3_[g] = uint((i_end + 1) * 32 - e_last);
    }}

{had_prologue}

    for (uint tk = tk_begin + sg; tk < tk_end; tk += NSG) {{
        const device uint* words = trellis + (tk * src_stride + tn_src) * PACKED_U32;
        float x_lane = {x_load};

        for (uint g = 0u; g < 2u; g++) {{
            ulong merged = ((ulong)words[ig0_[g]] << 32) | (ulong)words[ig1_[g]];
            uint s = s3_[g];
            // codewords c0..c0+3, newest (c0+3) at shift s
            uint cw3 = uint(merged >> s) & 0xFFFFu;
            uint cw2 = uint(merged >> (s + K_BITS)) & 0xFFFFu;
            uint cw1 = uint(merged >> (s + 2u * K_BITS)) & 0xFFFFu;
            uint cw0 = uint(merged >> (s + 3u * K_BITS)) & 0xFFFFu;
            uint jw = g * 4u;   // first of this group's 4 weight slots
            {{
                uint cw = cw0;
{decode}
                acc[jw][0] = fma(simd_shuffle(x_lane, ushort(row_[jw])), dq_val, acc[jw][0]);
            }}
            {{
                uint cw = cw1;
{decode}
                acc[jw + 1u][0] = fma(simd_shuffle(x_lane, ushort(row_[jw + 1u])), dq_val, acc[jw + 1u][0]);
            }}
            {{
                uint cw = cw2;
{decode}
                acc[jw + 2u][0] = fma(simd_shuffle(x_lane, ushort(row_[jw + 2u])), dq_val, acc[jw + 2u][0]);
            }}
            {{
                uint cw = cw3;
{decode}
                acc[jw + 3u][0] = fma(simd_shuffle(x_lane, ushort(row_[jw + 3u])), dq_val, acc[jw + 3u][0]);
            }}
        }}
    }}
#else
    // MT > 1 (small-batch verify): x staged in ping-pong threadgroup buffers
    // (one barrier per TBX tiles), TRANSPOSED so a lane reads its row's MT
    // values as float4 vectors; accumulation is vector fma — the per-row cost
    // collapses to ~1 op per 4 rows and decode dominates again. Words are
    // read directly from device (L1-hot), exactly like the MT == 1 path.
    #define TBX 4u
    #define MT4 (MT / 4u)
    threadgroup float tg_x[2][TBX][16u * MT];
    float4 acc4[8][MT4];
    for (uint j = 0u; j < 8u; j++) {{
        for (uint q = 0u; q < MT4; q++) {{
            acc4[j][q] = float4(0.0f);
        }}
    }}
    for (uint tk0 = tk_begin; tk0 < tk_end; tk0 += TBX) {{
        uint buf = (tk0 / TBX) & 1u;
        for (uint idx = tid; idx < TBX * MT * 16u; idx += 128u) {{
            uint t = idx / (MT * 16u);
            uint rem = idx % (MT * 16u);
            uint ri = rem / MT;
            uint mm = rem % MT;
            float v = 0.0f;
            if (tk0 + t < tk_end && mm < batch) {{
                v = float(xh[(mm * n_sub + sub) * in_features + (tk0 + t) * 16u + ri]);
            }}
            tg_x[buf][t][ri * MT + mm] = v;
        }}
        threadgroup_barrier(mem_flags::mem_threadgroup);

        for (uint t = sg; t < TBX && tk0 + t < tk_end; t += NSG) {{
            uint tk = tk0 + t;
            const device uint* words = trellis + (tk * src_stride + tn_src) * PACKED_U32;
            for (uint j = 0u; j < 4u; j++) {{
                ulong merged = ((ulong)words[i0_[j]] << 32) | (ulong)words[i1_[j]];
                uint w1 = uint(merged >> s1_[j]);
                uint w0 = (w1 >> K_BITS) & 0xFFFFu;
                w1 &= 0xFFFFu;
                {{
                    uint cw = w0;
{decode}
                    threadgroup const float4* xv = (threadgroup const float4*)
                        &tg_x[buf][t][row_[j * 2u] * MT];
                    for (uint q = 0u; q < MT4; q++) {{
                        acc4[j * 2u][q] = fma(xv[q], float4(dq_val), acc4[j * 2u][q]);
                    }}
                }}
                {{
                    uint cw = w1;
{decode}
                    threadgroup const float4* xv = (threadgroup const float4*)
                        &tg_x[buf][t][row_[j * 2u + 1u] * MT];
                    for (uint q = 0u; q < MT4; q++) {{
                        acc4[j * 2u + 1u][q] = fma(xv[q], float4(dq_val), acc4[j * 2u + 1u][q]);
                    }}
                }}
            }}
        }}
    }}
    for (uint j = 0u; j < 8u; j++) {{
        for (uint mm = 0u; mm < MT; mm++) {{
            acc[j][mm] = acc4[j][mm >> 2u][mm & 3u];
        }}
    }}
#endif

    // Cross-simdgroup reduction: each position is owned by exactly one lane
    // within a simdgroup, so per-sg writes are conflict-free.
    threadgroup float tg_w[NSG][256];
    for (uint mm = 0u; mm < MT; mm++) {{
        if (mm > 0u) {{
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }}
        for (uint j = 0u; j < 8u; j++) {{
            tg_w[sg][pos_[j]] = acc[j][mm];
        }}
        threadgroup_barrier(mem_flags::mem_threadgroup);

        if (tid < 16u && mm < batch) {{
            float s = 0.0f;
            for (uint r = 0u; r < 16u; r++) {{
                uint p = r * 16u + tid;
                for (uint g = 0u; g < NSG; g++) {{
                    s += tg_w[g][p];
                }}
            }}
            out[(mm * n_splits + split) * out_features + tn * 16u + tid] = s;
        }}
    }}
"""


def _gemv_post_source(k: int, cb: CodebookMode) -> str:
    """v18: M=1 GEMV with the post-Hadamard + ``svh`` fused as an epilogue.

    One threadgroup owns a 128-col output block (8 sequential out-tiles, same
    v12 inner loop each). The block's col sums collect in 512 B of threadgroup
    memory, get the 7-stage butterfly + ``svh`` at the end, and the finish
    dispatch (and its serial GPU gap) disappears. Col sums are cast through
    fp16 before the butterfly to match the unfused pipeline's cast order.
    With split-K the epilogue runs per split — the Hadamard is linear, so
    summing transformed partials on the host is exact.
    """
    packed_u32 = k * 256 // 32
    decode = _decode_expr(cb, cw_in="cw")
    return f"""
#define PACKED_U32 {packed_u32}
#define K_BITS {k}
#define NSG 4u

    uint blk = threadgroup_position_in_grid.x;      // 128-col output block
    uint tn0 = blk * 8u;
    uint tid = thread_position_in_threadgroup.x;
    uint lane = tid & 31u;
    uint sg = tid >> 5u;
    uint in_tiles = dims[0];
    uint out_tiles = dims[1];
    uint n_splits = dims[3];
    uint n_sub = dims[4];
    uint in_features = in_tiles * 16u;
    uint out_features = out_tiles * 16u;
    uint sub = (n_sub > 1u) ? tile_sub[tn0] : 0u;

    uint split = threadgroup_position_in_grid.z;
    uint tiles_per_split = (in_tiles + n_splits - 1u) / n_splits;
    uint tk_begin = split * tiles_per_split;
    uint tk_end = min(tk_begin + tiles_per_split, in_tiles);

    uint pos_[8];
    uint row_[8];
    for (uint j = 0u; j < 4u; j++) {{
        uint t = lane * 4u + j;
        pos_[j * 2u] = perm[t * 2u];
        pos_[j * 2u + 1u] = perm[t * 2u + 1u];
        row_[j * 2u] = pos_[j * 2u] >> 4u;
        row_[j * 2u + 1u] = pos_[j * 2u + 1u] >> 4u;
    }}
    uint ig0_[2];
    uint ig1_[2];
    uint s3_[2];
    for (uint g = 0u; g < 2u; g++) {{
        uint c0 = lane * 8u + g * 4u;
        int e_last = int(c0 + 4u) * K_BITS + 256 * K_BITS;
        int i_end = (e_last - 1) / 32;
        ig1_[g] = uint(i_end) % PACKED_U32;
        ig0_[g] = uint(i_end - 1) % PACKED_U32;
        s3_[g] = uint((i_end + 1) * 32 - e_last);
    }}

    threadgroup float tg_w[NSG][256];
    threadgroup float tg_y[128];

    for (uint ot = 0u; ot < 8u; ot++) {{
        uint tn = tn0 + ot;
        float acc[8] = {{0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f}};
        for (uint tk = tk_begin + sg; tk < tk_end; tk += NSG) {{
            const device uint* words = trellis + (tk * out_tiles + tn) * PACKED_U32;
            float x_lane = float(xh[sub * in_features + tk * 16u + (lane & 15u)]);
            for (uint g = 0u; g < 2u; g++) {{
                ulong merged = ((ulong)words[ig0_[g]] << 32) | (ulong)words[ig1_[g]];
                uint s = s3_[g];
                uint cw3 = uint(merged >> s) & 0xFFFFu;
                uint cw2 = uint(merged >> (s + K_BITS)) & 0xFFFFu;
                uint cw1 = uint(merged >> (s + 2u * K_BITS)) & 0xFFFFu;
                uint cw0 = uint(merged >> (s + 3u * K_BITS)) & 0xFFFFu;
                uint jw = g * 4u;
                {{
                    uint cw = cw0;
{decode}
                    acc[jw] = fma(simd_shuffle(x_lane, ushort(row_[jw])), dq_val, acc[jw]);
                }}
                {{
                    uint cw = cw1;
{decode}
                    acc[jw + 1u] = fma(simd_shuffle(x_lane, ushort(row_[jw + 1u])), dq_val, acc[jw + 1u]);
                }}
                {{
                    uint cw = cw2;
{decode}
                    acc[jw + 2u] = fma(simd_shuffle(x_lane, ushort(row_[jw + 2u])), dq_val, acc[jw + 2u]);
                }}
                {{
                    uint cw = cw3;
{decode}
                    acc[jw + 3u] = fma(simd_shuffle(x_lane, ushort(row_[jw + 3u])), dq_val, acc[jw + 3u]);
                }}
            }}
        }}
        threadgroup_barrier(mem_flags::mem_threadgroup);
        for (uint j = 0u; j < 8u; j++) {{
            tg_w[sg][pos_[j]] = acc[j];
        }}
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (tid < 16u) {{
            float s = 0.0f;
            for (uint r = 0u; r < 16u; r++) {{
                uint p = r * 16u + tid;
                for (uint g = 0u; g < NSG; g++) {{
                    s += tg_w[g][p];
                }}
            }}
            tg_y[ot * 16u + tid] = float(half(s));  // fp16 cast before post-had
        }}
    }}

    // 128-point butterfly + svh epilogue (replaces the finish dispatch)
    for (uint st = 0u; st < 7u; st++) {{
        threadgroup_barrier(mem_flags::mem_threadgroup);
        uint bit = 1u << st;
        if (tid < 64u) {{
            uint i = ((tid & ~(bit - 1u)) << 1u) | (tid & (bit - 1u));
            uint jj = i + bit;
            float a = tg_y[i];
            float b = tg_y[jj];
            tg_y[i] = a + b;
            tg_y[jj] = a - b;
        }}
    }}
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tid < 128u) {{
        uint col = blk * 128u + tid;
        out[split * out_features + col] =
            tg_y[tid] * {_HAD_SCALE_LIT} * float(svh[col]);
    }}
"""


def _gemm_simd_source(k: int, cb: CodebookMode, mt: int) -> str:
    """Small-batch (2..8 rows) trellis GEMM, v16 register-budget layout.

    Like the M=1 simd kernel but each lane owns only TWO codeword pairs (4
    weights) so the per-row float4 accumulators fit the register file: two
    simdgroups cover one tile (half = sg & 1), the other two stride the next
    tile. x is staged transposed in ping-pong threadgroup buffers so a lane
    reads its row's MT values as float4 vectors (decode stays the dominant
    cost, not the per-row fma).
    """
    assert mt % 2 == 0
    packed_u32 = k * 256 // 32
    decode = _decode_expr(cb, cw_in="cw")
    vec = 4 if mt % 4 == 0 else 2
    # Deeper serial barrier blocks amortize the staging loop (swept, Phase 24:
    # mt=4: 338->359 Gw/s @ TBX=16; mt=8: 189->201 @ TBX=8; bit-exact — the
    # per-lane fma order is TBX-invariant). mt=2 unswept, keeps 4.
    tbx = {2: 4, 4: 16, 8: 8}.get(mt, 4)
    # A lane's two pairs are codewords 4*lane..4*lane+3 within its half —
    # 4-aligned, so the dq4 merged window (one 64-bit load pair per 4
    # codewords) applies for K in {1..6, 8}; k=7 keeps per-pair funnels
    # (3K+16 can straddle 3 words). Bit-exact: same cw bits, same fma order
    # (verified in tools/gemm_mt_bench.py; ~+2-3% in-stream).
    if k != 7:
        funnel_setup = """
    uint c0_ = half_ * 128u + lane * 4u;
    int e_last_ = int(c0_ + 4u) * K_BITS + 256 * K_BITS;
    int i_end_ = (e_last_ - 1) / 32;
    uint ig1_ = uint(i_end_) % PACKED_U32;
    uint ig0_ = uint(i_end_ - 1) % PACKED_U32;
    uint s3_ = uint((i_end_ + 1) * 32 - e_last_);
"""
        extract = """
                ulong merged = ((ulong)words[ig0_] << 32) | (ulong)words[ig1_];
                uint cws[4];
                cws[3] = uint(merged >> s3_) & 0xFFFFu;
                cws[2] = uint(merged >> (s3_ + K_BITS)) & 0xFFFFu;
                cws[1] = uint(merged >> (s3_ + 2u * K_BITS)) & 0xFFFFu;
                cws[0] = uint(merged >> (s3_ + 3u * K_BITS)) & 0xFFFFu;
"""
    else:
        funnel_setup = """
    uint i0_[2];
    uint i1_[2];
    uint s1_[2];
    for (uint j = 0u; j < 2u; j++) {
        uint t = half_ * 64u + lane * 2u + j;
        int b0 = int(t) * 2 * K_BITS + K_BITS - 16 + 256 * K_BITS;
        int b2 = b0 + K_BITS + 16;
        i0_[j] = uint(b0 / 32) % PACKED_U32;
        i1_[j] = uint((b2 - 1) / 32) % PACKED_U32;
        s1_[j] = uint(((b2 - 1) / 32 + 1) * 32 - b2);
    }
"""
        extract = """
                uint cws[4];
                for (uint jj = 0u; jj < 2u; jj++) {
                    ulong merged = ((ulong)words[i0_[jj]] << 32) | (ulong)words[i1_[jj]];
                    uint w1 = uint(merged >> s1_[jj]);
                    cws[jj * 2u] = (w1 >> K_BITS) & 0xFFFFu;
                    cws[jj * 2u + 1u] = w1 & 0xFFFFu;
                }
"""
    slot_body = "".join(
        f"""
            {{
                uint cw = cws[{i}];
{decode}
                threadgroup const float4_t* xv = (threadgroup const float4_t*)
                    &tg_x[buf][t][row_[{i}] * MT];
                for (uint q = 0u; q < MT4; q++) {{
                    acc4[{i}][q] = fma(xv[q], float4_t(dq_val), acc4[{i}][q]);
                }}
            }}
"""
        for i in range(4)
    )
    return f"""
#define PACKED_U32 {packed_u32}
#define K_BITS {k}
#define MT {mt}u
#define VEC {vec}u
#define MT4 ({mt // vec}u)
#define float4_t {'float4' if vec == 4 else 'float2'}
#define TBX {tbx}u

    uint tn = threadgroup_position_in_grid.x;
    uint tid = thread_position_in_threadgroup.x;     // 0..127 (4 simdgroups)
    uint lane = tid & 31u;
    uint sg = tid >> 5u;
    uint sgp = sg >> 1u;     // tile-stride group (0..1)
    uint half_ = sg & 1u;    // which 64 codewords of the tile
    uint in_tiles = dims[0];
    uint out_tiles = dims[1];
    uint batch = dims[2];
    uint n_splits = dims[3];
    uint n_sub = dims[4];
    uint in_features = in_tiles * 16u;
    uint out_features = out_tiles * 16u;
    uint sub = (n_sub > 1u) ? tile_sub[tn] : 0u;

    uint split = threadgroup_position_in_grid.z;
    uint tiles_per_split = (in_tiles + n_splits - 1u) / n_splits;
    uint tk_begin = split * tiles_per_split;
    uint tk_end = min(tk_begin + tiles_per_split, in_tiles);

    // Lane owns codeword pairs t = half*64 + lane*2 + {{0,1}} (4 weights).
    uint pos_[4];
    uint row_[4];
    for (uint j = 0u; j < 2u; j++) {{
        uint t = half_ * 64u + lane * 2u + j;
        pos_[j * 2u] = perm[t * 2u];
        pos_[j * 2u + 1u] = perm[t * 2u + 1u];
        row_[j * 2u] = pos_[j * 2u] >> 4u;
        row_[j * 2u + 1u] = pos_[j * 2u + 1u] >> 4u;
    }}
{funnel_setup}

    threadgroup float tg_x[2][TBX][16u * MT];
    float4_t acc4[4][MT4];
    for (uint j = 0u; j < 4u; j++) {{
        for (uint q = 0u; q < MT4; q++) {{
            acc4[j][q] = float4_t(0.0f);
        }}
    }}

    for (uint tk0 = tk_begin; tk0 < tk_end; tk0 += TBX) {{
        uint buf = (tk0 / TBX) & 1u;
        for (uint idx = tid; idx < TBX * MT * 16u; idx += 128u) {{
            uint t = idx / (MT * 16u);
            uint rem = idx % (MT * 16u);
            uint ri = rem / MT;
            uint mm = rem % MT;
            float v = 0.0f;
            if (tk0 + t < tk_end && mm < batch) {{
                v = float(xh[(mm * n_sub + sub) * in_features + (tk0 + t) * 16u + ri]);
            }}
            tg_x[buf][t][ri * MT + mm] = v;
        }}
        threadgroup_barrier(mem_flags::mem_threadgroup);

        for (uint t = sgp; t < TBX && tk0 + t < tk_end; t += 2u) {{
            const device uint* words = trellis + ((tk0 + t) * out_tiles + tn) * PACKED_U32;
{extract}
{slot_body}
        }}
    }}

    // Reduction: the two halves of an sgp cover disjoint positions; sum the
    // two sgp tile-stride groups, then fold rows per column, one row at a time.
    threadgroup float tg_w[2][256];
    for (uint mm = 0u; mm < MT; mm++) {{
        threadgroup_barrier(mem_flags::mem_threadgroup);
        for (uint j = 0u; j < 4u; j++) {{
            tg_w[sgp][pos_[j]] = acc4[j][mm / VEC][mm % VEC];
        }}
        threadgroup_barrier(mem_flags::mem_threadgroup);

        if (tid < 16u && mm < batch) {{
            float s = 0.0f;
            for (uint r = 0u; r < 16u; r++) {{
                uint p = r * 16u + tid;
                s += tg_w[0][p] + tg_w[1][p];
            }}
            out[(mm * n_splits + split) * out_features + tn * 16u + tid] = s;
        }}
    }}
"""


def _decode_full_source(k: int, cb: CodebookMode) -> str:
    """v13: decode a whole trellis to fp16 ``W (in, out)`` in ONE dispatch.

    Built for the prefill path: decode once per chunk, then run the GEMM on
    MLX's native matmul (tensor units). No barriers, no threadgroup memory —
    each lane owns 4 codeword pairs per tile and streams TBD tiles.
    """
    packed_u32 = k * 256 // 32
    decode = _decode_expr(cb, cw_in="cw")
    return f"""
#define PACKED_U32 {packed_u32}
#define K_BITS {k}
// Deep serial tile loop: the per-threadgroup setup (perm reads + funnel
// geometry) amortizes over many tiles (swept 1..160 -> 64 optimal on M5 Max).
#define TBD 64u

    uint tn_local = threadgroup_position_in_grid.x;
    uint tid = thread_position_in_threadgroup.x;     // 0..127
    uint in_tiles = dims[0];
    uint out_tiles = dims[1];     // stride of the source trellis
    uint tn = dims[2] + tn_local; // out-tile in the source trellis
    uint tn_count = dims[3];
    uint tpe = dims[4];           // >0: expert-grouped (E, in, out_e) layout
    uint out_features = tn_count * 16u;  // width of the DECODED slab
    uint tk0 = threadgroup_position_in_grid.y * TBD;

    // Thread owns ADJACENT row-major positions (2*tid, 2*tid+1): same row,
    // consecutive cols -> one coalesced half2 store. Funnel geometry of each
    // position's kernel-order codeword is tile-invariant.
    uint row = (tid * 2u) >> 4u;
    uint i0_[2];
    uint i1_[2];
    uint sh_[2];
    for (uint j = 0u; j < 2u; j++) {{
        uint src = inv_perm[tid * 2u + j];   // kernel-order weight index
        uint t = src >> 1u;                  // codeword pair
        int b0 = int(t) * 2 * K_BITS + K_BITS - 16 + 256 * K_BITS;
        int b2 = b0 + K_BITS + 16;
        i0_[j] = uint(b0 / 32) % PACKED_U32;
        i1_[j] = uint((b2 - 1) / 32) % PACKED_U32;
        // shift for w1 (odd index); even index needs K_BITS more
        sh_[j] = uint(((b2 - 1) / 32 + 1) * 32 - b2) + ((src & 1u) ? 0u : K_BITS);
    }}

    for (uint t = 0u; t < TBD; t++) {{
        uint tk = tk0 + t;
        if (tk >= in_tiles) {{
            break;
        }}
        const device uint* words = trellis + (tk * out_tiles + tn) * PACKED_U32;
        half2 val;
        for (uint j = 0u; j < 2u; j++) {{
            ulong merged = ((ulong)words[i0_[j]] << 32) | (ulong)words[i1_[j]];
            uint cw = uint(merged >> sh_[j]) & 0xFFFFu;
{decode}
            val[j] = half(dq_val);
        }}
        ulong base2;
        if (tpe > 0u) {{
            // expert-grouped (E, in, out_e): contiguous gather_mm rhs
            uint e = tn_local / tpe;
            uint tl = tn_local - e * tpe;
            base2 = (((ulong)e * (in_tiles * 16u) + tk * 16u + row) * (tpe * 16u)
                     + tl * 16u + ((tid * 2u) & 15u)) >> 1u;
        }} else {{
            base2 = ((ulong)(tk * 16u + row) * out_features + tn_local * 16u + ((tid * 2u) & 15u)) >> 1u;
        }}
        ((device half2*) wout)[base2] = val;
    }}
"""


_decode_full_kernels: dict[tuple[int, int], Callable[..., Any]] = {}


def _decode_full_kernel(k: int, cb: CodebookMode) -> Callable[..., Any]:
    key = (k, int(cb))
    if key not in _decode_full_kernels:
        _decode_full_kernels[key] = mx.fast.metal_kernel(
            name=f"exl3_decode_full_k{k}_cb{int(cb)}_v13",
            input_names=["trellis", "inv_perm", "dims"],
            output_names=["wout"],
            source=_decode_full_source(k, cb),
        )
    return _decode_full_kernels[key]


def decode_full_mlx(
    trellis_u16: mx.array,
    k: int,
    cb: CodebookMode | int,
    *,
    tn_offset: int = 0,
    tn_count: int | None = None,
) -> mx.array:
    """Decode the packed trellis (or an out-tile range) to fp16 ``W`` in one
    dispatch. ``tn_offset/tn_count`` select out-tile columns — used by fused
    groups to decode one member from the concatenated trellis contiguously."""
    cb = CodebookMode(cb)
    in_tiles, out_tiles, _ = trellis_u16.shape
    if tn_count is None:
        tn_count = out_tiles - tn_offset
    trellis_u32 = trellis_u16.reshape(-1).view(mx.uint32)
    dims = mx.array([in_tiles, out_tiles, tn_offset, tn_count, 0], dtype=mx.uint32)
    kernel = _decode_full_kernel(k, cb)
    out = kernel(
        inputs=[trellis_u32, _inv_perm_u32(), dims],
        template=[("T", mx.float16)],
        grid=(tn_count * _GEM_THREADS, (in_tiles + 63) // 64, 1),
        threadgroup=(_GEM_THREADS, 1, 1),
        output_shapes=[(in_tiles * 16 * tn_count * 16,)],
        output_dtypes=[mx.float16],
    )[0]
    return out.reshape(in_tiles * 16, tn_count * 16)


def decode_full_eg_mlx(
    trellis_u16: mx.array,
    k: int,
    cb: CodebookMode | int,
    *,
    tiles_per_e: int,
) -> mx.array:
    """Decode a stacked-expert trellis to CONTIGUOUS ``(E, in, out_e)`` fp16 —
    the exact gather_mm rhs layout (the swapaxes view off decode_full_t costs
    ~13% in the GEMM; this kernel writes expert-grouped directly)."""
    cb = CodebookMode(cb)
    in_tiles, out_tiles, _ = trellis_u16.shape
    if out_tiles % tiles_per_e != 0:
        raise ValueError("out_tiles not divisible by tiles_per_e")
    groups = out_tiles // tiles_per_e
    trellis_u32 = trellis_u16.reshape(-1).view(mx.uint32)
    dims = mx.array(
        [in_tiles, out_tiles, 0, out_tiles, tiles_per_e], dtype=mx.uint32
    )
    kernel = _decode_full_kernel(k, cb)
    out = kernel(
        inputs=[trellis_u32, _inv_perm_u32(), dims],
        template=[("T", mx.float16)],
        grid=(out_tiles * _GEM_THREADS, (in_tiles + 63) // 64, 1),
        threadgroup=(_GEM_THREADS, 1, 1),
        output_shapes=[(groups * in_tiles * 16 * tiles_per_e * 16,)],
        output_dtypes=[mx.float16],
    )[0]
    return out.reshape(groups, in_tiles * 16, tiles_per_e * 16)


def _decode_full_t_source(k: int, cb: CodebookMode) -> str:
    """v13t: decode a trellis out-tile range DIRECTLY to fp16 ``W^T`` laid out
    ``(out, in)`` — the gather_mm rhs layout — killing the per-chunk
    transpose+contiguous copies of the MoE prefill. Threads own two
    ADJACENT-ROW positions of one column (coalesced half2 along in)."""
    packed_u32 = k * 256 // 32
    decode = _decode_expr(cb, cw_in="cw")
    return f"""
#define PACKED_U32 {packed_u32}
#define K_BITS {k}
#define TBD 64u

    uint tn_local = threadgroup_position_in_grid.x;
    uint tid = thread_position_in_threadgroup.x;
    uint in_tiles = dims[0];
    uint out_tiles = dims[1];
    uint tn = dims[2] + tn_local;
    uint in_features = in_tiles * 16u;
    uint tk0 = threadgroup_position_in_grid.y * TBD;

    uint col = tid >> 3u;
    uint rp = tid & 7u;
    uint i0_[2];
    uint i1_[2];
    uint sh_[2];
    for (uint j = 0u; j < 2u; j++) {{
        uint src = inv_perm[(2u * rp + j) * 16u + col];
        uint t = src >> 1u;
        int b0 = int(t) * 2 * K_BITS + K_BITS - 16 + 256 * K_BITS;
        int b2 = b0 + K_BITS + 16;
        i0_[j] = uint(b0 / 32) % PACKED_U32;
        i1_[j] = uint((b2 - 1) / 32) % PACKED_U32;
        sh_[j] = uint(((b2 - 1) / 32 + 1) * 32 - b2) + ((src & 1u) ? 0u : K_BITS);
    }}

    for (uint t = 0u; t < TBD; t++) {{
        uint tk = tk0 + t;
        if (tk >= in_tiles) {{
            break;
        }}
        const device uint* words = trellis + (tk * out_tiles + tn) * PACKED_U32;
        half2 val;
        for (uint j = 0u; j < 2u; j++) {{
            ulong merged = ((ulong)words[i0_[j]] << 32) | (ulong)words[i1_[j]];
            uint cw = uint(merged >> sh_[j]) & 0xFFFFu;
{decode}
            val[j] = half(dq_val);
        }}
        ulong base2 = ((ulong)(tn_local * 16u + col) * in_features
                       + tk * 16u + 2u * rp) >> 1u;
        ((device half2*) wout)[base2] = val;
    }}
"""


_decode_full_t_kernels: dict[tuple[int, int], Any] = {}


def decode_full_t_mlx(
    trellis_u16: mx.array,
    k: int,
    cb: CodebookMode | int,
    *,
    tn_offset: int = 0,
    tn_count: int | None = None,
) -> mx.array:
    """Decode an out-tile range to fp16 ``(out, in)`` (gather_mm layout)."""
    cb = CodebookMode(cb)
    in_tiles, out_tiles, _ = trellis_u16.shape
    if tn_count is None:
        tn_count = out_tiles - tn_offset
    key = (k, int(cb))
    kernel = _decode_full_t_kernels.get(key)
    if kernel is None:
        kernel = _decode_full_t_kernels[key] = mx.fast.metal_kernel(
            name=f"exl3_decode_full_t_k{k}_cb{int(cb)}_v13t",
            input_names=["trellis", "inv_perm", "dims"],
            output_names=["wout"],
            source=_decode_full_t_source(k, cb),
        )
    dims = mx.array([in_tiles, out_tiles, tn_offset, 0, 0], dtype=mx.uint32)
    out = kernel(
        inputs=[trellis_u16.reshape(-1).view(mx.uint32), _inv_perm_u32(), dims],
        template=[("T", mx.float16)],
        grid=(tn_count * _GEM_THREADS, (in_tiles + 63) // 64, 1),
        threadgroup=(_GEM_THREADS, 1, 1),
        output_shapes=[(tn_count * 16 * in_tiles * 16,)],
        output_dtypes=[mx.float16],
    )[0]
    return out.reshape(tn_count * 16, in_tiles * 16)


def _gem_source(k: int, cb: CodebookMode, mt: int, use_lut: bool) -> str:
    packed_u32 = k * 256 // 32
    if use_lut:
        # decode_3inst is a pure function of the 16-bit codeword; the 128 KB
        # fp16 table (built by the same Metal decode kernel — bit-identical)
        # stays hot in L2 and replaces ~8 ALU ops per weight with one load.
        decode_pair = """
            float dq0 = float(lut[w0]);
            float dq1 = float(lut[w1]);
"""
    else:
        decode = _decode_expr(cb, cw_in="cw")
        decode_pair = f"""
            float dq0;
            float dq1;
            {{
                uint cw = w0;
{decode}
                dq0 = dq_val;
            }}
            {{
                uint cw = w1;
{decode}
                dq1 = dq_val;
            }}
"""
    return f"""
#define PACKED_U32 {packed_u32}
#define K_BITS {k}
#define MT {mt}u

    // v10: cooperative tile decode, register accumulation, M-tiling, fused
    // sub-layers. Each threadgroup owns one out-tile (16 cols) and MT batch
    // rows. Every thread decodes one codeword PAIR per in-tile (one funnel
    // shift for 2 weights, CUDA dq2 pattern) in kernel order; the tile perm is
    // tile-invariant so a thread's weights always land at fixed (row, col) —
    // multiply by x[row] per batch row and accumulate in registers. Trellis
    // bytes are read once per MT rows. ``tile_sub`` selects which stacked xh
    // an out-tile belongs to (several same-K linears concatenated at load).
    uint tn = threadgroup_position_in_grid.x;
    uint tid = thread_position_in_threadgroup.x;
    uint in_tiles = dims[0];
    uint out_tiles = dims[1];
    uint batch = dims[2];
    uint n_splits = dims[3];
    uint n_sub = dims[4];
    uint in_features = in_tiles * 16u;
    uint out_features = out_tiles * 16u;
    uint m0 = threadgroup_position_in_grid.y * MT;
    uint sub = (n_sub > 1u) ? tile_sub[tn] : 0u;

    // Tall layers (in_tiles >> out_tiles) underfill the GPU with one
    // threadgroup per out-tile; split the in-tile range across grid.z and
    // reduce the (n_splits, out) partials on the host graph.
    uint split = threadgroup_position_in_grid.z;
    uint tiles_per_split = (in_tiles + n_splits - 1u) / n_splits;
    uint tk_begin = split * tiles_per_split;
    uint tk_end = min(tk_begin + tiles_per_split, in_tiles);

    // TB in-tiles per barrier iteration: TB independent loads + decode chains
    // per thread keep ~TB x more bytes in flight and amortize the barrier.
    #define TB 4u
    threadgroup uint tg_words[2][TB][PACKED_U32];
    threadgroup float tg_x[2][TB][MT * 16u];
    threadgroup float tg_w[256];

    uint pos0 = perm[tid * 2u];
    uint pos1 = perm[tid * 2u + 1u];
    uint row0 = pos0 >> 4u;
    uint row1 = pos1 >> 4u;

    // Funnel geometry for this thread's codeword pair is loop-invariant.
    int b0 = int(tid) * 2 * K_BITS + K_BITS - 16 + 256 * K_BITS;
    int b2 = b0 + K_BITS + 16;
    uint i0 = uint(b0 / 32) % PACKED_U32;
    uint i1 = uint((b2 - 1) / 32) % PACKED_U32;
    uint s1 = uint(((b2 - 1) / 32 + 1) * 32 - b2);

    float acc0[MT];
    float acc1[MT];
    for (uint mm = 0u; mm < MT; mm++) {{
        acc0[mm] = 0.0f;
        acc1[mm] = 0.0f;
    }}

    for (uint tk = tk_begin; tk < tk_end; tk += TB) {{
        uint buf = (tk / TB) & 1u;
        if (tid < PACKED_U32) {{
            for (uint t = 0u; t < TB; t++) {{
                if (tk + t < tk_end) {{
                    tg_words[buf][t][tid] =
                        trellis[((tk + t) * out_tiles + tn) * PACKED_U32 + tid];
                }}
            }}
        }}
        // xh is logically (batch, n_sub, in_features); stage MT rows x TB tiles.
        for (uint idx = tid; idx < TB * MT * 16u; idx += 128u) {{
            uint t = idx / (MT * 16u);
            uint rem = idx % (MT * 16u);
            uint mm = rem >> 4u;
            uint ri = rem & 15u;
            float v = 0.0f;
            if (tk + t < tk_end && m0 + mm < batch) {{
                v = float(xh[((m0 + mm) * n_sub + sub) * in_features + (tk + t) * 16u + ri]);
            }}
            tg_x[buf][t][mm * 16u + ri] = v;
        }}
        threadgroup_barrier(mem_flags::mem_threadgroup);

        for (uint t = 0u; t < TB; t++) {{
            if (tk + t >= tk_end) {{
                break;
            }}
            ulong merged = ((ulong)tg_words[buf][t][i0] << 32) | (ulong)tg_words[buf][t][i1];
            uint w1 = uint(merged >> s1);
            uint w0 = (w1 >> K_BITS) & 0xFFFFu;
            w1 &= 0xFFFFu;
            // Full 16-bit sliding-window codewords (exl3_dq.cuh), not the low K bits.
{decode_pair}
            for (uint mm = 0u; mm < MT; mm++) {{
                acc0[mm] = fma(tg_x[buf][t][mm * 16u + row0], dq0, acc0[mm]);
                acc1[mm] = fma(tg_x[buf][t][mm * 16u + row1], dq1, acc1[mm]);
            }}
        }}
    }}

    // End reduction, one batch row at a time: park the per-position partial
    // dots, then 16 threads fold their column.
    for (uint mm = 0u; mm < MT; mm++) {{
        threadgroup_barrier(mem_flags::mem_threadgroup);
        tg_w[pos0] = acc0[mm];
        tg_w[pos1] = acc1[mm];
        threadgroup_barrier(mem_flags::mem_threadgroup);

        if (tid < 16u && m0 + mm < batch) {{
            float s = 0.0f;
            for (uint r = 0u; r < 16u; r++) {{
                s += tg_w[r * 16u + tid];
            }}
            out[((m0 + mm) * n_splits + split) * out_features + tn * 16u + tid] = s;
        }}
    }}
"""


_M_TILE = 8
# Computed 3INST decode beats the 128 KB LUT end-to-end on M5 Max (random
# gathers are latency-bound: 27B 13.9 vs 11.7 tok/s). EXL3_GEMV_LUT=1 opts in.
_USE_LUT = os.environ.get("EXL3_GEMV_LUT", "0") == "1"
# simdgroup-cooperative GEMV (v12, ds4 pattern) for M=1; EXL3_GEMV_SIMD=0
# falls back to the staged v10 kernel.
_USE_SIMD_GEMV = os.environ.get("EXL3_GEMV_SIMD", "1") != "0"
_gemv_simd_kernels: dict[tuple[int, int, int, int], Any] = {}


def _gemv_simd_kernel(k: int, cb: CodebookMode, mt: int = 1, had_nb: int = 0) -> Any:
    key = (k, int(cb), mt, had_nb)
    if key not in _gemv_simd_kernels:
        if mt == 1:
            src = _gemv_simd_source(k, cb, 1, had_nb)
        else:
            src = _gemm_simd_source(k, cb, mt)
        names = (
            ["xh", "suh", "trellis", "perm", "tile_sub", "tile_map", "dims"]
            if had_nb
            else ["xh", "trellis", "perm", "tile_sub", "tile_map", "dims"]
        )
        _gemv_simd_kernels[key] = mx.fast.metal_kernel(
            name=f"exl3_gemv_simd_k{k}_cb{int(cb)}_mt{mt}_nb{had_nb}_v19",
            input_names=names,
            output_names=["out"],
            source=src,
        )
    return _gemv_simd_kernels[key]


_gemv_post_kernels: dict[tuple[int, int], Callable[..., Any]] = {}
# Fused post-Hadamard epilogue GEMV (v18). Measured 4-8% SLOWER than the
# separate finish dispatch on M5 Max (8 sequential out-tiles per threadgroup
# cut occupancy more than the saved dispatch gap) — opt-in for other hardware.
_USE_POST_FUSE = os.environ.get("EXL3_FUSE_POST", "0") == "1"


def _gemv_post_kernel(k: int, cb: CodebookMode) -> Callable[..., Any]:
    key = (k, int(cb))
    if key not in _gemv_post_kernels:
        _gemv_post_kernels[key] = mx.fast.metal_kernel(
            name=f"exl3_gemv_post_k{k}_cb{int(cb)}_v18",
            input_names=["xh", "svh", "trellis", "perm", "tile_sub", "dims"],
            output_names=["out"],
            source=_gemv_post_source(k, cb),
        )
    return _gemv_post_kernels[key]


def inner_gemv_post_mlx(
    xh: mx.array,
    svh: mx.array,
    trellis_u16: mx.array,
    k: int,
    cb: CodebookMode | int,
    tile_sub: mx.array | None = None,
    n_sub: int = 1,
) -> mx.array | None:
    """M=1 GEMV with post-Hadamard + svh fused (one dispatch fewer per linear).

    ``xh`` is the PREPARED activation (n_sub, in); returns the finished output
    (still fp32; caller casts). None if the shape can't use this path.
    """
    cb = CodebookMode(cb)
    if not _USE_POST_FUSE or k == 7:
        return None
    in_tiles, out_tiles, _ = trellis_u16.shape
    if out_tiles % 8 != 0:
        return None
    out_features = out_tiles * 16
    blocks = out_tiles // 8

    n_splits = 1
    while blocks * n_splits < 4096 and in_tiles // (n_splits * 2) >= 32:
        n_splits *= 2
    dims = mx.array([in_tiles, out_tiles, 1, n_splits, n_sub], dtype=mx.uint32)
    kernel = _gemv_post_kernel(k, cb)
    out = kernel(
        inputs=[
            xh.reshape(-1).astype(mx.float16),
            svh.reshape(-1).astype(mx.float16),
            trellis_u16.reshape(-1).view(mx.uint32),
            _fwd_perm_u32(),
            tile_sub if tile_sub is not None else _dummy_sub(),
            dims,
        ],
        template=[("T", mx.float32)],
        grid=(blocks * _GEM_THREADS, 1, n_splits),
        threadgroup=(_GEM_THREADS, 1, 1),
        output_shapes=[(n_splits * out_features,)],
        output_dtypes=[mx.float32],
    )[0]
    out = out.reshape(1, n_splits, out_features)
    if n_splits > 1:
        out = out.sum(axis=1)
    return out.reshape(1, out_features)


_HAD_NB_BUCKETS = (1280, 2560, 5120)


def inner_gemv_had_mlx(
    x_raw: mx.array,
    suh: mx.array,
    trellis_u16: mx.array,
    k: int,
    cb: CodebookMode | int,
    tile_sub: mx.array | None = None,
    n_sub: int = 1,
) -> mx.array | None:
    """Fused pre-Hadamard + GEMV (M=1): one dispatch instead of prep + GEMV.

    ``x_raw`` is the UNROTATED activation (in,); ``suh`` is (n_sub * in,).
    Returns None when the shape can't use the fused path (caller falls back).
    """
    cb = CodebookMode(cb)
    if k == 7:
        return None
    in_tiles, out_tiles, _ = trellis_u16.shape

    n_splits = 1
    while out_tiles * n_splits < 8192 and in_tiles // (n_splits * 2) >= 128:
        n_splits *= 2
    # split ranges must align to whole 128-wide Hadamard blocks (8 tiles)
    while n_splits > 1 and ((in_tiles + n_splits - 1) // n_splits) % 8 != 0:
        n_splits //= 2
    tiles_per_split = (in_tiles + n_splits - 1) // n_splits
    need = tiles_per_split * 16
    nb = next((b for b in _HAD_NB_BUCKETS if need <= b), None)
    if nb is None:
        return None

    trellis_u32 = trellis_u16.reshape(-1).view(mx.uint32)
    out_features = out_tiles * 16
    dims = mx.array([in_tiles, out_tiles, 1, n_splits, n_sub, 0], dtype=mx.uint32)
    kernel = _gemv_simd_kernel(k, cb, 1, nb)
    out = kernel(
        inputs=[
            x_raw.reshape(-1).astype(mx.float16),
            suh.reshape(-1).astype(mx.float16),
            trellis_u32,
            _fwd_perm_u32(),
            tile_sub if tile_sub is not None else _dummy_sub(),
            _dummy_sub(),
            dims,
        ],
        template=[("T", mx.float32)],
        grid=(out_tiles * _GEM_THREADS, 1, n_splits),
        threadgroup=(_GEM_THREADS, 1, 1),
        output_shapes=[(n_splits * out_features,)],
        output_dtypes=[mx.float32],
    )[0]
    out = out.reshape(1, n_splits, out_features)
    if n_splits > 1:
        out = out.sum(axis=1)
    return out.reshape(1, out_features)
_dummy_sub_arr: mx.array | None = None
_DECODE_LUTS: dict[int, mx.array] = {}


def _dummy_sub() -> mx.array:
    global _dummy_sub_arr
    if _dummy_sub_arr is None:
        _dummy_sub_arr = mx.zeros((1,), dtype=mx.uint32)
    return _dummy_sub_arr


def _decode_lut(cb: CodebookMode) -> mx.array:
    """All 65536 codeword values, decoded by the same Metal decode kernel."""
    key = int(cb)
    lut = _DECODE_LUTS.get(key)
    if lut is None:
        from .metal_kernels import decode_codewords_mlx

        lut = decode_codewords_mlx(mx.arange(65536, dtype=mx.uint32), cb)
        mx.eval(lut)
        _DECODE_LUTS[key] = lut
    return lut


def _gemm_devx_source(k: int, cb: CodebookMode, mt: int) -> str:
    """v20: small-batch GEMM, x device-direct from a TRANSPOSED (n_sub, in,
    MT) half buffer — one contiguous load per weight serves all MT rows.

    The v16 staged design is threadgroup-BANDWIDTH bound at mt=8 (32 B of x
    per weight through tg memory; measured 201 Gw/s vs the ~308 slot model,
    and halving acc registers changed nothing). Device-direct transposed
    loads ride L1 instead: mt=8 309-318 Gw/s (+58%), mt=4 456-486 (+33%,
    i.e. AT the mt=1 GEMV's rate — the mt-tax is gone). Same lane/fma
    order and dq4 bits as v16, so outputs are bit-identical; zero hot-loop
    barriers. k=7 is excluded upstream (use_simd) like v16."""
    packed_u32 = k * 256 // 32
    decode = _decode_expr(cb, cw_in="cw")
    vec = 4 if mt % 4 == 0 else 2
    nq = mt // vec
    half_t = "half4" if vec == 4 else "half2"
    float_t = "float4" if vec == 4 else "float2"
    slot_body = "".join(
        f"""
        {{
            uint cw = cws[{i}];
{decode}
            const device {half_t}* xp =
                (const device {half_t}*)(xt + (ulong)(tk * 16u + row_[{i}]) * mt_total);
"""
        + "".join(
            f"""            acc4[{i}][{q}] = fma({float_t}(xp[{q}]), {float_t}(dq_val), acc4[{i}][{q}]);
"""
            for q in range(nq)
        )
        + """        }
"""
        for i in range(4)
    )
    return f"""
#define PACKED_U32 {packed_u32}
#define K_BITS {k}
#define MT {mt}u

    uint tn = threadgroup_position_in_grid.x;
    uint mg = threadgroup_position_in_grid.y;        // row group (8 rows each)
    uint tid = thread_position_in_threadgroup.x;
    uint lane = tid & 31u;
    uint sg = tid >> 5u;
    uint sgp = sg >> 1u;
    uint half_ = sg & 1u;
    uint in_tiles = dims[0];
    uint out_tiles = dims[1];
    uint batch = dims[2];
    uint n_splits = dims[3];
    uint n_sub = dims[4];
    uint mt_total = dims[5];                         // padded row count in xt
    uint mm_base = mg * MT;
    uint in_features = in_tiles * 16u;
    uint out_features = out_tiles * 16u;
    uint sub = (n_sub > 1u) ? tile_sub[tn] : 0u;

    uint split = threadgroup_position_in_grid.z;
    uint tiles_per_split = (in_tiles + n_splits - 1u) / n_splits;
    uint tk_begin = split * tiles_per_split;
    uint tk_end = min(tk_begin + tiles_per_split, in_tiles);

    uint pos_[4];
    uint row_[4];
    for (uint j = 0u; j < 2u; j++) {{
        uint t = half_ * 64u + lane * 2u + j;
        pos_[j * 2u] = perm[t * 2u];
        pos_[j * 2u + 1u] = perm[t * 2u + 1u];
        row_[j * 2u] = pos_[j * 2u] >> 4u;
        row_[j * 2u + 1u] = pos_[j * 2u + 1u] >> 4u;
    }}
    uint c0_ = half_ * 128u + lane * 4u;
    int e_last_ = int(c0_ + 4u) * K_BITS + 256 * K_BITS;
    int i_end_ = (e_last_ - 1) / 32;
    uint ig1_ = uint(i_end_) % PACKED_U32;
    uint ig0_ = uint(i_end_ - 1) % PACKED_U32;
    uint s3_ = uint((i_end_ + 1) * 32 - e_last_);

    {float_t} acc4[4][{nq}];
    for (uint j = 0u; j < 4u; j++) {{
        for (uint q = 0u; q < {nq}u; q++) {{
            acc4[j][q] = {float_t}(0.0f);
        }}
    }}

    const device half* xt = xh + (ulong)sub * in_features * mt_total + mm_base;
    for (uint tk = tk_begin + sgp; tk < tk_end; tk += 2u) {{
        const device uint* words = trellis + ((ulong)tk * out_tiles + tn) * PACKED_U32;
        ulong merged = ((ulong)words[ig0_] << 32) | (ulong)words[ig1_];
        uint cws[4];
        cws[3] = uint(merged >> s3_) & 0xFFFFu;
        cws[2] = uint(merged >> (s3_ + K_BITS)) & 0xFFFFu;
        cws[1] = uint(merged >> (s3_ + 2u * K_BITS)) & 0xFFFFu;
        cws[0] = uint(merged >> (s3_ + 3u * K_BITS)) & 0xFFFFu;
{slot_body}
    }}

    threadgroup float tg_w[2][256];
    for (uint mm = 0u; mm < MT; mm++) {{
        threadgroup_barrier(mem_flags::mem_threadgroup);
        for (uint j = 0u; j < 4u; j++) {{
            tg_w[sgp][pos_[j]] = acc4[j][mm / {vec}u][mm % {vec}u];
        }}
        threadgroup_barrier(mem_flags::mem_threadgroup);

        if (tid < 16u && mm_base + mm < batch) {{
            float s = 0.0f;
            for (uint r = 0u; r < 16u; r++) {{
                uint p = r * 16u + tid;
                s += tg_w[0][p] + tg_w[1][p];
            }}
            out[((mm_base + mm) * n_splits + split) * out_features + tn * 16u + tid] = s;
        }}
    }}
"""


_gemm_devx_kernels: dict[tuple[int, int, int], Any] = {}
_USE_DEVX = os.environ.get("EXL3_GEMM_DEVX", "1") == "1"


def _gemm_devx_kernel(k: int, cb: CodebookMode, mt: int) -> Callable[..., Any]:
    key = (k, int(cb), mt)
    if key not in _gemm_devx_kernels:
        _gemm_devx_kernels[key] = mx.fast.metal_kernel(
            name=f"exl3_gemm_devx_k{k}_cb{int(cb)}_mt{mt}_v20",
            input_names=["xh", "trellis", "perm", "tile_sub", "tile_map", "dims"],
            output_names=["out"],
            source=_gemm_devx_source(k, cb, mt),
        )
    return _gemm_devx_kernels[key]


def _gem_kernel(k: int, cb: CodebookMode, mt: int, use_lut: bool) -> Callable[..., Any]:
    key = (k, int(cb), mt, use_lut)
    if key not in _gem_kernels:
        _gem_kernels[key] = mx.fast.metal_kernel(
            name=f"exl3_gem_k{k}_cb{int(cb)}_mt{mt}_lut{int(use_lut)}_v11",
            input_names=["xh", "trellis", "perm", "tile_sub", "lut", "dims"],
            output_names=["out"],
            source=_gem_source(k, cb, mt, use_lut),
        )
    return _gem_kernels[key]


def _run_inner_gem(
    xh: mx.array,
    trellis_u16: mx.array,
    k: int,
    cb: CodebookMode | int,
    *,
    tile_sub: mx.array | None = None,
) -> mx.array:
    """Inner GEMM on the packed trellis.

    ``xh`` is (batch, in), or (batch, n_sub, in) for fused sub-layer groups
    with ``tile_sub`` mapping each out-tile to its sub-layer's xh row.
    """
    cb = CodebookMode(cb)
    if not 1 <= k <= 8:
        raise ValueError(f"K must be in [1, 8], got {k}")
    if trellis_u16.ndim != 3:
        raise ValueError("trellis must be 3D")

    if xh.ndim == 3:
        batch, n_sub, in_features = xh.shape
        if tile_sub is None:
            raise ValueError("stacked xh requires tile_sub")
    else:
        xh = xh.reshape(-1, xh.shape[-1])
        batch, in_features = xh.shape
        n_sub = 1
    # fp16 activations halve x traffic; the kernel stages them as fp32 in
    # threadgroup memory and accumulates in fp32 regardless.
    xh_flat = xh.astype(mx.float16).reshape(-1)
    in_tiles, out_tiles, _ = trellis_u16.shape
    if in_features != in_tiles * 16:
        raise ValueError("xh in_features mismatch")

    # Reinterpret the device-resident uint16 trellis as uint32 words (same
    # little-endian byte layout the CUDA kernels read) — no host roundtrip.
    trellis_u32 = trellis_u16.reshape(-1).view(mx.uint32)
    out_features = out_tiles * 16

    # Decode each tile once per MT batch rows.
    mt = 1 if batch == 1 else _M_TILE
    m_groups = (batch + mt - 1) // mt

    # The barrier-free simd kernel covers small batches with one row-group
    # (register accumulators per row); larger batches use the staged kernel.
    # k=7 breaks the dq4 two-word invariant (3K+16 = 37 bits can straddle 3
    # words); it falls back to the staged kernel.
    # The v20 devx kernel additionally covers rows 9-16 with TWO row groups
    # along grid.y (each group re-decodes the trellis — the inherent
    # per-8-rows amortization limit; still far ahead of the staged path).
    devx_ok = _USE_DEVX and 1 < batch <= 16 and k != 7
    use_simd = _USE_SIMD_GEMV and (batch <= 8 or devx_ok) and k != 7
    simd_mt = 1 if batch == 1 else (2 if batch == 2 else (4 if batch <= 4 else 8))
    devx_groups = (batch + simd_mt - 1) // simd_mt if devx_ok else 1

    # Enough threadgroups to fill the GPU (measured optimum ~8k on M5 Max),
    # but never shrink a split below 32 in-tiles — short loops drown in
    # partial-sum overhead (measured: 2B layers regressed 2x at fine splits).
    # The simd kernel strides 4 simdgroups over each split: keep >=32 tiles
    # per simdgroup so the per-lane setup amortizes. The mt>1 layout has half
    # the per-lane setup, so it tolerates finer splits (swept).
    # Exception (Phase 24, the MoE Phase 22 lesson at dense scale): tiny-out
    # layers (in_proj_b/a: out_tiles=2) at mt>1 otherwise launch ~4
    # threadgroups on the serial critical path of every verify — latency
    # beats amortization there (swept 32.5 -> 21 µs at n=16..20).
    min_split_tiles = (128 if simd_mt == 1 else 64) if use_simd else 32
    if use_simd and simd_mt > 1 and out_tiles <= 8:
        min_split_tiles = 8
    n_splits = 1
    while (
        out_tiles * m_groups * n_splits < 8192
        and in_tiles // (n_splits * 2) >= min_split_tiles
    ):
        n_splits *= 2
    dims = mx.array([in_tiles, out_tiles, batch, n_splits, n_sub, 0], dtype=mx.uint32)

    if use_simd:
        grid_y = 1
        if devx_ok and simd_mt > 1:
            # v20 device-direct path: transpose to (n_sub, in, B) and pad
            # the row dim to MT*groups so each weight's rows ride one
            # vector load; rows 9-16 take a second row group along grid.y.
            mt_total = simd_mt * devx_groups
            x3 = xh.astype(mx.float16)
            if x3.ndim == 2:
                x3 = x3[:, None, :]
            xt = x3.transpose(1, 2, 0)
            if batch < mt_total:
                xt = mx.pad(xt, [(0, 0), (0, 0), (0, mt_total - batch)])
            xin = mx.contiguous(xt).reshape(-1)
            kernel = _gemm_devx_kernel(k, cb, simd_mt)
            dims = mx.array(
                [in_tiles, out_tiles, batch, n_splits, n_sub, mt_total],
                dtype=mx.uint32,
            )
            grid_y = devx_groups
        else:
            xin = xh_flat
            kernel = _gemv_simd_kernel(k, cb, simd_mt)
        out = kernel(
            inputs=[
                xin,
                trellis_u32,
                _fwd_perm_u32(),
                tile_sub if tile_sub is not None else _dummy_sub(),
                _dummy_sub(),
                dims,
            ],
            template=[("T", mx.float32)],
            grid=(out_tiles * _GEM_THREADS, grid_y, n_splits),
            threadgroup=(_GEM_THREADS, 1, 1),
            output_shapes=[(batch * n_splits * out_features,)],
            output_dtypes=[mx.float32],
        )[0]
        out = out.reshape(batch, n_splits, out_features)
        if n_splits > 1:
            out = out.sum(axis=1)
        return out.reshape(batch, out_features)

    kernel = _gem_kernel(k, cb, mt, _USE_LUT)
    out = kernel(
        inputs=[
            xh_flat,
            trellis_u32,
            _fwd_perm_u32(),
            tile_sub if tile_sub is not None else _dummy_sub(),
            _decode_lut(cb) if _USE_LUT else _dummy_sub(),
            dims,
        ],
        template=[("T", mx.float32)],
        grid=(out_tiles * _GEM_THREADS, m_groups, n_splits),
        threadgroup=(_GEM_THREADS, 1, 1),
        output_shapes=[(batch * n_splits * out_features,)],
        output_dtypes=[mx.float32],
    )[0]
    out = out.reshape(batch, n_splits, out_features)
    if n_splits > 1:
        out = out.sum(axis=1)
    return out.reshape(batch, out_features)


def inner_gem_fused_mlx(
    xh_stack: mx.array,
    trellis_u16: mx.array,
    k: int,
    cb: CodebookMode | int,
    tile_sub: mx.array,
) -> mx.array:
    """Fused-group GEMM: ``xh_stack`` is (batch, n_sub, in) — one launch for
    several same-K linears whose trellises are concatenated along out_tiles."""
    if xh_stack.ndim == 2:
        xh_stack = xh_stack[None]
    return _run_inner_gem(xh_stack, trellis_u16, k, cb, tile_sub=tile_sub)


def inner_gemv_mlx(
    xh: mx.array,
    trellis_u16: mx.array,
    k: int,
    cb: CodebookMode | int,
) -> mx.array:
    """Inner GEMV ``y = xh @ W`` for a single Hadamard-transformed row."""
    flat = xh.reshape(-1).astype(mx.float32)
    if flat.size != flat.shape[0]:
        raise ValueError("invalid xh")
    return _run_inner_gem(flat.reshape(1, -1), trellis_u16, k, cb).reshape(-1)


def inner_gemm_mlx(
    xh: mx.array,
    trellis_u16: mx.array,
    k: int,
    cb: CodebookMode | int,
) -> mx.array:
    """Inner batched GEMM ``Y = XH @ W`` without materializing ``W`` (Phase 3b)."""
    return _run_inner_gem(xh, trellis_u16, k, cb)


# ---------------------------------------------------------------------------
# v19c: segmented trellis GEMM on simdgroup matrices (MoE prefill, M > 8)
# ---------------------------------------------------------------------------
# llama.cpp mul_mm pattern with trellis decode as the dequant stage. Each
# threadgroup owns a (64-row, 64-col) tile of one expert SEGMENT of the
# pre-sorted (token, slot) rows; 4 simdgroups split it 2x2 into 32x32
# sub-tiles (16 fp32 accumulator fragments each — the register budget).
# Per 32-deep k-stage it decodes 2 in-tiles x 4 out-tiles ONCE into
# threadgroup memory and runs simdgroup_half8x8 mma with A fragments loaded
# DEVICE-DIRECT from the sorted x rows (callers pad x by one block so tail
# loads stay in bounds; out-of-segment rows compute garbage that the store
# discards). No fp16 W ever touches device memory.
#
# Measured apportioning (S=4096, 35B-A3B dims): decode ~1%, x staging ~8%,
# mma loop ~91% — so v19b's dq4 funnels and double-buffering were noise and
# were dropped; this version spends its complexity budget on the mma loop
# (0.5 loads/mma vs 0.625, one barrier per 32-k vs two per 16-k).
# EXL3_MM_NODECODE=1 keeps the decode-ablation diagnostic.

_MM_BM = 64  # token rows per block
_MM_BN = 64  # out cols per threadgroup
_MM_WS = 72  # wblk row stride in halfs (32 rows x 64 cols, padded)

# DSv4.1 (384 experts x top-6) at R=512 puts only ~8 live token rows in each
# 64-row block, so 7/8 of the token-row fragments and 4/5 of the mma issue are
# dead work: the store loop already discards every row >= blk_len, and the
# A-fragment loads for those rows are pure latency. Measured on layer 20
# (E=384, D=5120, H=1152, N=3072, m4-1): 74.6 -> 32.5 ms for gu+dn, bit-exact
# on the live rows; the gain holds from N=510 (2.6x) down to N=24576 (1.2x).
# EXL3_MM_SEG=v19c restores the stock kernel.
_MM_SEG_VERSION = os.environ.get("EXL3_MM_SEG", "v19d")

_mm_seg_kernels: dict[tuple[int, int, str], Callable[..., Any]] = {}

_WBLK_ANCHOR = "    threadgroup half wblk[32u * 72u];   // 2 in-tiles x 4 out-tiles"
_MMA_BLOCK = """        for (uint k2 = 0u; k2 < 4u; k2++) {
            simdgroup_half8x8 bf0;
            simdgroup_half8x8 bf1;
            simdgroup_half8x8 bf2;
            simdgroup_half8x8 bf3;
            const threadgroup half* wrow =
                &wblk[k2 * 8u * 72u + sgc * 32u];
            simdgroup_load(bf0, wrow, 72u);
            simdgroup_load(bf1, wrow + 8u, 72u);
            simdgroup_load(bf2, wrow + 16u, 72u);
            simdgroup_load(bf3, wrow + 24u, 72u);
            for (uint r = 0u; r < 4u; r++) {
                simdgroup_half8x8 a;
                simdgroup_load(
                    a, xrow + (ulong)(r * 8u) * in_features + ks * 32u + k2 * 8u,
                    in_features);
                simdgroup_multiply_accumulate(C[r][0], a, bf0, C[r][0]);
                simdgroup_multiply_accumulate(C[r][1], a, bf1, C[r][1]);
                simdgroup_multiply_accumulate(C[r][2], a, bf2, C[r][2]);
                simdgroup_multiply_accumulate(C[r][3], a, bf3, C[r][3]);
            }
        }"""

# rlive: how many of this simdgroup-row's four 8-token fragments are live.
# Fragment r covers rows [sgr*32 + r*8, +8); the store loop drops every row
# >= blk_len, so a fragment past blk_len contributes nothing to `out`. That is
# what makes the guard a pure work elimination: it cannot change a live value.
_GUARD = """    uint rlive = 0u;
    if (blk_len > sgr * 32u) {
        uint rrem = blk_len - sgr * 32u;
        rlive = (rrem > 32u) ? 4u : ((rrem + 7u) >> 3u);
    }
"""

def _mma_r_blocks(hoist: bool, indent: str = "            ") -> str:
    """Four guarded copies of the row-fragment body with a LITERAL row index.

    A runtime `for (r = 0; r < rlive; r++)` makes `C[r][...]` a dynamic index
    into the simdgroup accumulator array, which costs the compiler the static
    register allocation: measured 2.4x SLOWER at N=18432 (segments fill their
    blocks, rlive=4 everywhere) versus the stock loop. Emitting one block per
    row keeps the indexing static. Accumulation order per accumulator is
    unchanged (k2 ascending), so results stay bit-exact.
    """
    blocks = []
    for r in range(4):
        if hoist:
            body = f"""if (rlive > {r}u) {{
            simdgroup_half8x8 af[4];
            for (uint k2 = 0u; k2 < 4u; k2++) {{
                simdgroup_load(
                    af[k2],
                    xrow + (ulong)({r}u * 8u) * in_features + ks * 32u + k2 * 8u,
                    in_features);
            }}
            for (uint k2 = 0u; k2 < 4u; k2++) {{
                simdgroup_half8x8 bf0;
                simdgroup_half8x8 bf1;
                simdgroup_half8x8 bf2;
                simdgroup_half8x8 bf3;
                const threadgroup half* wrow =
                    &wblk[k2 * 8u * {_MM_WS}u + sgc * 32u];
                simdgroup_load(bf0, wrow, {_MM_WS}u);
                simdgroup_load(bf1, wrow + 8u, {_MM_WS}u);
                simdgroup_load(bf2, wrow + 16u, {_MM_WS}u);
                simdgroup_load(bf3, wrow + 24u, {_MM_WS}u);
                simdgroup_multiply_accumulate(C[{r}][0], af[k2], bf0, C[{r}][0]);
                simdgroup_multiply_accumulate(C[{r}][1], af[k2], bf1, C[{r}][1]);
                simdgroup_multiply_accumulate(C[{r}][2], af[k2], bf2, C[{r}][2]);
                simdgroup_multiply_accumulate(C[{r}][3], af[k2], bf3, C[{r}][3]);
            }}
        }}
"""
        else:
            body = f"""if (rlive > {r}u) {{
            for (uint k2 = 0u; k2 < 4u; k2++) {{
                simdgroup_half8x8 bf0;
                simdgroup_half8x8 bf1;
                simdgroup_half8x8 bf2;
                simdgroup_half8x8 bf3;
                const threadgroup half* wrow =
                    &wblk[k2 * 8u * {_MM_WS}u + sgc * 32u];
                simdgroup_load(bf0, wrow, {_MM_WS}u);
                simdgroup_load(bf1, wrow + 8u, {_MM_WS}u);
                simdgroup_load(bf2, wrow + 16u, {_MM_WS}u);
                simdgroup_load(bf3, wrow + 24u, {_MM_WS}u);
                simdgroup_half8x8 a;
                simdgroup_load(
                    a, xrow + (ulong)({r}u * 8u) * in_features + ks * 32u + k2 * 8u,
                    in_features);
                simdgroup_multiply_accumulate(C[{r}][0], a, bf0, C[{r}][0]);
                simdgroup_multiply_accumulate(C[{r}][1], a, bf1, C[{r}][1]);
                simdgroup_multiply_accumulate(C[{r}][2], a, bf2, C[{r}][2]);
                simdgroup_multiply_accumulate(C[{r}][3], a, bf3, C[{r}][3]);
            }}
        }}
"""
        blocks.append(indent + body.replace("\n", "\n" + indent).rstrip() + "\n")
    return "".join(blocks)


# Full blocks (the large-N / long-segment regime) run the ORIGINAL loop verbatim
# so the hot path stays byte-identical to the stock kernel; short blocks take
# the per-row form. One dispatch per stage instead of one test per row keeps
# the large-N cost at ~0 (measured 6% -> within noise).
_MMA_FULL = """            for (uint k2 = 0u; k2 < 4u; k2++) {
            simdgroup_half8x8 bf0;
            simdgroup_half8x8 bf1;
            simdgroup_half8x8 bf2;
            simdgroup_half8x8 bf3;
            const threadgroup half* wrow =
                &wblk[k2 * 8u * %(ws)du + sgc * 32u];
            simdgroup_load(bf0, wrow, %(ws)du);
            simdgroup_load(bf1, wrow + 8u, %(ws)du);
            simdgroup_load(bf2, wrow + 16u, %(ws)du);
            simdgroup_load(bf3, wrow + 24u, %(ws)du);
            for (uint r = 0u; r < 4u; r++) {
                simdgroup_half8x8 a;
                simdgroup_load(
                    a, xrow + (ulong)(r * 8u) * in_features + ks * 32u + k2 * 8u,
                    in_features);
                simdgroup_multiply_accumulate(C[r][0], a, bf0, C[r][0]);
                simdgroup_multiply_accumulate(C[r][1], a, bf1, C[r][1]);
                simdgroup_multiply_accumulate(C[r][2], a, bf2, C[r][2]);
                simdgroup_multiply_accumulate(C[r][3], a, bf3, C[r][3]);
            }
        }
""" % {"ws": _MM_WS}


def _mma_guarded(hoist: bool) -> str:
    """Dispatch once per stage: full blocks -> stock loop, short -> per-row."""
    body = _mma_r_blocks(hoist)
    return (
        "        if (rlive == 4u) {\n"
        + _MMA_FULL
        + "        } else if (rlive > 0u) {\n"
        + body
        + "        }\n"
    )


_MMA_GUARDED = _mma_guarded(hoist=False)
_MMA_HOISTED = _mma_guarded(hoist=True)


def _mm_seg_guarded(src: str) -> str:
    """Drop the dead token-row fragments (pure work elimination)."""
    if "uint rlive" in src:
        return src
    if _WBLK_ANCHOR not in src:
        raise ValueError("_mm_seg_guarded: wblk anchor not found")
    src = src.replace(_WBLK_ANCHOR, _GUARD + _WBLK_ANCHOR, 1)
    if _MMA_BLOCK not in src:
        raise ValueError("_mm_seg_guarded: mma block not found")
    return src.replace(_MMA_BLOCK, _MMA_GUARDED, 1)


def _mm_seg_hoisted(src: str) -> str:
    """Guarded source + A-fragment loads issued ahead of the mma chain."""
    if "simdgroup_half8x8 af[4]" in src:
        return src
    src = _mm_seg_guarded(src)
    if _MMA_GUARDED not in src:
        # a previously-hoisted or foreign source: nothing to do
        return src
    return src.replace(_MMA_GUARDED, _MMA_HOISTED, 1)


def _mm_seg_source(k: int, cb: CodebookMode) -> str:
    packed_u32 = k * 256 // 32
    decode = _decode_expr(cb, cw_in="cw")
    if os.environ.get("EXL3_MM_NODECODE", "0") == "1":
        decode = "float dq_val = float(cw & 1u);"
    decode_lines = decode_bs(decode)
    return f"""
#define PACKED_U32 {packed_u32}
#define K_BITS {k}

    uint b = threadgroup_position_in_grid.y;
    if (b >= nbr[0]) {{
        return;
    }}
    uint colb = threadgroup_position_in_grid.x;
    uint tid = thread_position_in_threadgroup.x;     // 128 threads
    uint lane = tid & 31u;
    uint sgid = tid >> 5u;
    uint sgr = sgid >> 1u;                            // 2x2 simdgroup grid
    uint sgc = sgid & 1u;

    uint in_tiles = dims[0];
    uint tiles_per_e = dims[1];
    uint src_tiles = dims[2];
    uint tn_base = dims[3];
    uint out_e = dims[4];
    uint nb_max = dims[5];
    uint in_features = in_tiles * 16u;

    uint e = blk_tab[b];
    uint row0 = blk_tab[nb_max + b];
    uint blk_len = blk_tab[2u * nb_max + b];
    uint tn0 = tn_base + e * tiles_per_e + colb * 4u;

    // decode-position precompute (fixed per thread; decode_full_t mapping)
    uint dcol = tid >> 3u;        // out col 0..15 within tile
    uint rp = tid & 7u;           // in row-pair 0..7
    uint i0_[2];
    uint i1_[2];
    uint sh_[2];
    for (uint j = 0u; j < 2u; j++) {{
        uint src = inv_perm[(2u * rp + j) * 16u + dcol];
        uint t = src >> 1u;
        int b0 = int(t) * 2 * K_BITS + K_BITS - 16 + 256 * K_BITS;
        int b2 = b0 + K_BITS + 16;
        i0_[j] = uint(b0 / 32) % PACKED_U32;
        i1_[j] = uint((b2 - 1) / 32) % PACKED_U32;
        sh_[j] = uint(((b2 - 1) / 32 + 1) * 32 - b2) + ((src & 1u) ? 0u : K_BITS);
    }}

    threadgroup half wblk[32u * {_MM_WS}u];   // 2 in-tiles x 4 out-tiles
    threadgroup float csc[4u * 64u];

    simdgroup_float8x8 C[4][4];
    for (uint r = 0u; r < 4u; r++) {{
        for (uint c = 0u; c < 4u; c++) {{
            C[r][c] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
        }}
    }}

    const device half* xrow = xh + (ulong)(row0 + sgr * 32u) * in_features;
    uint stages = in_tiles >> 1u;             // in_tiles is even (>=32)
    for (uint ks = 0u; ks < stages; ks++) {{
        threadgroup_barrier(mem_flags::mem_threadgroup);
        for (uint it2 = 0u; it2 < 2u; it2++) {{
            uint tk = ks * 2u + it2;
            for (uint lt = 0u; lt < 4u; lt++) {{
                const device uint* words =
                    trellis + ((ulong)tk * src_tiles + tn0 + lt) * PACKED_U32;
                for (uint j = 0u; j < 2u; j++) {{
                    ulong merged =
                        ((ulong)words[i0_[j]] << 32) | (ulong)words[i1_[j]];
                    uint cw = uint(merged >> sh_[j]) & 0xFFFFu;
{decode_lines}
                    wblk[(it2 * 16u + 2u * rp + j) * {_MM_WS}u + lt * 16u + dcol] =
                        half(dq_val);
                }}
            }}
        }}
        threadgroup_barrier(mem_flags::mem_threadgroup);
        for (uint k2 = 0u; k2 < 4u; k2++) {{
            simdgroup_half8x8 bf0;
            simdgroup_half8x8 bf1;
            simdgroup_half8x8 bf2;
            simdgroup_half8x8 bf3;
            const threadgroup half* wrow =
                &wblk[k2 * 8u * {_MM_WS}u + sgc * 32u];
            simdgroup_load(bf0, wrow, {_MM_WS}u);
            simdgroup_load(bf1, wrow + 8u, {_MM_WS}u);
            simdgroup_load(bf2, wrow + 16u, {_MM_WS}u);
            simdgroup_load(bf3, wrow + 24u, {_MM_WS}u);
            for (uint r = 0u; r < 4u; r++) {{
                simdgroup_half8x8 a;
                simdgroup_load(
                    a, xrow + (ulong)(r * 8u) * in_features + ks * 32u + k2 * 8u,
                    in_features);
                simdgroup_multiply_accumulate(C[r][0], a, bf0, C[r][0]);
                simdgroup_multiply_accumulate(C[r][1], a, bf1, C[r][1]);
                simdgroup_multiply_accumulate(C[r][2], a, bf2, C[r][2]);
                simdgroup_multiply_accumulate(C[r][3], a, bf3, C[r][3]);
            }}
        }}
    }}

    // store: fp32 frags -> tg scratch -> half device rows within the segment
    uint cb0 = colb * {_MM_BN}u + sgc * 32u;
    uint rbase = sgr * 32u;
    for (uint r = 0u; r < 4u; r++) {{
        if (rbase + r * 8u >= blk_len) {{
            break;
        }}
        for (uint cf = 0u; cf < 4u; cf++) {{
            simdgroup_store(C[r][cf], &csc[sgid * 64u], 8u);
            simdgroup_barrier(mem_flags::mem_threadgroup);
            for (uint i = lane; i < 64u; i += 32u) {{
                uint rr = i >> 3u;
                uint cc = i & 7u;
                uint gr = rbase + r * 8u + rr;
                if (gr < blk_len) {{
                    out[(ulong)(row0 + gr) * out_e + cb0 + cf * 8u + cc] =
                        half(csc[sgid * 64u + i]);
                }}
            }}
            simdgroup_barrier(mem_flags::mem_threadgroup);
        }}
    }}
"""


# v19f (EXL3_MM_SEG=v19f, default OFF): the same segmented GEMM with BN = 128 output columns per threadgroup (each simdgroup 32 rows x 64 columns: C[4][8]). Every output element still accumulates the
# same products in the same order (k stage ascending, k2 ascending), so the result is BIT-IDENTICAL to v19d. What changes is the traffic and sync per MMA: the A (activation) fragments, loaded device-direct
# for every k step, are re-read by half as many column-block threadgroups (6 GB per MoE layer at 1826 rows -> 3 GB), and the two barriers per 32-deep stage are amortised over twice the MMAs. Needs out_e % 128 == 0
# (DSv4.1: 2304 and 5120). Register budget: 64 accumulator + 8 B-fragment registers per lane (v21's 256-thread tile regressed on pressure; this keeps 128 threads).
_MM_BN_WIDE = 128
_MM_WS_WIDE = 136                     # wblk row stride in halfs (32 rows x 128 cols, padded)
_NCF_WIDE = 8                         # 8x8 column fragments per simdgroup


def _mma_wide_full() -> str:
    lines = ["            for (uint k2 = 0u; k2 < 4u; k2++) {",
             "                const threadgroup half* wrow = &wblk[k2 * 8u * %du + sgc * 64u];" % _MM_WS_WIDE]
    for c in range(_NCF_WIDE):
        lines += ["                simdgroup_half8x8 bf%d;" % c, "                simdgroup_load(bf%d, wrow + %du, %du);" % (c, 8 * c, _MM_WS_WIDE)]
    for r in range(4):
        lines += ["                {", "                    simdgroup_half8x8 a;",
                  "                    simdgroup_load(a, xrow + (ulong)(%du) * in_features + ks * 32u + k2 * 8u, in_features);" % (r * 8)]
        lines += ["                    simdgroup_multiply_accumulate(C[%d][%d], a, bf%d, C[%d][%d]);" % (r, c, c, r, c) for c in range(_NCF_WIDE)]
        lines += ["                }"]
    lines += ["            }"]
    return "\n".join(lines) + "\n"


def _mma_wide_rows() -> str:
    """Dead 8-row fragments skipped like v19d: one guarded block per row fragment with a LITERAL row index (static register allocation)."""
    out = []
    for r in range(4):
        out += ["            if (rlive > %du) {" % r, "                for (uint k2 = 0u; k2 < 4u; k2++) {",
                "                    const threadgroup half* wrow = &wblk[k2 * 8u * %du + sgc * 64u];" % _MM_WS_WIDE]
        for c in range(_NCF_WIDE):
            out += ["                    simdgroup_half8x8 bf%d;" % c, "                    simdgroup_load(bf%d, wrow + %du, %du);" % (c, 8 * c, _MM_WS_WIDE)]
        out += ["                    simdgroup_half8x8 a;",
                "                    simdgroup_load(a, xrow + (ulong)(%du) * in_features + ks * 32u + k2 * 8u, in_features);" % (r * 8)]
        out += ["                    simdgroup_multiply_accumulate(C[%d][%d], a, bf%d, C[%d][%d]);" % (r, c, c, r, c) for c in range(_NCF_WIDE)]
        out += ["                }", "            }"]
    return "\n".join(out) + "\n"


def _mm_seg_source_wide(k: int, cb: CodebookMode) -> str:
    packed_u32 = k * 256 // 32
    decode = _decode_expr(cb, cw_in="cw")
    if os.environ.get("EXL3_MM_NODECODE", "0") == "1":
        decode = "float dq_val = float(cw & 1u);"
    decode_lines = decode_bs(decode)
    ws, bn, ncf = _MM_WS_WIDE, _MM_BN_WIDE, _NCF_WIDE
    return f"""
#define PACKED_U32 {packed_u32}
#define K_BITS {k}

    uint b = threadgroup_position_in_grid.y;
    if (b >= nbr[0]) {{
        return;
    }}
    uint colb = threadgroup_position_in_grid.x;
    uint tid = thread_position_in_threadgroup.x;     // 128 threads
    uint lane = tid & 31u;
    uint sgid = tid >> 5u;
    uint sgr = sgid >> 1u;                            // 2x2 simdgroup grid
    uint sgc = sgid & 1u;

    uint in_tiles = dims[0];
    uint tiles_per_e = dims[1];
    uint src_tiles = dims[2];
    uint tn_base = dims[3];
    uint out_e = dims[4];
    uint nb_max = dims[5];
    uint in_features = in_tiles * 16u;

    uint e = blk_tab[b];
    uint row0 = blk_tab[nb_max + b];
    uint blk_len = blk_tab[2u * nb_max + b];
    uint tn0 = tn_base + e * tiles_per_e + colb * {bn // 16}u;

    uint dcol = tid >> 3u;
    uint rp = tid & 7u;
    uint i0_[2];
    uint i1_[2];
    uint sh_[2];
    for (uint j = 0u; j < 2u; j++) {{
        uint src = inv_perm[(2u * rp + j) * 16u + dcol];
        uint t = src >> 1u;
        int b0 = int(t) * 2 * K_BITS + K_BITS - 16 + 256 * K_BITS;
        int b2 = b0 + K_BITS + 16;
        i0_[j] = uint(b0 / 32) % PACKED_U32;
        i1_[j] = uint((b2 - 1) / 32) % PACKED_U32;
        sh_[j] = uint(((b2 - 1) / 32 + 1) * 32 - b2) + ((src & 1u) ? 0u : K_BITS);
    }}

{_GUARD}
    threadgroup half wblk[32u * {ws}u];   // 2 in-tiles x {bn // 16} out-tiles
    threadgroup float csc[4u * 64u];

    simdgroup_float8x8 C[4][{ncf}];
    for (uint r = 0u; r < 4u; r++) {{
        for (uint c = 0u; c < {ncf}u; c++) {{
            C[r][c] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
        }}
    }}

    const device half* xrow = xh + (ulong)(row0 + sgr * 32u) * in_features;
    uint stages = in_tiles >> 1u;             // in_tiles is even (>=32)
    for (uint ks = 0u; ks < stages; ks++) {{
        threadgroup_barrier(mem_flags::mem_threadgroup);
        for (uint it2 = 0u; it2 < 2u; it2++) {{
            uint tk = ks * 2u + it2;
            for (uint lt = 0u; lt < {bn // 16}u; lt++) {{
                const device uint* words =
                    trellis + ((ulong)tk * src_tiles + tn0 + lt) * PACKED_U32;
                for (uint j = 0u; j < 2u; j++) {{
                    ulong merged =
                        ((ulong)words[i0_[j]] << 32) | (ulong)words[i1_[j]];
                    uint cw = uint(merged >> sh_[j]) & 0xFFFFu;
{decode_lines}
                    wblk[(it2 * 16u + 2u * rp + j) * {ws}u + lt * 16u + dcol] =
                        half(dq_val);
                }}
            }}
        }}
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (rlive == 4u) {{
{_mma_wide_full()}        }} else if (rlive > 0u) {{
{_mma_wide_rows()}        }}
    }}

    uint cb0 = colb * {bn}u + sgc * {bn // 2}u;
    uint rbase = sgr * 32u;
    for (uint r = 0u; r < 4u; r++) {{
        if (rbase + r * 8u >= blk_len) {{
            break;
        }}
        for (uint cf = 0u; cf < {ncf}u; cf++) {{
            simdgroup_store(C[r][cf], &csc[sgid * 64u], 8u);
            simdgroup_barrier(mem_flags::mem_threadgroup);
            for (uint i = lane; i < 64u; i += 32u) {{
                uint rr = i >> 3u;
                uint cc = i & 7u;
                uint gr = rbase + r * 8u + rr;
                if (gr < blk_len) {{
                    out[(ulong)(row0 + gr) * out_e + cb0 + cf * 8u + cc] =
                        half(csc[sgid * 64u + i]);
                }}
            }}
            simdgroup_barrier(mem_flags::mem_threadgroup);
        }}
    }}
"""



# v23 (EXL3_MM_SEG=v23, default OFF): v19d plus a QUARTER mapping for short blocks. A 64-row block with <= 32 live rows (the norm at ~28 rows per expert: 8-row fragment efficiency 0.89, 64-row block efficiency
# 0.45) leaves the second simdgroup row (sgr = 1) with nothing to multiply: two of the four simdgroups only decode and wait at the barriers. For blk_len <= 32 the four simdgroups instead take one 16-column
# quarter each of the same 32 rows (D[4][2] accumulators, two B fragments per k2 step). Every output element still accumulates the same products in the same order (k stage ascending, k2 ascending), so the
# result is BIT-IDENTICAL to v19d; blocks with more than 32 rows run the v19d code. The A fragments are loaded device-direct by all four simdgroups (4x redundant instead of 2x).
_QUARTER_MMA = """        if (small_blk) {
            for (uint k2 = 0u; k2 < 4u; k2++) {
                simdgroup_half8x8 qb0;
                simdgroup_half8x8 qb1;
                const threadgroup half* qrow = &wblk[k2 * 8u * %(ws)du + sgid * 16u];
                simdgroup_load(qb0, qrow, %(ws)du);
                simdgroup_load(qb1, qrow + 8u, %(ws)du);
%(rows)s            }
        } else """


def _quarter_rows() -> str:
    out = []
    for r in range(4):
        out.append(
            "                if (rl > %du) {\n"
            "                    simdgroup_half8x8 qa;\n"
            "                    simdgroup_load(qa, xrow0 + (ulong)(%du) * in_features + ks * 32u + k2 * 8u, in_features);\n"
            "                    simdgroup_multiply_accumulate(D[%d][0], qa, qb0, D[%d][0]);\n"
            "                    simdgroup_multiply_accumulate(D[%d][1], qa, qb1, D[%d][1]);\n"
            "                }\n" % (r, r * 8, r, r, r, r)
        )
    return "".join(out)


_QUARTER_STORE = """    if (small_blk) {
        uint cbq = colb * %(bn)du + sgid * 16u;
        for (uint r = 0u; r < 4u; r++) {
            if (r * 8u >= blk_len) {
                break;
            }
            for (uint cf = 0u; cf < 2u; cf++) {
                simdgroup_store(D[r][cf], &csc[sgid * 64u], 8u);
                simdgroup_barrier(mem_flags::mem_threadgroup);
                for (uint i = lane; i < 64u; i += 32u) {
                    uint rr = i >> 3u;
                    uint cc = i & 7u;
                    uint gr = r * 8u + rr;
                    if (gr < blk_len) {
                        out[(ulong)(row0 + gr) * out_e + cbq + cf * 8u + cc] = half(csc[sgid * 64u + i]);
                    }
                }
                simdgroup_barrier(mem_flags::mem_threadgroup);
            }
        }
    } else {
"""


def _mm_seg_quarter(src: str) -> str:
    """v19d source -> v23 (see the comment above)."""
    src = _mm_seg_guarded(src)
    a0 = "    uint tn0 = tn_base + e * tiles_per_e + colb * 4u;\n"
    if a0 not in src:
        raise ValueError("_mm_seg_quarter: tn0 anchor not found")
    src = src.replace(a0, a0 + "    bool small_blk = blk_len <= 32u;                   // quarter mapping: 4 simdgroups x 16 columns over the same <= 32 rows\n    uint rl = (blk_len + 7u) >> 3u;                    // live 8-row fragments of a short block\n", 1)
    a1 = "    const device half* xrow = xh + (ulong)(row0 + sgr * 32u) * in_features;\n"
    if a1 not in src:
        raise ValueError("_mm_seg_quarter: xrow anchor not found")
    src = src.replace(a1, a1 + "    const device half* xrow0 = xh + (ulong)row0 * in_features;\n", 1)
    a2 = "    const device half* xrow0 = xh + (ulong)row0 * in_features;\n"
    d_init = (
        "    simdgroup_float8x8 D[4][2];\n"
        "    for (uint r = 0u; r < 4u; r++) {\n"
        "        for (uint c = 0u; c < 2u; c++) {\n"
        "            D[r][c] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);\n"
        "        }\n"
        "    }\n"
    )
    src = src.replace(a2, a2 + d_init, 1)
    if _MMA_GUARDED not in src:
        raise ValueError("_mm_seg_quarter: guarded mma block not found")
    q = _QUARTER_MMA % {"ws": _MM_WS, "rows": _quarter_rows()}
    src = src.replace(_MMA_GUARDED, q + "{\n" + _MMA_GUARDED + "        }\n", 1)
    st = "    // store: fp32 frags -> tg scratch -> half device rows within the segment\n"
    if st not in src:
        raise ValueError("_mm_seg_quarter: store anchor not found")
    head, tail = src.split(st, 1)
    return head + (_QUARTER_STORE % {"bn": _MM_BN}) + st + tail.rstrip("\n") + "\n    }\n"



# v24 (EXL3_MM_SEG=v24, default OFF): v23 plus the A rows of a short block staged ONCE per stage into threadgroup memory (one cooperative 16-byte copy per thread: 32 rows x 32 k halves = 2 KB) instead of every
# simdgroup loading its A fragments device-direct (four simdgroups x 4 k2 steps x up to 4 row fragments = 8 device cache lines touched per fragment for 16 useful bytes). Same values, same MMA order: bit-identical to v19d.
_ASTAGE_COPY = """        if (small_blk) {
            uint aq = tid & 3u;
            uint ar = tid >> 2u;
            const device half4* asrc = (const device half4*)(xrow0 + (ulong)ar * in_features + ks * 32u + aq * 8u);
            ablk4[ar * 10u + aq * 2u] = asrc[0];
            ablk4[ar * 10u + aq * 2u + 1u] = asrc[1];
        }
"""


def _mm_seg_quarter_a(src: str) -> str:
    """v19d source -> v24."""
    import re

    src = _mm_seg_quarter(src)
    a0 = "    threadgroup float csc[4u * 64u];\n"
    if a0 not in src:
        raise ValueError("_mm_seg_quarter_a: csc anchor not found")
    src = src.replace(a0, a0 + "    threadgroup half4 ablk4[32u * 10u];                // short-block A rows: 32 rows x (32 k + 8 pad) halves\n    threadgroup const half* ablk = (threadgroup const half*)ablk4;\n", 1)
    b0 = "        threadgroup_barrier(mem_flags::mem_threadgroup);\n        if (small_blk) {\n            for (uint k2 = 0u; k2 < 4u; k2++) {\n                simdgroup_half8x8 qb0;"
    if b0 not in src:
        raise ValueError("_mm_seg_quarter_a: barrier anchor not found")
    src = src.replace(b0, _ASTAGE_COPY + b0, 1)
    n_before = src.count("simdgroup_load(qa, xrow0")
    src = re.sub(r"simdgroup_load\(qa, xrow0 \+ \(ulong\)\((\d+)u\) \* in_features \+ ks \* 32u \+ k2 \* 8u, in_features\);",
                 lambda m: "simdgroup_load(qa, ablk + %su * 40u + k2 * 8u, 40u);" % m.group(1), src)
    if n_before != 4 or "simdgroup_load(qa, xrow0" in src:
        raise ValueError("_mm_seg_quarter_a: expected 4 A loads to rewrite, found %d" % n_before)
    return src



# v25 (EXL3_MM_SEG=v25, default OFF): v19d with the trellis-word loads PIPELINED across the MMA phase. Ablating the loads (EXL3_MM_ABL=notload: words are a lane constant) takes the 1826-row layer from 58.5 to 45.1 ms
# and the MMA phase is long enough to hide them: the 32 words each thread needs for the NEXT 32-deep stage are issued after this stage's decode (before the second barrier), so they are in flight while the
# simdgroups run their MMAs; the decode of the next stage then reads registers. Same words, same decode, same MMA order: bit-identical to v19d. Cost: 32 more registers per thread.
_PF_HEAD_OLD = """    uint stages = in_tiles >> 1u;             // in_tiles is even (>=32)
    for (uint ks = 0u; ks < stages; ks++) {
        threadgroup_barrier(mem_flags::mem_threadgroup);
        for (uint it2 = 0u; it2 < 2u; it2++) {
            uint tk = ks * 2u + it2;
            for (uint lt = 0u; lt < 4u; lt++) {
                const device uint* words =
                    trellis + ((ulong)tk * src_tiles + tn0 + lt) * PACKED_U32;
                for (uint j = 0u; j < 2u; j++) {
                    ulong merged =
                        ((ulong)words[i0_[j]] << 32) | (ulong)words[i1_[j]];
"""
_PF_LOAD = """%(ind)sfor (uint it2 = 0u; it2 < 2u; it2++) {
%(ind)s    for (uint lt = 0u; lt < 4u; lt++) {
%(ind)s        const device uint* pw =
%(ind)s            trellis + ((ulong)((%(ks)s) * 2u + it2) * src_tiles + tn0 + lt) * PACKED_U32;
%(ind)s        for (uint j = 0u; j < 2u; j++) {
%(ind)s            wl0[(it2 * 4u + lt) * 2u + j] = pw[i0_[j]];
%(ind)s            wl1[(it2 * 4u + lt) * 2u + j] = pw[i1_[j]];
%(ind)s        }
%(ind)s    }
%(ind)s}
"""
_PF_HEAD_NEW = (
    "    uint wl0[16];\n    uint wl1[16];\n"
    "    uint stages = in_tiles >> 1u;             // in_tiles is even (>=32)\n"
    + _PF_LOAD % {"ind": "    ", "ks": "0u"}
    + """    for (uint ks = 0u; ks < stages; ks++) {
        threadgroup_barrier(mem_flags::mem_threadgroup);
        for (uint it2 = 0u; it2 < 2u; it2++) {
            for (uint lt = 0u; lt < 4u; lt++) {
                for (uint j = 0u; j < 2u; j++) {
                    uint wi = (it2 * 4u + lt) * 2u + j;
                    ulong merged = ((ulong)wl0[wi] << 32) | (ulong)wl1[wi];
"""
)
_PF_TAIL_OLD = """                        half(dq_val);
                }
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
"""
_PF_TAIL_NEW = (
    """                        half(dq_val);
                }
            }
        }
        if (ks + 1u < stages) {
"""
    + _PF_LOAD % {"ind": "            ", "ks": "ks + 1u"}
    + """        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
"""
)


def _mm_seg_prefetch(src: str) -> str:
    """v19c source -> the pipelined-load form (apply ``_mm_seg_guarded`` afterwards for v25)."""
    if src.count(_PF_HEAD_OLD) != 1 or src.count(_PF_TAIL_OLD) != 1:
        raise ValueError("_mm_seg_prefetch: decode loop anchors not found")
    return src.replace(_PF_HEAD_OLD, _PF_HEAD_NEW, 1).replace(_PF_TAIL_OLD, _PF_TAIL_NEW, 1)



# v26 (EXL3_MM_SEG=v26, default OFF; BENCH ONLY until the loaders and every other trellis reader learn the layout): the trellis in SLAB-major order. The stock layout is (in_tiles, src_tiles, P): a threadgroup that
# owns four consecutive output tiles reads 4 x P words (384 B) per k tile and then jumps src_tiles x P words (megabytes) to the next k tile, so each of its 160 stages is a fresh DRAM page. Slab-major is
# (src_tiles / 4, in_tiles, 4, P): the whole K slab of a four-tile column group is contiguous (123 KB), read front to back. Same words, same decode, same MMA order: bit-identical to v19d.
_SLAB_OLD = """                const device uint* words =
                    trellis + ((ulong)tk * src_tiles + tn0 + lt) * PACKED_U32;
"""
_SLAB_NEW = """                const device uint* words =
                    trellis + (((ulong)(tn0 >> 2u) * in_tiles + tk) * 4u + lt) * PACKED_U32;
"""


def _mm_seg_slab(src: str) -> str:
    if src.count(_SLAB_OLD) != 1:
        raise ValueError("_mm_seg_slab: trellis address anchor not found")
    return src.replace(_SLAB_OLD, _SLAB_NEW, 1)


def slab_repack_np(trellis, in_tiles: int):
    """(in_tiles, src_tiles, P) -> (src_tiles / 4, in_tiles, 4, P), C-contiguous (numpy in, numpy out)."""
    import numpy as np

    t = np.asarray(trellis)
    it, st, p = t.shape
    assert it == in_tiles and st % 4 == 0, (t.shape, in_tiles)
    return np.ascontiguousarray(t.reshape(it, st // 4, 4, p).transpose(1, 0, 2, 3))



# v27 (EXL3_MM_SEG=v27, default OFF): 64-deep k stages (4 in-tiles per stage instead of 2): half the barrier pairs and loop iterations per K, twice the decode and MMA work between barriers. Needs in_tiles % 4 == 0
# (DSv4.1: 320 and 72). threadgroup memory 9.2 KB + 1 KB scratch. Bit-identical to v19d (same products, same order).
def _mm_seg_deep(src: str, tiles: int = 4) -> str:
    """v19d-guarded source -> ``tiles``-in-tile (16 k each) stages: 4 = v27 (64 deep), 8 = v29 (128 deep, 18.4 KB of threadgroup memory). ``tiles`` must divide the in-tile count of every projection (gcd(320, 72) = 8)."""
    if tiles not in (4, 8):
        raise ValueError("tiles must be 4 or 8")
    pairs = [
        ("    threadgroup half wblk[32u * 72u];   // 2 in-tiles x 4 out-tiles", "    threadgroup half wblk[%du * 72u];   // %d in-tiles x 4 out-tiles" % (16 * tiles, tiles)),
        ("    uint stages = in_tiles >> 1u;             // in_tiles is even (>=32)", "    uint stages = in_tiles / %du;              // in_tiles %% %d == 0" % (tiles, tiles)),
        ("        for (uint it2 = 0u; it2 < 2u; it2++) {\n            uint tk = ks * 2u + it2;", "        for (uint it2 = 0u; it2 < %du; it2++) {\n            uint tk = ks * %du + it2;" % (tiles, tiles)),
    ]
    for old, new in pairs:
        if src.count(old) != 1:
            raise ValueError("_mm_seg_deep: anchor not found: " + old[:60])
        src = src.replace(old, new, 1)
    n_k2 = src.count("k2 < 4u")
    n_ks = src.count("ks * 32u")
    if n_k2 < 2 or n_ks < 2:
        raise ValueError("_mm_seg_deep: MMA loop anchors not found")
    return src.replace("k2 < 4u", "k2 < %du" % (2 * tiles)).replace("ks * 32u", "ks * %du" % (16 * tiles))


# v28 (EXL3_MM_SEG=v28, default OFF): ping-pong weight tile, ONE barrier per stage. Stage s+1 is decoded into the other half of wblk while stage s is multiplied; the single barrier at the end of a stage
# both publishes the decoded tile and retires the reads of the buffer the NEXT decode overwrites. The decode (loads + ALU + threadgroup stores) and the MMA chain are independent instruction streams in one
# basic block, so the compiler may interleave them; no extra registers (v25 spent 32 on a register prefetch and lost on occupancy). Bit-identical to v19d. threadgroup memory 9.2 KB + 1 KB.
_PP_DEC_A = "        for (uint it2 = 0u; it2 < 2u; it2++) {\n            uint tk = ks * 2u + it2;"
_PP_HEAD_OLD = "    uint stages = in_tiles >> 1u;             // in_tiles is even (>=32)\n    for (uint ks = 0u; ks < stages; ks++) {\n        threadgroup_barrier(mem_flags::mem_threadgroup);\n"
_PP_SPLIT = "        threadgroup_barrier(mem_flags::mem_threadgroup);\n        if (rlive == 4u) {"


def _mm_seg_pingpong(src: str) -> str:
    """v19d-guarded source -> ping-pong wblk, one barrier per stage."""
    wb_old = "    threadgroup half wblk[32u * 72u];   // 2 in-tiles x 4 out-tiles"
    if wb_old not in src or src.count(_PP_HEAD_OLD) != 1 or src.count(_PP_SPLIT) != 1:
        raise ValueError("_mm_seg_pingpong: anchors not found")
    src = src.replace(wb_old, "    threadgroup half wblk[2u * 32u * 72u];   // ping-pong: 2 x (2 in-tiles x 4 out-tiles)", 1)
    head, rest = src.split(_PP_HEAD_OLD, 1)
    dec_and_mma = rest
    dec, mma_tail = dec_and_mma.split(_PP_SPLIT, 1)
    # dec = the decode loops (from "for it2" to the end of the decode block), mma_tail = the MMA chain + closing of the stage loop + epilogue
    if _PP_DEC_A not in dec:
        raise ValueError("_mm_seg_pingpong: decode anchor not found")
    dec_new = dec.replace("uint tk = ks * 2u + it2;", "uint tk = dks * 2u + it2;").replace("wblk[(it2 * 16u + 2u * rp + j) * 72u + lt * 16u + dcol]", "wblk[wbuf * 2304u + (it2 * 16u + 2u * rp + j) * 72u + lt * 16u + dcol]")
    if dec_new.count("wbuf * 2304u") != 1 or "dks * 2u" not in dec_new:
        raise ValueError("_mm_seg_pingpong: decode rewrite failed")
    mma_head = "        if (rlive == 4u) {"
    mma_all = mma_head + mma_tail
    n_w = mma_all.count("&wblk[k2 * 8u * 72u + sgc * 32u]")
    if n_w != 5:
        raise ValueError("_mm_seg_pingpong: expected 5 wrow bases in the MMA chain, found %d" % n_w)
    mma_new = mma_all.replace("&wblk[k2 * 8u * 72u + sgc * 32u]", "&wblk[cbuf * 2304u + k2 * 8u * 72u + sgc * 32u]")
    # the MMA chain ends with the stage-loop closing brace followed by the epilogue: insert the barrier before that brace
    close = "\n    }\n\n    // store: fp32 frags -> tg scratch -> half device rows within the segment"
    if mma_new.count(close) != 1:
        raise ValueError("_mm_seg_pingpong: stage loop end anchor not found")
    mma_new = mma_new.replace(close, "\n        threadgroup_barrier(mem_flags::mem_threadgroup);\n    }\n\n    // store: fp32 frags -> tg scratch -> half device rows within the segment", 1)
    pro = (
        "    uint stages = in_tiles >> 1u;             // in_tiles is even (>=32)\n"
        "    {\n        const uint ks = 0u;\n        const uint dks = 0u;\n        const uint wbuf = 0u;\n" + dec_new + "    }\n"
        "    threadgroup_barrier(mem_flags::mem_threadgroup);\n"
        "    for (uint ks = 0u; ks < stages; ks++) {\n"
        "        const uint cbuf = ks & 1u;\n"
        "        if (ks + 1u < stages) {\n            const uint dks = ks + 1u;\n            const uint wbuf = (ks + 1u) & 1u;\n" + dec_new + "        }\n"
    )
    return head + pro + mma_new



# v30 / v31 (EXL3_MM_SEG=v30: v19d + shuffle decode; v31: v27 + shuffle decode; default OFF): the trellis words of a 16x16 tile (PACKED_U32 = k * 8 <= 32 words, 96 B at k = 3) are loaded ONCE per simdgroup, one word per lane,
# and every lane gets the two words its codeword straddles with simd_shuffle instead of two device loads: 1 load + 4 shuffles per tile per thread instead of 4 loads, i.e. 4x fewer load instructions (the
# trellis loads are 13 ms of the 58.5 ms layer in the notload ablation). Same words, same decode, same MMA order: bit-identical.
_SHUF_OLD = """                for (uint j = 0u; j < 2u; j++) {
                    ulong merged =
                        ((ulong)words[i0_[j]] << 32) | (ulong)words[i1_[j]];
"""
_SHUF_NEW = """                const uint wreg = (lane < PACKED_U32) ? words[lane] : 0u;
                for (uint j = 0u; j < 2u; j++) {
                    ulong merged =
                        ((ulong)simd_shuffle(wreg, (ushort)i0_[j]) << 32) | (ulong)simd_shuffle(wreg, (ushort)i1_[j]);
"""


def _mm_seg_shuffle(src: str) -> str:
    if src.count(_SHUF_OLD) != 1:
        raise ValueError("_mm_seg_shuffle: decode anchor not found")
    return src.replace(_SHUF_OLD, _SHUF_NEW, 1)


def _ablate(src: str) -> str:
    """EXL3_MM_ABL=noa,notload (DIAGNOSTIC, numbers are garbage, TIME is the point): noa = the A fragments are a constant instead of device loads; notload = the trellis words are a lane constant instead of device loads."""
    abl = os.environ.get("EXL3_MM_ABL", "")
    if not abl:
        return src
    import re

    if "noa" in abl:
        src = re.sub(r"simdgroup_load\(\s*(qa|a|af\[k2\]),\s*xrow0?[^;]*?in_features\);", lambda m: "%s = make_filled_simdgroup_matrix<half, 8, 8>(half(1.0));" % m.group(1), src)
    if "notload" in abl:
        src = re.sub(r"ulong merged =\s*\(\(ulong\)words\[i0_\[j\]\] << 32\) \| \(ulong\)words\[i1_\[j\]\];", "ulong merged = (ulong)lane * 2654435761ul + (ulong)j;", src)
    return src


def decode_bs(decode: str) -> str:
    """Strip ``//`` comments (line splicing runs BEFORE comment removal in
    the preprocessor) and drop blank lines; used for code inlined into
    deeply-indented kernel loops."""
    lines = []
    for line in decode.rstrip().splitlines():
        code = line.split("//", 1)[0].rstrip()
        if code.strip():
            lines.append(code)
    return "\n".join(lines)


def inner_mm_seg_mlx(
    xh_sorted: mx.array,  # (>= n_rows + 64, in) fp16, rows sorted by expert
    trellis_u16: mx.array,  # stacked (in_tiles, src_tiles, P)
    k: int,
    cb: CodebookMode | int,
    blk_tab: mx.array,  # (3, nb_max) u32: [expert, row0, len] per block
    nb_real: mx.array,  # (1,) u32 device scalar: live block count
    *,
    n_rows: int,
    tn_base: int,
    tiles_per_e: int,
    out_e: int,
) -> mx.array:
    """Segmented trellis GEMM: one launch over all experts' sorted row blocks.

    ``xh_sorted`` must be padded to at least ``n_rows + 64`` rows (the kernel
    loads A fragments device-direct; the pad keeps ragged tail blocks in
    bounds — pad values are multiplied into discarded output rows).
    """
    cb = CodebookMode(cb)
    if _MM_SEG_VERSION == "v26":                       # slab-major trellis: (src_tiles / 4, in_tiles, 4, P)
        _g, in_tiles, _four, _ = trellis_u16.shape
        src_tiles = _g * 4
    else:
        in_tiles, src_tiles, _ = trellis_u16.shape
    nb_max = int(blk_tab.shape[1])
    wide = _MM_SEG_VERSION == "v19f"
    bn = _MM_BN_WIDE if wide else _MM_BN
    if out_e % bn != 0:
        raise ValueError(f"out_e {out_e} not a multiple of {bn}")
    if in_tiles % 2 != 0:
        raise ValueError("in_tiles must be even")
    if int(xh_sorted.shape[0]) < n_rows + _MM_BM:
        raise ValueError("xh_sorted must be padded by one block")
    key = (k, int(cb), _MM_SEG_VERSION)
    kernel = _mm_seg_kernels.get(key)
    if kernel is None:
        if wide:
            src = _mm_seg_source_wide(k, cb)
        else:
            src = _mm_seg_source(k, cb)
            if _MM_SEG_VERSION in ("v19d", "v19e"):
                src = _mm_seg_hoisted(src) if _MM_SEG_VERSION == "v19e" else _mm_seg_guarded(src)
            elif _MM_SEG_VERSION == "v23":
                src = _mm_seg_quarter(src)
            elif _MM_SEG_VERSION == "v24":
                src = _mm_seg_quarter_a(src)
            elif _MM_SEG_VERSION == "v25":
                src = _mm_seg_guarded(_mm_seg_prefetch(src))
            elif _MM_SEG_VERSION == "v26":
                src = _mm_seg_guarded(_mm_seg_slab(src))
            elif _MM_SEG_VERSION == "v27":
                src = _mm_seg_deep(_mm_seg_guarded(src))
            elif _MM_SEG_VERSION == "v28":
                src = _mm_seg_pingpong(_mm_seg_guarded(src))
            elif _MM_SEG_VERSION == "v29":
                src = _mm_seg_deep(_mm_seg_guarded(src), 8)
            elif _MM_SEG_VERSION == "v30":
                src = _mm_seg_shuffle(_mm_seg_guarded(src))
            elif _MM_SEG_VERSION == "v31":
                src = _mm_seg_shuffle(_mm_seg_deep(_mm_seg_guarded(src)))
            elif _MM_SEG_VERSION != "v19c":
                raise ValueError(
                    f"EXL3_MM_SEG={_MM_SEG_VERSION!r} is not one of v19c/v19d/v19e/v19f/v23/v24/v25/v26/v27/v28/v29/v30/v31"
                )
        src = _ablate(src)
        kernel = _mm_seg_kernels[key] = mx.fast.metal_kernel(
            name=f"exl3_mm_seg_k{k}_cb{int(cb)}_{_MM_SEG_VERSION}",
            input_names=["xh", "trellis", "inv_perm", "blk_tab", "nbr", "dims"],
            output_names=["out"],
            source=src,
            header="#include <metal_simdgroup_matrix>\n#include <metal_stdlib>\nusing namespace metal;\n",
        )
    dims = mx.array(
        [in_tiles, tiles_per_e, src_tiles, tn_base, out_e, nb_max], dtype=mx.uint32
    )
    out = kernel(
        inputs=[
            xh_sorted.reshape(-1),
            trellis_u16.reshape(-1).view(mx.uint32),
            _inv_perm_u32(),
            blk_tab.reshape(-1),
            nb_real,
            dims,
        ],
        template=[("T", mx.float16)],
        grid=((out_e // bn) * _GEM_THREADS, nb_max, 1),
        threadgroup=(_GEM_THREADS, 1, 1),
        output_shapes=[(n_rows, out_e)],
        output_dtypes=[mx.float16],
    )[0]
    return out
