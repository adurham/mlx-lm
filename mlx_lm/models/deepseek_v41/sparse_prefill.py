# LOCAL ADDITION. Fused PREFILL sparse attention for DSv4.1 (DSV41_SPARSE_PREFILL_KERNEL, default OFF).
"""Two Metal kernels for the sparse attention of a multi-row (prefill) forward: ``logits`` and ``pv``.

The tiled MLX path (``sparse_attention.sparse_attn``) gathers every query row's <= 640 key rows into a [rows, 640, 512] bf16 tensor (1.2 GB per layer at 1826 rows), runs a batched
bf16 GEMM on it for the logits (M = 32 heads per batch element: half-empty MMA tiles), ~8 small elementwise kernels for the masked online softmax and a second batched GEMM for P.V:
22 ms per layer at 1826 rows on an M4 Max (the FLOP floor is ~7 ms). Here the same math is two kernels that gather straight from the two K/V sources (window rows / compressed pool,
by the index) into threadgroup memory and feed ``simdgroup_matrix`` MMAs:

* ``logits`` -- one threadgroup per (query row, 64 keys): for 4 dim chunks of 128 stages the chunk's 64 key rows and the row's 32 q head slices in threadgroup memory and accumulates
  ``q_h . k_j`` for all 32 heads x 64 keys with 8x8x8 MMAs (fp32 accumulators), then writes ``bf16(dot) * scale`` (masked columns -inf) to an fp32 ``[rows, heads, K]`` buffer.
* ``pv`` -- one threadgroup per (query row, 128 output dims): per head the max / sum of the softmax over the K logits (sink folded in), then per chunk of 64 keys ``p = bf16(exp(logit - m))``
  is built in threadgroup memory and ``acc += P . V`` runs on MMAs against the staged 64 x 128 slice of the same gathered rows (K = V: one shared latent per position);
  ``out = bf16(bf16(acc) / l)``.

Exactness. Every rounding point of the tiled path is kept: the QK GEMM's bf16 output, the fp32 ``* scale``, the fp32 max / exp / sum with the sink, the bf16 cast of ``p``, the PV GEMM's bf16
output and the fp32 division. Only the ORDER of the fp32 sums inside the dot products / softmax sum differs (~1e-7 relative: a bf16 rounding flips with probability ~1e-5 per value;
``tests/test_dsv41_sparse_prefill.py`` and ``depth/sparse_prefill_bench.py`` pin the agreement).

Scope: batch 1, bf16 q / kv / kv2, head_dim 512, 8 <= heads <= 32 and a multiple of 8, any K, a prefill-sized row count; anything else keeps the tiled path.
"""

from __future__ import annotations

import mlx.core as mx

_D = 512
_KC = 64                      # keys per threadgroup / per pv stage
_DC = 128                     # dims per logits stage / per pv output slab
_LD = _DC + 8                 # padded threadgroup row stride (elements)
_PLD = _KC + 8
_ROWS = 256                   # query rows per launch pair: the fp32 logits buffer [_ROWS, heads, K] stays small enough for the system-level cache

_HEADER = "#include <metal_simdgroup_matrix>\n#include <metal_stdlib>\nusing namespace metal;\n"

_KERNELS: dict = {}


def available() -> bool:
    try:
        return bool(mx.metal.is_available())
    except Exception:  # noqa: BLE001
        return False


def supported(q: mx.array, kv: mx.array, kv2: mx.array | None, idx: mx.array) -> bool:
    """Shapes / dtypes the kernels are written for; anything else keeps the tiled MLX path."""
    if not available() or q.ndim != 4 or idx.ndim != 3:
        return False
    b, m, h, d = q.shape
    if b != 1 or d != _D or m < 1 or h % 8 or not 8 <= h <= 32 or idx.shape[-1] < 1:
        return False
    if q.dtype != mx.bfloat16 or kv.dtype != mx.bfloat16 or kv.shape[0] != 1 or kv.shape[-1] != _D:
        return False
    if kv2 is not None and (kv2.dtype != mx.bfloat16 or kv2.shape[0] != 1 or kv2.shape[-1] != _D):
        return False
    return idx.dtype in (mx.int32, mx.int64, mx.uint32) and tuple(idx.shape[:2]) == (1, m)


def _logits_source(h: int, k: int) -> str:
    nch = (k + _KC - 1) // _KC
    return f"""
    constexpr uint H = {h};
    constexpr uint HB = H / 8;
    constexpr uint K = {k};
    constexpr uint KC = {_KC};
    constexpr uint NCH = {nch};
    constexpr uint LD = {_LD};
    threadgroup bfloat16_t ks[KC * LD];
    threadgroup bfloat16_t qs[H * LD];
    threadgroup int ridx[KC];
    const uint tg = threadgroup_position_in_grid.x;
    const uint i = tg / NCH;
    const uint chunk = tg % NCH;
    const uint sg = simdgroup_index_in_threadgroup;
    const uint lane = thread_index_in_simdgroup;
    const uint t = thread_position_in_threadgroup.x;
    const int split = int(splitv[0]);
    const int n2 = int(splitv[1]);
    const float scl = scale[0];
    const float NEG_INF = as_type<float>(0xFF800000u);
    if (t < KC) {{
        const uint key = chunk * KC + t;
        ridx[t] = key < K ? idx[i * K + key] : -1;
    }}
    threadgroup_barrier(mem_flags::mem_threadgroup);
    simdgroup_matrix<float, 8, 8> C[HB][2];
    #pragma clang loop unroll(full)
    for (uint hb = 0; hb < HB; hb++) {{
        C[hb][0] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
        C[hb][1] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    }}
    for (uint dc = 0; dc < 4; dc++) {{
        // stage the chunk's 64 key rows (128 dims each) and the row's H q head slices
        for (uint e = t; e < KC * 16; e += 128) {{
            const uint key = e >> 4;
            const uint part = e & 15;
            const int r = ridx[key];
            uint4 w = uint4(0u);
            if (r >= 0) {{
                const device bfloat16_t* kr = (r < split) ? (kv + (ulong)r * 512) : (kv2 + (ulong)min(r - split, n2 - 1) * 512);
                w = *((const device uint4*)(kr + dc * 128 + part * 8));
            }}
            *((threadgroup uint4*)(ks + key * LD + part * 8)) = w;
        }}
        for (uint e = t; e < H * 16; e += 128) {{
            const uint hh = e >> 4;
            const uint part = e & 15;
            *((threadgroup uint4*)(qs + hh * LD + part * 8)) = *((const device uint4*)(q + ((ulong)i * H + hh) * 512 + dc * 128 + part * 8));
        }}
        threadgroup_barrier(mem_flags::mem_threadgroup);
        #pragma clang loop unroll(full)
        for (uint kk = 0; kk < 16; kk++) {{
            simdgroup_matrix<bfloat16_t, 8, 8> A[HB];
            simdgroup_matrix<bfloat16_t, 8, 8> B[2];
            #pragma clang loop unroll(full)
            for (uint hb = 0; hb < HB; hb++) simdgroup_load(A[hb], qs + hb * 8 * LD + kk * 8, LD);
            simdgroup_load(B[0], ks + ((2 * sg) * 8) * LD + kk * 8, LD, ulong2(0, 0), true);
            simdgroup_load(B[1], ks + ((2 * sg + 1) * 8) * LD + kk * 8, LD, ulong2(0, 0), true);
            #pragma clang loop unroll(full)
            for (uint hb = 0; hb < HB; hb++) {{
                simdgroup_multiply_accumulate(C[hb][0], A[hb], B[0], C[hb][0]);
                simdgroup_multiply_accumulate(C[hb][1], A[hb], B[1], C[hb][1]);
            }}
        }}
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }}
    const ushort qid = lane / 4;
    const ushort fm = (qid & 4) + ((lane / 2) % 4);
    const ushort fn = (qid & 2) * 2 + (lane % 2) * 2;
    #pragma clang loop unroll(full)
    for (uint hb = 0; hb < HB; hb++) {{
        #pragma clang loop unroll(full)
        for (uint kb = 0; kb < 2; kb++) {{
            auto e = C[hb][kb].thread_elements();
            const uint head = hb * 8 + fm;
            #pragma clang loop unroll(full)
            for (uint x = 0; x < 2; x++) {{
                const uint kl = (2 * sg + kb) * 8 + fn + x;
                const uint key = chunk * KC + kl;
                if (key < K) {{
                    lg[((ulong)i * H + head) * K + key] = (ridx[kl] >= 0) ? float(bfloat16_t(e[x])) * scl : NEG_INF;
                }}
            }}
        }}
    }}
    """


def _pv_source(h: int, k: int) -> str:
    nch = (k + _KC - 1) // _KC
    return f"""
    constexpr uint H = {h};
    constexpr uint HB = H / 8;
    constexpr uint K = {k};
    constexpr uint KC = {_KC};
    constexpr uint NCH = {nch};
    constexpr uint LD = {_LD};
    constexpr uint PLD = {_PLD};
    threadgroup bfloat16_t vs[KC * LD];
    threadgroup bfloat16_t ps[H * PLD];
    threadgroup float mh[H];
    threadgroup float lh[H];
    threadgroup int ridx[{nch * _KC}];
    const uint tg = threadgroup_position_in_grid.x;
    const uint i = tg >> 2;
    const uint slab = tg & 3;
    const uint sg = simdgroup_index_in_threadgroup;
    const uint lane = thread_index_in_simdgroup;
    const uint t = thread_position_in_threadgroup.x;
    const int split = int(splitv[0]);
    const int n2 = int(splitv[1]);
    const float NEG_INF = as_type<float>(0xFF800000u);
    for (uint j = t; j < NCH * KC; j += 128) ridx[j] = j < K ? idx[i * K + j] : -1;
    // softmax statistics: each simdgroup owns H / 4 heads
    for (uint hh = sg; hh < H; hh += 4) {{
        const device float* lgr = lg + ((ulong)i * H + hh) * K;
        float mxv = NEG_INF;
        for (uint j = lane; j < K; j += 32) mxv = max(mxv, lgr[j]);
        mxv = simd_max(mxv);
        const float sk = sink[hh];
        const float m = max(mxv, sk);
        float s = 0.0f;
        for (uint j = lane; j < K; j += 32) s += metal::precise::exp(lgr[j] - m);
        s = simd_sum(s);
        if (lane == 0) {{
            mh[hh] = m;
            lh[hh] = metal::precise::exp(sk - m) + s;
        }}
    }}
    threadgroup_barrier(mem_flags::mem_threadgroup);
    simdgroup_matrix<float, 8, 8> C[HB][4];
    #pragma clang loop unroll(full)
    for (uint hb = 0; hb < HB; hb++) {{
        #pragma clang loop unroll(full)
        for (uint db = 0; db < 4; db++) C[hb][db] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    }}
    for (uint c = 0; c < NCH; c++) {{
        for (uint e = t; e < KC * 16; e += 128) {{
            const uint key = e >> 4;
            const uint part = e & 15;
            const int r = ridx[c * KC + key];
            uint4 w = uint4(0u);
            if (r >= 0) {{
                const device bfloat16_t* vr = (r < split) ? (kv + (ulong)r * 512) : (kv2 + (ulong)min(r - split, n2 - 1) * 512);
                w = *((const device uint4*)(vr + slab * 128 + part * 8));
            }}
            *((threadgroup uint4*)(vs + key * LD + part * 8)) = w;
        }}
        for (uint e = t; e < H * KC; e += 128) {{
            const uint hh = e / KC;
            const uint kj = e % KC;
            const uint key = c * KC + kj;
            const float v = key < K ? lg[((ulong)i * H + hh) * K + key] : NEG_INF;
            ps[hh * PLD + kj] = bfloat16_t(v == NEG_INF ? 0.0f : metal::precise::exp(v - mh[hh]));
        }}
        threadgroup_barrier(mem_flags::mem_threadgroup);
        #pragma clang loop unroll(full)
        for (uint kk = 0; kk < 8; kk++) {{
            simdgroup_matrix<bfloat16_t, 8, 8> A[HB];
            simdgroup_matrix<bfloat16_t, 8, 8> B[4];
            #pragma clang loop unroll(full)
            for (uint hb = 0; hb < HB; hb++) simdgroup_load(A[hb], ps + hb * 8 * PLD + kk * 8, PLD);
            #pragma clang loop unroll(full)
            for (uint db = 0; db < 4; db++) simdgroup_load(B[db], vs + (kk * 8) * LD + (4 * sg + db) * 8, LD);
            #pragma clang loop unroll(full)
            for (uint hb = 0; hb < HB; hb++) {{
                #pragma clang loop unroll(full)
                for (uint db = 0; db < 4; db++) simdgroup_multiply_accumulate(C[hb][db], A[hb], B[db], C[hb][db]);
            }}
        }}
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }}
    const ushort qid = lane / 4;
    const ushort fm = (qid & 4) + ((lane / 2) % 4);
    const ushort fn = (qid & 2) * 2 + (lane % 2) * 2;
    #pragma clang loop unroll(full)
    for (uint hb = 0; hb < HB; hb++) {{
        #pragma clang loop unroll(full)
        for (uint db = 0; db < 4; db++) {{
            auto e = C[hb][db].thread_elements();
            const uint head = hb * 8 + fm;
            const uint dim = slab * 128 + (4 * sg + db) * 8 + fn;
            const float l = lh[head];
            out[((ulong)i * H + head) * 512 + dim] = bfloat16_t(metal::precise::divide(float(bfloat16_t(e[0])), l));
            out[((ulong)i * H + head) * 512 + dim + 1] = bfloat16_t(metal::precise::divide(float(bfloat16_t(e[1])), l));
        }}
    }}
    """


def _kernels(h: int, k: int):
    key = (h, k)
    ker = _KERNELS.get(key)
    if ker is None:
        k1 = mx.fast.metal_kernel(
            name=f"dsv41_spf_logits_h{h}_k{k}", input_names=["q", "kv", "kv2", "idx", "scale", "splitv"], output_names=["lg"],
            source=_logits_source(h, k), header=_HEADER, ensure_row_contiguous=False)
        k2 = mx.fast.metal_kernel(
            name=f"dsv41_spf_pv_h{h}_k{k}", input_names=["lg", "kv", "kv2", "idx", "sink", "splitv"], output_names=["out"],
            source=_pv_source(h, k), header=_HEADER, ensure_row_contiguous=False)
        ker = _KERNELS[key] = (k1, k2)
    return ker


def sparse_attn_prefill(q: mx.array, kv: mx.array, sink: mx.array, idx: mx.array, scale: float,
                        kv2: mx.array | None = None, split: int | None = None, rows: int = _ROWS) -> mx.array:
    """``sparse_attn`` for a prefill call: q [1, m, h, 512], kv [1, n1, 512], idx [1, m, K] (-1 masked), sink [h] fp32 -> [1, m, h, 512] bf16.

    ``idx`` addresses concat(kv, kv2): rows < ``split`` -> kv, rows >= ``split`` -> kv2[row - split]."""
    _, m, h, _ = q.shape
    k = int(idx.shape[-1])
    n1 = int(kv.shape[1])
    if kv2 is None:
        kv2_2d, n2, split_i = kv.reshape(n1, _D)[:1], 1, 1 << 30
    else:
        kv2_2d, n2, split_i = kv2.reshape(kv2.shape[1], _D), max(int(kv2.shape[1]), 1), int(split if split is not None else n1)
    k1, k2 = _kernels(h, k)
    kv_2d = kv.reshape(n1, _D)
    q3 = q.reshape(m, h, _D)
    idx32 = idx.reshape(m, k).astype(mx.int32)
    splitv = mx.array([split_i, n2], dtype=mx.int32)
    scl = mx.array([scale], dtype=mx.float32)
    sk = sink.astype(mx.float32).reshape(h)
    nch = (k + _KC - 1) // _KC
    outs = []
    for r0 in range(0, m, rows):
        r1 = min(r0 + rows, m)
        n = r1 - r0
        (lg,) = k1(inputs=[q3[r0:r1], kv_2d, kv2_2d, idx32[r0:r1], scl, splitv],
                   grid=(n * nch * 128, 1, 1), threadgroup=(128, 1, 1), output_shapes=[(n, h, k)], output_dtypes=[mx.float32])
        (o,) = k2(inputs=[lg, kv_2d, kv2_2d, idx32[r0:r1], sk, splitv],
                  grid=(n * 4 * 128, 1, 1), threadgroup=(128, 1, 1), output_shapes=[(n, h, _D)], output_dtypes=[mx.bfloat16])
        outs.append(o)
    out = mx.concatenate(outs, axis=0) if len(outs) > 1 else outs[0]
    return out.reshape(1, m, h, _D)
