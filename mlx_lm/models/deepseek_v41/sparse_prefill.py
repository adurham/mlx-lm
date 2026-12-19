# LOCAL ADDITION. Fused PREFILL sparse attention for DSv4.1 (DSV41_SPARSE_PREFILL_KERNEL, default OFF).
"""Two Metal kernels for the sparse attention of a multi-row (prefill) forward: ``logits`` and ``pv``.

The tiled MLX path (``sparse_attention.sparse_attn``) gathers every query row's <= 640 key rows into a [rows, 640, 512] bf16 tensor (1.2 GB per layer at 1826 rows), runs a batched
bf16 GEMM on it for the logits (M = 32 heads per batch element: half-empty MMA tiles), ~8 small elementwise kernels for the masked online softmax and a second batched GEMM for P.V:
25 ms per layer at 1826 rows on an M4 Max. Here the same math is two kernels that gather straight from the two K/V sources (window rows / compressed pool, by the index) into threadgroup
memory and feed ``simdgroup_matrix`` MMAs:

* ``logits`` -- one threadgroup per (query row, KC keys): for 512 / DC dim chunks stages the chunk's KC key rows and the row's heads x DC q slice in threadgroup memory and accumulates
  ``q_h . k_j`` for all heads x KC keys with 8x8x8 MMAs (fp32 accumulators), then writes ``bf16(dot) * scale`` (masked columns -inf) to an fp32 ``[rows, heads, K]`` buffer.
* ``pv`` -- one threadgroup per (query row, SW output dims): per head the max / sum of the softmax over the K logits (sink folded in), then per chunk of KCB keys ``p = bf16(exp(logit - m))``
  is built in threadgroup memory and ``acc += P . V`` runs on MMAs against the staged KCB x SW slice of the same gathered rows (K = V: one shared latent per position);
  ``out = bf16(bf16(acc) / l)``.

Exactness. Every rounding point of the tiled path is kept: the QK GEMM's bf16 output, the fp32 ``* scale``, the fp32 max / exp / sum with the sink, the bf16 cast of ``p``, the PV GEMM's bf16
output and the fp32 division. Only the ORDER of the fp32 sums inside the dot products / softmax sum differs (~1e-7 relative: a bf16 rounding flips with probability ~1e-5 per value;
``tests/test_dsv41_sparse_prefill.py`` and ``depth/sparse_prefill_bench.py`` pin the agreement).

Scope: batch 1, bf16 q / kv / kv2, head_dim 512, 8 <= heads <= 32 and a multiple of 8, any K, a prefill-sized row count; anything else keeps the tiled path.

Tuning knobs (``configure``; bench / experiments only -- the defaults are the production shape): per kernel the keys per stage / dims per stage, ``abl`` ("nogather": stage zeros instead of
gathering, "nommas": skip the matrix multiplies; both change the output and exist to attribute time), ``pf`` (register prefetch of the next stage's rows across the MMA loop).
"""

from __future__ import annotations

import mlx.core as mx

_D = 512
_ROWS = 256                   # query rows per launch pair: the fp32 logits buffer [_ROWS, heads, K] stays small enough for the system-level cache

# kernel configurations: logits (kc keys per threadgroup, dc dims per stage), pv (kcb keys per stage, sw output dims per threadgroup)
# Studio sweep (M4 Max, 1826 rows, 245.6K pool, K = 640): logits 5.6 -> 3.9 ms (32-key x 32-dim stages), pv 9.5 -> 4.9 ms (32-key stages, 8 simdgroups): fewer threadgroup bytes per group = more groups resident per core.
_DEF_A = dict(kc=32, dc=32, abl="", pf=0, sgn=4)
_DEF_B = dict(kcb=32, sw=128, abl="", pf=0, sgn=8)
_CFG_A = dict(_DEF_A)
_CFG_B = dict(_DEF_B)

_HEADER = "#include <metal_simdgroup_matrix>\n#include <metal_stdlib>\nusing namespace metal;\n"

_KERNELS: dict = {}


def configure(logits: dict | None = None, pv: dict | None = None, rows: int | None = None) -> None:
    global _ROWS
    if logits is not None:
        _CFG_A.clear()
        _CFG_A.update(_DEF_A)
        _CFG_A.update(logits)
    if pv is not None:
        _CFG_B.clear()
        _CFG_B.update(_DEF_B)
        _CFG_B.update(pv)
    if rows is not None:
        _ROWS = int(rows)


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


def _logits_source(h: int, k: int, kc: int, dc: int, abl: str, pf: int, sgn: int) -> str:
    nch = (k + kc - 1) // kc
    gather = "false" if "nogather" in abl else "true"
    mmas = "false" if "nommas" in abl else "true"
    return f"""
    constexpr uint H = {h};
    constexpr uint HB = H / 8;
    constexpr uint K = {k};
    constexpr uint KC = {kc};
    constexpr uint NCH = {nch};
    constexpr uint DC = {dc};
    constexpr uint NDC = {_D // dc};
    constexpr uint PARTS = DC / 8;
    constexpr uint KK = DC / 8;
    constexpr uint LD = DC + 8;
    constexpr uint SGN = {sgn};
    constexpr uint TPG = 32 * SGN;
    constexpr uint KBS = KC / (8 * SGN);
    constexpr bool DO_GATHER = {gather};
    constexpr bool DO_MMA = {mmas};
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
    for (uint j = t; j < KC; j += TPG) {{
        const uint key = chunk * KC + j;
        ridx[j] = key < K ? idx[i * K + key] : -1;
    }}
    threadgroup_barrier(mem_flags::mem_threadgroup);
    simdgroup_matrix<float, 8, 8> C[HB][KBS];
    #pragma clang loop unroll(full)
    for (uint hb = 0; hb < HB; hb++) {{
        #pragma clang loop unroll(full)
        for (uint kb = 0; kb < KBS; kb++) C[hb][kb] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    }}
    for (uint dc = 0; dc < NDC; dc++) {{
        for (uint e = t; e < KC * PARTS; e += TPG) {{
            const uint key = e / PARTS;
            const uint part = e % PARTS;
            const int r = ridx[key];
            uint4 w = uint4(0u);
            if (DO_GATHER && r >= 0) {{
                const device bfloat16_t* kr = (r < split) ? (kv + (ulong)r * 512) : (kv2 + (ulong)min(r - split, n2 - 1) * 512);
                w = *((const device uint4*)(kr + dc * DC + part * 8));
            }}
            *((threadgroup uint4*)(ks + key * LD + part * 8)) = w;
        }}
        for (uint e = t; e < H * PARTS; e += TPG) {{
            const uint hh = e / PARTS;
            const uint part = e % PARTS;
            *((threadgroup uint4*)(qs + hh * LD + part * 8)) = *((const device uint4*)(q + ((ulong)i * H + hh) * 512 + dc * DC + part * 8));
        }}
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (DO_MMA) {{
            #pragma clang loop unroll(full)
            for (uint kk = 0; kk < KK; kk++) {{
                simdgroup_matrix<bfloat16_t, 8, 8> A[HB];
                simdgroup_matrix<bfloat16_t, 8, 8> B[KBS];
                #pragma clang loop unroll(full)
                for (uint hb = 0; hb < HB; hb++) simdgroup_load(A[hb], qs + hb * 8 * LD + kk * 8, LD);
                #pragma clang loop unroll(full)
                for (uint kb = 0; kb < KBS; kb++) simdgroup_load(B[kb], ks + ((KBS * sg + kb) * 8) * LD + kk * 8, LD, ulong2(0, 0), true);
                #pragma clang loop unroll(full)
                for (uint hb = 0; hb < HB; hb++) {{
                    #pragma clang loop unroll(full)
                    for (uint kb = 0; kb < KBS; kb++) simdgroup_multiply_accumulate(C[hb][kb], A[hb], B[kb], C[hb][kb]);
                }}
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
        for (uint kb = 0; kb < KBS; kb++) {{
            auto e = C[hb][kb].thread_elements();
            const uint head = hb * 8 + fm;
            #pragma clang loop unroll(full)
            for (uint x = 0; x < 2; x++) {{
                const uint kl = (KBS * sg + kb) * 8 + fn + x;
                const uint key = chunk * KC + kl;
                if (key < K) {{
                    lg[((ulong)i * H + head) * K + key] = (ridx[kl] >= 0) ? float(bfloat16_t(e[x])) * scl : NEG_INF;
                }}
            }}
        }}
    }}
    """


def _pv_source(h: int, k: int, kcb: int, sw: int, abl: str, pf: int, sgn: int) -> str:
    nch = (k + kcb - 1) // kcb
    gather = "false" if "nogather" in abl else "true"
    mmas = "false" if "nommas" in abl else "true"
    return f"""
    constexpr uint H = {h};
    constexpr uint HB = H / 8;
    constexpr uint K = {k};
    constexpr uint KCB = {kcb};
    constexpr uint NCH = {nch};
    constexpr uint SW = {sw};
    constexpr uint NSLAB = {_D // sw};
    constexpr uint PARTS = SW / 8;
    constexpr uint SGN = {sgn};
    constexpr uint TPG = 32 * SGN;
    constexpr uint DBS = SW / (8 * SGN);
    constexpr uint LD = SW + 8;
    constexpr uint PLD = KCB + 8;
    constexpr bool DO_GATHER = {gather};
    constexpr bool DO_MMA = {mmas};
    threadgroup bfloat16_t vs[KCB * LD];
    threadgroup bfloat16_t ps[H * PLD];
    threadgroup float mh[H];
    threadgroup float lh[H];
    threadgroup int ridx[{nch * kcb}];
    const uint tg = threadgroup_position_in_grid.x;
    const uint i = tg / NSLAB;
    const uint slab = tg % NSLAB;
    const uint sg = simdgroup_index_in_threadgroup;
    const uint lane = thread_index_in_simdgroup;
    const uint t = thread_position_in_threadgroup.x;
    const int split = int(splitv[0]);
    const int n2 = int(splitv[1]);
    const float NEG_INF = as_type<float>(0xFF800000u);
    for (uint j = t; j < NCH * KCB; j += TPG) ridx[j] = j < K ? idx[i * K + j] : -1;
    // softmax statistics: each simdgroup owns H / 4 heads
    for (uint hh = sg; hh < H; hh += SGN) {{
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
    simdgroup_matrix<float, 8, 8> C[HB][DBS];
    #pragma clang loop unroll(full)
    for (uint hb = 0; hb < HB; hb++) {{
        #pragma clang loop unroll(full)
        for (uint db = 0; db < DBS; db++) C[hb][db] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    }}
    for (uint c = 0; c < NCH; c++) {{
        for (uint e = t; e < KCB * PARTS; e += TPG) {{
            const uint key = e / PARTS;
            const uint part = e % PARTS;
            const int r = ridx[c * KCB + key];
            uint4 w = uint4(0u);
            if (DO_GATHER && r >= 0) {{
                const device bfloat16_t* vr = (r < split) ? (kv + (ulong)r * 512) : (kv2 + (ulong)min(r - split, n2 - 1) * 512);
                w = *((const device uint4*)(vr + slab * SW + part * 8));
            }}
            *((threadgroup uint4*)(vs + key * LD + part * 8)) = w;
        }}
        for (uint e = t; e < H * KCB; e += TPG) {{
            const uint hh = e / KCB;
            const uint kj = e % KCB;
            const uint key = c * KCB + kj;
            const float v = key < K ? lg[((ulong)i * H + hh) * K + key] : NEG_INF;
            ps[hh * PLD + kj] = bfloat16_t(v == NEG_INF ? 0.0f : metal::precise::exp(v - mh[hh]));
        }}
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (DO_MMA) {{
            #pragma clang loop unroll(full)
            for (uint kk = 0; kk < KCB / 8; kk++) {{
                simdgroup_matrix<bfloat16_t, 8, 8> A[HB];
                simdgroup_matrix<bfloat16_t, 8, 8> B[DBS];
                #pragma clang loop unroll(full)
                for (uint hb = 0; hb < HB; hb++) simdgroup_load(A[hb], ps + hb * 8 * PLD + kk * 8, PLD);
                #pragma clang loop unroll(full)
                for (uint db = 0; db < DBS; db++) simdgroup_load(B[db], vs + (kk * 8) * LD + (DBS * sg + db) * 8, LD);
                #pragma clang loop unroll(full)
                for (uint hb = 0; hb < HB; hb++) {{
                    #pragma clang loop unroll(full)
                    for (uint db = 0; db < DBS; db++) simdgroup_multiply_accumulate(C[hb][db], A[hb], B[db], C[hb][db]);
                }}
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
        for (uint db = 0; db < DBS; db++) {{
            auto e = C[hb][db].thread_elements();
            const uint head = hb * 8 + fm;
            const uint dim = slab * SW + (DBS * sg + db) * 8 + fn;
            const float l = lh[head];
            out[((ulong)i * H + head) * 512 + dim] = bfloat16_t(metal::precise::divide(float(bfloat16_t(e[0])), l));
            out[((ulong)i * H + head) * 512 + dim + 1] = bfloat16_t(metal::precise::divide(float(bfloat16_t(e[1])), l));
        }}
    }}
    """


def _kernels(h: int, k: int):
    a, b = _CFG_A, _CFG_B
    key = (h, k, a["kc"], a["dc"], a["abl"], a["pf"], a["sgn"], b["kcb"], b["sw"], b["abl"], b["pf"], b["sgn"])
    ker = _KERNELS.get(key)
    if ker is None:
        tag = "_".join(str(x) for x in key).replace("-", "m")
        k1 = mx.fast.metal_kernel(
            name=f"dsv41_spf_logits_{tag}", input_names=["q", "kv", "kv2", "idx", "scale", "splitv"], output_names=["lg"],
            source=_logits_source(h, k, a["kc"], a["dc"], a["abl"], a["pf"], a["sgn"]), header=_HEADER, ensure_row_contiguous=False)
        k2 = mx.fast.metal_kernel(
            name=f"dsv41_spf_pv_{tag}", input_names=["lg", "kv", "kv2", "idx", "sink", "splitv"], output_names=["out"],
            source=_pv_source(h, k, b["kcb"], b["sw"], b["abl"], b["pf"], b["sgn"]), header=_HEADER, ensure_row_contiguous=False)
        ker = _KERNELS[key] = (k1, k2)
    return ker


def _prep(q, kv, kv2, split, idx, sink, scale):
    _, m, h, _ = q.shape
    k = int(idx.shape[-1])
    n1 = int(kv.shape[1])
    if kv2 is None:
        kv2_2d, n2, split_i = kv.reshape(n1, _D)[:1], 1, 1 << 30
    else:
        kv2_2d, n2, split_i = kv2.reshape(kv2.shape[1], _D), max(int(kv2.shape[1]), 1), int(split if split is not None else n1)
    return dict(m=m, h=h, k=k, kv_2d=kv.reshape(n1, _D), kv2_2d=kv2_2d, q3=q.reshape(m, h, _D), idx32=idx.reshape(m, k).astype(mx.int32),
                splitv=mx.array([split_i, n2], dtype=mx.int32), scl=mx.array([scale], dtype=mx.float32), sk=sink.astype(mx.float32).reshape(h))


def run_logits(c: dict, r0: int, r1: int) -> mx.array:
    """The fp32 logits [r1 - r0, heads, K] of rows [r0, r1)."""
    k1, _ = _kernels(c["h"], c["k"])
    n = r1 - r0
    nch = (c["k"] + _CFG_A["kc"] - 1) // _CFG_A["kc"]
    (lg,) = k1(inputs=[c["q3"][r0:r1], c["kv_2d"], c["kv2_2d"], c["idx32"][r0:r1], c["scl"], c["splitv"]],
               grid=(n * nch * 32 * _CFG_A["sgn"], 1, 1), threadgroup=(32 * _CFG_A["sgn"], 1, 1), output_shapes=[(n, c["h"], c["k"])], output_dtypes=[mx.float32])
    return lg


def run_pv(c: dict, lg: mx.array, r0: int, r1: int) -> mx.array:
    """The bf16 output [r1 - r0, heads, 512] of rows [r0, r1) from their logits."""
    _, k2 = _kernels(c["h"], c["k"])
    n = r1 - r0
    nslab = _D // _CFG_B["sw"]
    (o,) = k2(inputs=[lg, c["kv_2d"], c["kv2_2d"], c["idx32"][r0:r1], c["sk"], c["splitv"]],
              grid=(n * nslab * 32 * _CFG_B["sgn"], 1, 1), threadgroup=(32 * _CFG_B["sgn"], 1, 1), output_shapes=[(n, c["h"], _D)], output_dtypes=[mx.bfloat16])
    return o


def sparse_attn_prefill(q: mx.array, kv: mx.array, sink: mx.array, idx: mx.array, scale: float,
                        kv2: mx.array | None = None, split: int | None = None, rows: int | None = None) -> mx.array:
    """``sparse_attn`` for a prefill call: q [1, m, h, 512], kv [1, n1, 512], idx [1, m, K] (-1 masked), sink [h] fp32 -> [1, m, h, 512] bf16.

    ``idx`` addresses concat(kv, kv2): rows < ``split`` -> kv, rows >= ``split`` -> kv2[row - split]."""
    rows = rows or _ROWS
    c = _prep(q, kv, kv2, split, idx, sink, scale)
    m, h = c["m"], c["h"]
    outs = []
    for r0 in range(0, m, rows):
        r1 = min(r0 + rows, m)
        outs.append(run_pv(c, run_logits(c, r0, r1), r0, r1))
    out = mx.concatenate(outs, axis=0) if len(outs) > 1 else outs[0]
    return out.reshape(1, m, h, _D)
