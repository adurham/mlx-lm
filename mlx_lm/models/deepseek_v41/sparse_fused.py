# LOCAL ADDITION. Fused decode / verify sparse attention for DSv4.1 (DSV41_SPARSE_FUSED_DECODE).
"""Two Metal kernels for the sparse attention of a decode / verify forward.

The reference path (``sparse_attention.sparse_attn``) gathers both KV sources, selects with ``where``, runs a tiny batched bf16 GEMM for the logits, ~8 small kernels for the
masked online softmax and a second tiny batched GEMM for P.V: about a dozen dependent launches and ~130 us per layer (5.2 ms of a 491K round, measured in situ with the
numerically identical ``dup_sdpa`` variant). Here the same math is two kernels:

* ``logits`` -- one threadgroup per (query row, 32 keys): gathers each key row once from ITS source (window rows or compressed pool, by the index) and writes
  ``bf16(q . k) * scale`` for every head (masked columns -inf).
* ``pv``     -- one threadgroup per (query row, 64 head dims): per head the max / sum of the softmax (sink folded in), ``p = bf16(exp(logit - m))``, then
  ``out = bf16(bf16(sum_j p_j v_j) / l)`` over the keys.

Exactness. Every rounding point of the reference is reproduced: the QK GEMM's bf16 output, the fp32 ``* scale``, the fp32 max / exp / sum with the sink, the bf16 cast of ``p``,
the PV GEMM's bf16 output and the fp32 division. What differs is only the ORDER of the fp32 sums inside the dot products and the softmax sum (~1e-7 relative), which flips a bf16
rounding with probability ~2.5e-5 per value; ``tests/test_dsv41_sparse_fused.py`` pins the agreement.

Scope: batch 1, bf16 q / kv / kv2, head_dim 512, <= 32 heads per rank (production: 32), <= 8 query rows, <= 640 key columns, Metal only; anything else keeps the reference path.
"""

from __future__ import annotations

import mlx.core as mx

_D = 512
_MAX_M = 8
_MAX_H = 32
_HG = 16                       # heads per threadgroup (the p buffer of K keys x 16 heads x bf16 fits the 32 KB threadgroup memory)
_MAX_K = 640
_KC = 32                      # keys per logits threadgroup

_HEADER = "#include <metal_stdlib>\nusing namespace metal;\n"

_KERNELS: dict = {}


def available() -> bool:
    try:
        return bool(mx.metal.is_available())
    except Exception:  # noqa: BLE001
        return False


def supported(q: mx.array, kv: mx.array, kv2: mx.array | None, idx: mx.array) -> bool:
    """Shapes / dtypes the kernels are written for; anything else keeps the reference path."""
    if not available() or q.ndim != 4 or idx.ndim != 3:
        return False
    b, m, h, d = q.shape
    if b != 1 or d != _D or not 1 <= m <= _MAX_M or not 1 <= h <= _MAX_H or not 1 <= idx.shape[-1] <= _MAX_K:
        return False
    if q.dtype != mx.bfloat16 or kv.dtype != mx.bfloat16 or kv.shape[0] != 1 or kv.shape[-1] != _D:
        return False
    if kv2 is not None and (kv2.dtype != mx.bfloat16 or kv2.shape[0] != 1 or kv2.shape[-1] != _D):
        return False
    return idx.dtype in (mx.int32, mx.int64, mx.uint32) and tuple(idx.shape[:2]) == (1, m)


_NOTED: set = set()


def note_unsupported(q: mx.array, kv: mx.array, kv2: mx.array | None, idx: mx.array) -> None:
    """One stderr line per distinct (dtypes, shapes) the fused path rejects, so a silent fall-back to the reference path is visible (runner stderr is surfaced; stdlib logging is not)."""
    import sys
    key = (str(q.dtype), tuple(q.shape), str(kv.dtype), tuple(kv.shape), None if kv2 is None else (str(kv2.dtype), tuple(kv2.shape)), str(idx.dtype), tuple(idx.shape))
    if key in _NOTED:
        return
    _NOTED.add(key)
    print("[DSV41] sparse_fused: UNSUPPORTED (reference path used): q=%s%s kv=%s%s kv2=%s idx=%s%s metal=%s" % (
        q.dtype, tuple(q.shape), kv.dtype, tuple(kv.shape), None if kv2 is None else "%s%s" % (kv2.dtype, tuple(kv2.shape)), idx.dtype, tuple(idx.shape), available()),
        file=sys.stderr, flush=True)


def _logits_source(m: int, h: int, k: int) -> str:
    return f"""
    constexpr uint M = {m};
    constexpr uint H = {h};
    constexpr uint K = {k};
    constexpr uint NCH = (K + {_KC - 1}) / {_KC};
    constexpr uint HG = (H + {_HG - 1}) / {_HG};
    const uint tg = threadgroup_position_in_grid.x;
    const uint sg = simdgroup_index_in_threadgroup;
    const uint lane = thread_index_in_simdgroup;
    const uint hg = tg % HG;
    const uint t2 = tg / HG;
    const uint i = t2 / NCH;
    const uint chunk = t2 % NCH;
    const float scl = scale[0];
    const int split = int(splitv[0]);
    const int n2 = int(splitv[1]);
    const float NEG_INF = as_type<float>(0xFF800000u);
    // all 8 keys' 16-dim lane segments are requested up front (independent 16 B loads), then reused for every head
    uint4 kw[8][2];
    bool kok[8];
    for (uint kk = 0; kk < 8; kk++) {{
        const uint key = chunk * {_KC} + sg * 8 + kk;
        const int r = (key < K) ? idx[i * K + key] : -1;
        kok[kk] = r >= 0;
        if (r >= 0) {{
            const device bfloat16_t* kr = (r < split)
                ? (kv + (ulong)r * 512)
                : (kv2 + (ulong)min(r - split, n2 - 1) * 512);
            const device uint4* kp = (const device uint4*)(kr + lane * 16);
            kw[kk][0] = kp[0];
            kw[kk][1] = kp[1];
        }} else {{
            kw[kk][0] = uint4(0u);
            kw[kk][1] = uint4(0u);
        }}
    }}
    for (uint hh = hg * {_HG}; hh < min(H, hg * {_HG} + {_HG}); hh++) {{
        const device uint4* qp = (const device uint4*)(q + ((ulong)i * H + hh) * 512 + lane * 16);
        const uint4 q0 = qp[0];
        const uint4 q1 = qp[1];
        float qf[16];
        qf[0] = as_type<float>(q0.x << 16);  qf[1] = as_type<float>(q0.x & 0xFFFF0000u);
        qf[2] = as_type<float>(q0.y << 16);  qf[3] = as_type<float>(q0.y & 0xFFFF0000u);
        qf[4] = as_type<float>(q0.z << 16);  qf[5] = as_type<float>(q0.z & 0xFFFF0000u);
        qf[6] = as_type<float>(q0.w << 16);  qf[7] = as_type<float>(q0.w & 0xFFFF0000u);
        qf[8] = as_type<float>(q1.x << 16);  qf[9] = as_type<float>(q1.x & 0xFFFF0000u);
        qf[10] = as_type<float>(q1.y << 16); qf[11] = as_type<float>(q1.y & 0xFFFF0000u);
        qf[12] = as_type<float>(q1.z << 16); qf[13] = as_type<float>(q1.z & 0xFFFF0000u);
        qf[14] = as_type<float>(q1.w << 16); qf[15] = as_type<float>(q1.w & 0xFFFF0000u);
        for (uint kk = 0; kk < 8; kk++) {{
            const uint key = chunk * {_KC} + sg * 8 + kk;
            if (key >= K) break;
            const uint4 a = kw[kk][0];
            const uint4 b = kw[kk][1];
            float dot = qf[0] * as_type<float>(a.x << 16);
            dot = fma(qf[1], as_type<float>(a.x & 0xFFFF0000u), dot);
            dot = fma(qf[2], as_type<float>(a.y << 16), dot);
            dot = fma(qf[3], as_type<float>(a.y & 0xFFFF0000u), dot);
            dot = fma(qf[4], as_type<float>(a.z << 16), dot);
            dot = fma(qf[5], as_type<float>(a.z & 0xFFFF0000u), dot);
            dot = fma(qf[6], as_type<float>(a.w << 16), dot);
            dot = fma(qf[7], as_type<float>(a.w & 0xFFFF0000u), dot);
            dot = fma(qf[8], as_type<float>(b.x << 16), dot);
            dot = fma(qf[9], as_type<float>(b.x & 0xFFFF0000u), dot);
            dot = fma(qf[10], as_type<float>(b.y << 16), dot);
            dot = fma(qf[11], as_type<float>(b.y & 0xFFFF0000u), dot);
            dot = fma(qf[12], as_type<float>(b.z << 16), dot);
            dot = fma(qf[13], as_type<float>(b.z & 0xFFFF0000u), dot);
            dot = fma(qf[14], as_type<float>(b.w << 16), dot);
            dot = fma(qf[15], as_type<float>(b.w & 0xFFFF0000u), dot);
            dot = simd_sum(dot);
            if (lane == 0) {{
                lg[((ulong)i * H + hh) * K + key] = kok[kk] ? float(bfloat16_t(dot)) * scl : NEG_INF;
            }}
        }}
    }}
    """


def _pv_source(m: int, h: int, k: int) -> str:
    return f"""
    constexpr uint M = {m};
    constexpr uint H = {h};
    constexpr uint K = {k};
    constexpr uint RC = 64;                                   // key rows staged per step
    constexpr uint HG = (H + {_HG - 1}) / {_HG};
    const uint tg = threadgroup_position_in_grid.x;
    const uint hg = tg % HG;
    const uint t2 = tg / HG;
    const uint i = t2 / 8;
    const uint dsl = t2 % 8;
    const uint t = thread_position_in_threadgroup.x;
    const uint hl = t >> 3;                                   // head within this group (0..15)
    const uint hh = hg * {_HG} + hl;                           // global head
    const uint sub = t & 7;
    const int split = int(splitv[0]);
    const int n2 = int(splitv[1]);
    const float NEG_INF = as_type<float>(0xFF800000u);
    threadgroup bfloat16_t p_tg[{_HG} * K];
    threadgroup int idx_tg[K];
    threadgroup uint4 v_tg[RC * 8];                           // RC rows x 64 dims (8 x uint4 = 128 B)
    threadgroup float l_tg[{_HG}];
    for (uint j = t; j < K; j += 128) idx_tg[j] = idx[i * K + j];
    if (hh < H) {{
        const device float* lgr = lg + ((ulong)i * H + hh) * K;
        float mxv = NEG_INF;
        for (uint j = sub; j < K; j += 8) mxv = max(mxv, lgr[j]);
        mxv = max(mxv, simd_shuffle_xor(mxv, ushort(1)));
        mxv = max(mxv, simd_shuffle_xor(mxv, ushort(2)));
        mxv = max(mxv, simd_shuffle_xor(mxv, ushort(4)));
        const float sk = sink[hh];
        const float mh = max(mxv, sk);
        float s = 0.0f;
        for (uint j = sub; j < K; j += 8) {{
            const float e = metal::precise::exp(lgr[j] - mh);
            s += e;
            p_tg[hl * K + j] = bfloat16_t(e);
        }}
        s += simd_shuffle_xor(s, ushort(1));
        s += simd_shuffle_xor(s, ushort(2));
        s += simd_shuffle_xor(s, ushort(4));
        if (sub == 0) l_tg[hl] = metal::precise::exp(sk - mh) + s;
    }}
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float acc[8] = {{0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f}};
    for (uint c0 = 0; c0 < K; c0 += RC) {{
        // stage RC key rows' 64-dim slice: thread t -> row t / 2, half t % 2 (4 independent 16 B loads each)
        {{
            const uint rr = t >> 1;
            const uint half_ = t & 1;
            const uint j = c0 + rr;
            uint4 w0 = uint4(0u), w1 = uint4(0u), w2 = uint4(0u), w3 = uint4(0u);
            if (j < K) {{
                const int r = idx_tg[j];
                const device bfloat16_t* vr = (r < split)
                    ? (kv + (ulong)max(r, 0) * 512)
                    : (kv2 + (ulong)min(r - split, n2 - 1) * 512);
                const device uint4* vp = (const device uint4*)(vr + dsl * 64 + half_ * 32);
                w0 = vp[0]; w1 = vp[1]; w2 = vp[2]; w3 = vp[3];
            }}
            v_tg[rr * 8 + half_ * 4 + 0] = w0;
            v_tg[rr * 8 + half_ * 4 + 1] = w1;
            v_tg[rr * 8 + half_ * 4 + 2] = w2;
            v_tg[rr * 8 + half_ * 4 + 3] = w3;
        }}
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (hh < H) {{
            const uint nr = min(RC, K - c0);
            for (uint rr = 0; rr < nr; rr++) {{
                const float pj = float(p_tg[hl * K + c0 + rr]);
                const uint4 w = v_tg[rr * 8 + sub];
                acc[0] = fma(pj, as_type<float>(w.x << 16), acc[0]);
                acc[1] = fma(pj, as_type<float>(w.x & 0xFFFF0000u), acc[1]);
                acc[2] = fma(pj, as_type<float>(w.y << 16), acc[2]);
                acc[3] = fma(pj, as_type<float>(w.y & 0xFFFF0000u), acc[3]);
                acc[4] = fma(pj, as_type<float>(w.z << 16), acc[4]);
                acc[5] = fma(pj, as_type<float>(w.z & 0xFFFF0000u), acc[5]);
                acc[6] = fma(pj, as_type<float>(w.w << 16), acc[6]);
                acc[7] = fma(pj, as_type<float>(w.w & 0xFFFF0000u), acc[7]);
            }}
        }}
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }}
    if (hh < H) {{
        const float lh = l_tg[hl];
        const uint d0 = dsl * 64 + sub * 8;
        for (uint x = 0; x < 8; x++) {{
            const float a = float(bfloat16_t(acc[x]));
            out[((ulong)i * H + hh) * 512 + d0 + x] = bfloat16_t(metal::precise::divide(a, lh));
        }}
    }}
    """


def _kernels(m: int, h: int, k: int):
    key = (m, h, k)
    ker = _KERNELS.get(key)
    if ker is None:
        k1 = mx.fast.metal_kernel(
            name=f"dsv41_spfd_logits_m{m}_h{h}_k{k}",
            input_names=["q", "kv", "kv2", "idx", "scale", "splitv"], output_names=["lg"],
            source=_logits_source(m, h, k), header=_HEADER, ensure_row_contiguous=False)
        k2 = mx.fast.metal_kernel(
            name=f"dsv41_spfd_pv_m{m}_h{h}_k{k}",
            input_names=["lg", "kv", "kv2", "idx", "sink", "splitv"], output_names=["out"],
            source=_pv_source(m, h, k), header=_HEADER, ensure_row_contiguous=False)
        ker = _KERNELS[key] = (k1, k2)
    return ker


def fused_decode(q: mx.array, kv: mx.array, sink: mx.array, idx: mx.array, scale: float,
                 kv2: mx.array | None = None, split: int | None = None) -> mx.array:
    """``sparse_attn`` for one decode / verify call: q [1, m, h, 512], kv [1, n1, 512], idx [1, m, K] (-1 masked), sink [h] fp32 -> [1, m, h, 512] bf16.

    ``idx`` addresses concat(kv, kv2): rows < ``split`` -> kv, rows >= ``split`` -> kv2[row - split]."""
    _, m, h, _ = q.shape
    k = int(idx.shape[-1])
    n1 = int(kv.shape[1])
    if kv2 is None:
        kv2_2d, n2, split_i = kv.reshape(n1, _D)[:1], 1, 1 << 30
    else:
        kv2_2d, n2, split_i = kv2.reshape(kv2.shape[1], _D), max(int(kv2.shape[1]), 1), int(split if split is not None else n1)
    k1, k2 = _kernels(m, h, k)
    idx32 = idx.reshape(m, k).astype(mx.int32)
    splitv = mx.array([split_i, n2], dtype=mx.int32)
    kv_2d = kv.reshape(n1, _D)
    q3 = q.reshape(m, h, _D)
    nch = (k + _KC - 1) // _KC
    hgn = (h + _HG - 1) // _HG
    (lg,) = k1(
        inputs=[q3, kv_2d, kv2_2d, idx32, mx.array([scale], dtype=mx.float32), splitv],
        grid=(m * nch * hgn * 128, 1, 1), threadgroup=(128, 1, 1),
        output_shapes=[(m, h, k)], output_dtypes=[mx.float32])
    (out,) = k2(
        inputs=[lg, kv_2d, kv2_2d, idx32, sink.astype(mx.float32).reshape(h), splitv],
        grid=(m * 8 * hgn * 128, 1, 1), threadgroup=(128, 1, 1),
        output_shapes=[(m, h, _D)], output_dtypes=[mx.bfloat16])
    return out.reshape(1, m, h, _D)