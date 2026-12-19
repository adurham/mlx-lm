# LOCAL ADDITION. Fused small-n scoring kernel for the DSv4.1 indexer (DSV41_INDEXER_FUSED_SCORE, default OFF).
"""One Metal kernel for the decode / verify indexer's score pass.

The reference small-n path scores a pool with ``einsum("bshd,btd->bsht")`` -> ``relu * w`` -> head sum: the keys are cast to fp32 (read 2 B + write 4 B per
element), the einsum writes an fp32 ``[rows * heads, pool]`` intermediate, the elementwise pass reads and writes it again and the head sum reads it a third
time. At a 500K pool and 4 rows that is ~1.7 GB of traffic per layer for 16 GFLOP of arithmetic. This kernel reads the bf16 keys once and keeps everything else in
registers: ``s[i, t] = sum_h w[i, h] * relu(sum_d q[i, h, d] * k[t, d])``.

Exactness. ``q`` is fp4 fake-quantized (values on an e2m1 grid times a power-of-two scale) and ``k`` is bf16, so both are exactly representable in bf16 and every
product is exact in fp32; the accumulation is fp32. The result differs from the reference only in the ORDER of the fp32 sums (max |diff| ~1e-6, relative ~2e-7);
both TP ranks run the same kernel on the same data, so they agree with each other.

Layout. One simdgroup scores ``8 * KT`` keys: the key tile lives in registers as 8x8 bf16 matrices (``simdgroup_matrix``), the transposed ``q`` tiles are loaded once
per (row, head block, d block) and multiplied against all ``KT`` key tiles. Lane -> fragment coordinates follow MLX's steel MMA (row ``fm`` = key, columns
``fn``, ``fn + 1`` = heads); the lanes that share a key differ in lane bits 0 and 3, which is what the two xor-shuffles reduce.
"""

from __future__ import annotations

import os

import mlx.core as mx

#: Key tiles per simdgroup (8 keys each). Bigger amortizes the ``q`` tile loads; it costs registers (64 per tile). Studio sweep (n=913 rows x 245649 keys, prefill; n=1/4/6 rows x 491298 keys, decode):
#: KT=2 is fastest for BOTH (prefill 11.3 -> 12.2 TFLOP/s, decode -11..-15 %); KT=1 loses MMA density, KT=3 and 4 lose occupancy, KT >= 6 spills. Every KT gives bit-identical scores (same per-key sum order).
_KT = max(1, int(os.environ.get("DSV41_INDEXER_FUSED_KT", "2")))
_SGS = 4              # simdgroups per threadgroup
_D = 128              # index_head_dim the kernel is written for
_H = 32               # index_n_heads the kernel is written for
_MAX_N = 16           # query rows (decode 1, verify <= 6; the small-n guard is 16)

_HEADER = "#include <metal_simdgroup_matrix>\n#include <metal_stdlib>\nusing namespace metal;\n"


# Epilogues (the text after the per-row head loop). SCORES: one fp32 score per key. BM (block max, block = 8 keys = one key tile): invisible keys (>= lens[i]) -> -inf, then the max over the 8 keys
# of the tile; the 8 keys of a tile sit on lane bits 1, 2, 4 (fm = b1 + 2 b2 + 4 b4), the head partials on bits 0 and 3 (already summed). Identical values to ``mx.where(cols < lens, s, -inf)`` + a
# reshape(.., 8).max(-1) over the SCORES output (max is exact), without ever writing the [rows, nb] fp32 matrix.
_EPILOGUE_SCORES = """#pragma clang loop unroll(full)
        for (int kt = 0; kt < KT; kt++) {{
            float a = acc[kt];
            a += simd_shuffle_xor(a, (ushort)1);
            a += simd_shuffle_xor(a, (ushort)8);
            if ((lane & 9) == 0 && key0 + kt * 8 + fm < NB8) out[(ulong)i * NB8 + key0 + kt * 8 + fm] = a;
        }}"""

_EPILOGUE_BM = """const uint len_i = (uint)lens[i];
        #pragma clang loop unroll(full)
        for (int kt = 0; kt < KT; kt++) {{
            float a = acc[kt];
            a += simd_shuffle_xor(a, (ushort)1);
            a += simd_shuffle_xor(a, (ushort)8);
            a = (key0 + kt * 8 + fm < len_i) ? a : -INFINITY;
            a = fmax(a, simd_shuffle_xor(a, (ushort)2));
            a = fmax(a, simd_shuffle_xor(a, (ushort)4));
            a = fmax(a, simd_shuffle_xor(a, (ushort)16));
            if (lane == 0 && key0 + kt * 8 < NB8) out[(ulong)i * (NB8 / 8) + (key0 / 8) + kt] = a;
        }}"""


def _source(kt: int, sgs: int, bm: bool = False) -> str:
    if bm:
        epilogue = _EPILOGUE_BM.replace("{{", "{").replace("}}", "}")
    else:
        epilogue = _EPILOGUE_SCORES.replace("{{", "{").replace("}}", "}")
    return f"""

    constexpr int D = 128;
    constexpr int H = 32;
    constexpr int KT = {kt};
    constexpr int SGS = {sgs};
    const uint NB8 = (uint)nbv[0];
    const uint sg = simdgroup_index_in_threadgroup;
    const uint lane = thread_index_in_simdgroup;
    const uint key0 = (threadgroup_position_in_grid.x * SGS + sg) * (8 * KT);
    if (key0 >= NB8) return;
    simdgroup_matrix<bfloat16_t, 8, 8> A[KT][16];
    #pragma clang loop unroll(full)
    for (int kt = 0; kt < KT; kt++) {{
        if (key0 + kt * 8 < NB8) {{
            #pragma clang loop unroll(full)
            for (int db = 0; db < 16; db++) {{
                simdgroup_load(A[kt][db], k + (ulong)(key0 + kt * 8) * D + db * 8, D);
            }}
        }} else {{
            #pragma clang loop unroll(full)
            for (int db = 0; db < 16; db++) {{
                A[kt][db] = make_filled_simdgroup_matrix<bfloat16_t, 8, 8>(bfloat16_t(0));
            }}
        }}
    }}
    const ushort qid = lane / 4;
    const ushort fm = (qid & 4) + ((lane / 2) % 4);
    const ushort fn = (qid & 2) * 2 + (lane % 2) * 2;
    for (int i = 0; i < N; i++) {{
        float acc[KT];
        #pragma clang loop unroll(full)
        for (int kt = 0; kt < KT; kt++) acc[kt] = 0.0f;
        for (int hb = 0; hb < 4; hb++) {{
            simdgroup_matrix<float, 8, 8> C[KT];
            #pragma clang loop unroll(full)
            for (int kt = 0; kt < KT; kt++) C[kt] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
            #pragma clang loop unroll(full)
            for (int db = 0; db < 16; db++) {{
                simdgroup_matrix<bfloat16_t, 8, 8> B;
                simdgroup_load(B, q + ((ulong)i * H + hb * 8) * D + db * 8, D, ulong2(0, 0), true);
                #pragma clang loop unroll(full)
                for (int kt = 0; kt < KT; kt++) simdgroup_multiply_accumulate(C[kt], A[kt][db], B, C[kt]);
            }}
            const float w0 = w[i * H + hb * 8 + fn];
            const float w1 = w[i * H + hb * 8 + fn + 1];
            #pragma clang loop unroll(full)
            for (int kt = 0; kt < KT; kt++) {{
                auto e = C[kt].thread_elements();
                acc[kt] += fmax(e[0], 0.0f) * w0 + fmax(e[1], 0.0f) * w1;
            }}
        }}
        {epilogue}
    }}
    """


_KERNELS: dict = {}


def available() -> bool:
    """True when a Metal back-end exists (the kernel has no CPU fallback)."""
    try:
        return bool(mx.metal.is_available())
    except Exception:  # noqa: BLE001
        return False


def supported(n: int, n_heads: int, head_dim: int, key_dtype) -> bool:
    """Shapes / dtypes this kernel is written for; anything else keeps the reference path."""
    return (available() and 1 <= int(n) <= _MAX_N and int(n_heads) == _H
            and int(head_dim) == _D and key_dtype == mx.bfloat16)


def reference(q_bf: mx.array, k: mx.array, w: mx.array) -> mx.array:
    """The reference expression: q_bf [N,H,D] bf16, k [NB,D] bf16, w [N,H] fp32 -> [N,NB] fp32."""
    s = mx.einsum("nhd,td->nht", q_bf.astype(mx.float32), k.astype(mx.float32))
    s = mx.maximum(s, 0.0) * w[:, :, None]
    return mx.sum(s, axis=1)


def scores(q_bf: mx.array, k: mx.array, w: mx.array) -> mx.array:
    """Fused scores: q_bf [N,H,D] bf16, k [NB,D] bf16 (row-contiguous), w [N,H] fp32 -> [N,NB] fp32.

    The kernel scores the first ``8 * (NB // 8)`` keys; a tail of fewer than 8 keys goes through :func:`reference`.
    """
    n, nb = int(q_bf.shape[0]), int(k.shape[0])
    nb8 = (nb // 8) * 8
    if nb8 == 0:
        return reference(q_bf, k, w)
    key = (n, _KT, _SGS)
    ker = _KERNELS.get(key)
    if ker is None:
        ker = mx.fast.metal_kernel(
            name=f"dsv41_idx_score_n{n}_kt{_KT}_sg{_SGS}",
            input_names=["q", "k", "w", "nbv"], output_names=["out"],
            source=_source(_KT, _SGS), header=_HEADER)
        _KERNELS[key] = ker
    per_tg = 8 * _KT * _SGS
    ntg = (nb8 + per_tg - 1) // per_tg
    out, = ker(
        inputs=[q_bf, k, w.astype(mx.float32), mx.array([nb8], dtype=mx.uint32)],
        template=[("N", n)], grid=(ntg * 32 * _SGS, 1, 1), threadgroup=(32 * _SGS, 1, 1),
        output_shapes=[(n, nb8)], output_dtypes=[mx.float32])
    if nb8 == nb:
        return out
    return mx.concatenate([out, reference(q_bf, k[nb8:], w)], axis=1)


def scores_blockmax(q_bf: mx.array, k: mx.array, w: mx.array, lens: mx.array) -> mx.array:
    """Block maxima (block = 8 keys) of the fused scores, invisible keys masked: q_bf [N,H,D] bf16, k [NB,D] bf16, w [N,H] fp32, lens [N] int32 (visible keys per row) -> [N, ceil(NB/8)] fp32.

    Same values as ``blockmax(where(arange(NB) < lens, scores(q, k, w), -inf))`` (the sums are accumulated in the same order, max is exact), but the [N, NB] fp32 score matrix is never written.
    A tail of fewer than 8 keys goes through :func:`reference`.
    """
    n, nb = int(q_bf.shape[0]), int(k.shape[0])
    nb8 = (nb // 8) * 8
    lens32 = lens.astype(mx.int32).reshape(n)
    if nb8 == 0:
        t = reference(q_bf, k, w)
        t = mx.where(mx.arange(nb, dtype=mx.int32)[None, :] < lens32[:, None], t, -mx.inf)
        return mx.max(t, axis=1, keepdims=True)
    key = ("bm", n, _KT, _SGS)
    ker = _KERNELS.get(key)
    if ker is None:
        ker = mx.fast.metal_kernel(
            name=f"dsv41_idx_score_bm_n{n}_kt{_KT}_sg{_SGS}",
            input_names=["q", "k", "w", "lens", "nbv"], output_names=["out"],
            source=_source(_KT, _SGS, bm=True), header=_HEADER)
        _KERNELS[key] = ker
    per_tg = 8 * _KT * _SGS
    ntg = (nb8 + per_tg - 1) // per_tg
    out, = ker(
        inputs=[q_bf, k, w.astype(mx.float32), lens32, mx.array([nb8], dtype=mx.uint32)],
        template=[("N", n)], grid=(ntg * 32 * _SGS, 1, 1), threadgroup=(32 * _SGS, 1, 1),
        output_shapes=[(n, nb8 // 8)], output_dtypes=[mx.float32])
    if nb8 == nb:
        return out
    tail = reference(q_bf, k[nb8:], w)                                              # [N, nb - nb8]
    tail = mx.where(mx.arange(nb8, nb, dtype=mx.int32)[None, :] < lens32[:, None], tail, -mx.inf)
    return mx.concatenate([out, mx.max(tail, axis=1, keepdims=True)], axis=1)
