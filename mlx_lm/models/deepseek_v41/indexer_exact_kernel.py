# LOCAL ADDITION. Gathered exact scoring kernel for the DSv4.1 hierarchical indexer (DSV41_HIER_EXACT_KERNEL, default OFF).
"""One Metal kernel for the exact re-score pass of the hierarchical indexer.

The streamed exact pass (``indexer_hierarchical.exact_rescore_streaming``) scores, for every query row, the 8 columns of each of its ``k + overfetch`` (528) candidate blocks at fp32:
it gathers the keys into a ``[n, c, 128]`` fp32 tensor (2 GB per layer at 913 rows), runs an einsum, ``relu * w`` and a head sum on it and merges into a running top-k, in ~22 strips with a
blocking evaluation each. This kernel reads the bf16 keys straight from the pool by column index (one 256 B row per column), keeps the 32 per-head dot products in registers and writes only
``s[r, j] = sum_h w[r, h] * relu(sum_d q[r, h, d] * k[cols[r, j], d])``: one dispatch for all 4224 columns of a layer, no gathered key tensor, no per-strip host round trip.

Exactness. Everything is fp32 (keys are widened from their bf16 bits, q / w stay fp32); the only difference from the reference einsum is the ORDER of the fp32 sums (relative ~1e-7). The
selection is the same up to exact ties at the k-th score.

Layout. One threadgroup = one query row x 128 columns (one column per thread). The row's ``q`` (32 heads x 128 dims, 16 KB) is staged once in threadgroup memory and read as broadcast float4s.
"""

from __future__ import annotations

import mlx.core as mx

_D = 128      # index_head_dim the kernel is written for
_H = 32       # index_n_heads the kernel is written for
_TC = 128     # columns (threads) per threadgroup

_SOURCE = """
    constexpr uint H = 32;
    constexpr uint D = 128;
    constexpr uint TC = 128;
    const uint C = cv[0];
    const uint row = threadgroup_position_in_grid.y;
    const uint tid = thread_position_in_threadgroup.x;
    threadgroup float4 tq4[H * D / 4];
    const device float4* q4 = (const device float4*)q;
    for (uint i = tid; i < H * D / 4; i += TC) {
        tq4[i] = q4[(ulong)row * (H * D / 4) + i];
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    const uint j = threadgroup_position_in_grid.x * TC + tid;
    if (j >= C) return;
    const device ushort* kp = (const device ushort*)k + (ulong)((uint)cols[(ulong)row * C + j]) * D;
    float acc[H];
    for (uint h = 0; h < H; h++) acc[h] = 0.0f;
    for (uint dc = 0; dc < D / 8; dc++) {
        float kv[8];
        for (uint i = 0; i < 8; i++) kv[i] = as_type<float>(((uint)kp[dc * 8 + i]) << 16);
        for (uint h = 0; h < H; h++) {
            const float4 a = tq4[h * (D / 4) + dc * 2];
            const float4 b = tq4[h * (D / 4) + dc * 2 + 1];
            acc[h] += a.x * kv[0] + a.y * kv[1] + a.z * kv[2] + a.w * kv[3] + b.x * kv[4] + b.y * kv[5] + b.z * kv[6] + b.w * kv[7];
        }
    }
    float s = 0.0f;
    for (uint h = 0; h < H; h++) s += fmax(acc[h], 0.0f) * w[(ulong)row * H + h];
    out[(ulong)row * C + j] = s;
"""

_KERNEL = None


def available() -> bool:
    """True when a Metal back-end exists (the kernel has no CPU fallback)."""
    try:
        return bool(mx.metal.is_available())
    except Exception:  # noqa: BLE001
        return False


def supported(n_heads: int, head_dim: int, q_dtype, key_dtype) -> bool:
    """Shapes / dtypes the kernel is written for; anything else keeps the streamed reference pass."""
    return available() and int(n_heads) == _H and int(head_dim) == _D and q_dtype == mx.float32 and key_dtype == mx.bfloat16


def reference(q32: mx.array, w32: mx.array, keys: mx.array, cols: mx.array) -> mx.array:
    """The expression the kernel replaces: q32 [n,H,D] fp32, w32 [n,H] fp32, keys [nb,D] bf16, cols [n,C] int32 -> [n,C] fp32 (gathers [n,C,D] fp32: tests / small shapes only)."""
    n, c = cols.shape
    g = keys[cols.reshape(-1)].reshape(n, c, keys.shape[-1]).astype(mx.float32)
    s = mx.einsum("nhd,ncd->nhc", q32, g)
    s = mx.maximum(s, 0.0) * w32[:, :, None]
    return mx.sum(s, axis=1)


def scores_gathered(q32: mx.array, w32: mx.array, keys: mx.array, cols: mx.array) -> mx.array:
    """Gathered exact scores: q32 [n,H,D] fp32, w32 [n,H] fp32, keys [nb,D] bf16 (row-contiguous), cols [n,C] int32 in [0, nb) -> [n,C] fp32."""
    global _KERNEL
    n, c = int(cols.shape[0]), int(cols.shape[1])
    if _KERNEL is None:
        _KERNEL = mx.fast.metal_kernel(name="dsv41_idx_exact_gathered_v1", input_names=["q", "w", "k", "cols", "cv"], output_names=["out"], source=_SOURCE,
                                       header="#include <metal_stdlib>\nusing namespace metal;\n")
    ntg = (c + _TC - 1) // _TC
    out, = _KERNEL(inputs=[q32, w32.astype(mx.float32), keys, cols.astype(mx.int32), mx.array([c], dtype=mx.uint32)],
                   grid=(ntg * _TC, n, 1), threadgroup=(_TC, 1, 1), output_shapes=[(n, c)], output_dtypes=[mx.float32])
    return out
