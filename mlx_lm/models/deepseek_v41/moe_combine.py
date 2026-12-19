# LOCAL ADDITION. Fused top-k combine for the DSv4.1 MoE tail (DSV41_MOE_COMBINE_KERNEL, default OFF).
"""``combine(y, weights)``: ``mx.sum(y.astype(fp32) * weights[..., None], axis=-2)`` in one kernel.

The reference expression runs three kernels over [rows, k, dim]: the fp32 cast (writes 224 MB at 1826 rows x 6 x 5120), the weight multiply (writes it again) and the reduction (reads it):
~0.7 GB of traffic for 112 MB of useful input, ~2 ms per layer. The kernel reads the 16-bit expert outputs once and writes the [rows, dim] fp32 sum: one thread = 8 consecutive dims of one
row, the k products ``fp32(y) * w`` accumulated in slot order (``#pragma clang fp contract(off)``: separate multiply and add, no fma, like the three-kernel chain).
"""

from __future__ import annotations

import mlx.core as mx

_HEADER = "#include <metal_stdlib>\nusing namespace metal;\n"
_KERNELS: dict = {}


def available() -> bool:
    try:
        return bool(mx.metal.is_available())
    except Exception:  # noqa: BLE001
        return False


def supported(y: mx.array, weights: mx.array) -> bool:
    return bool(available() and y.ndim == 3 and weights.ndim == 2 and y.dtype in (mx.float16, mx.bfloat16) and weights.dtype == mx.float32
                and y.shape[0] == weights.shape[0] and y.shape[1] == weights.shape[1] and int(y.shape[2]) % 8 == 0 and int(y.shape[0]) >= 1)


def _source(k: int, dtype) -> str:
    # 8 values per thread = one uint4 of 16-bit lanes
    if dtype == mx.float16:
        cvt = '''
            const half4 h0 = as_type<half4>(raw.xy);
            const half4 h1 = as_type<half4>(raw.zw);
            const float v[8] = {float(h0.x), float(h0.y), float(h0.z), float(h0.w), float(h1.x), float(h1.y), float(h1.z), float(h1.w)};'''
    else:
        cvt = '''
            const float v[8] = {as_type<float>(raw.x << 16), as_type<float>(raw.x & 0xFFFF0000u), as_type<float>(raw.y << 16), as_type<float>(raw.y & 0xFFFF0000u),
                                as_type<float>(raw.z << 16), as_type<float>(raw.z & 0xFFFF0000u), as_type<float>(raw.w << 16), as_type<float>(raw.w & 0xFFFF0000u)};'''
    return f"""
    #pragma clang fp contract(off)
    constexpr uint K = {k};
    const uint D = (uint)dims[0];
    const uint d8 = thread_position_in_grid.x;
    const uint t = thread_position_in_grid.y;
    if (d8 * 8 >= D) return;
    float acc[8];
    #pragma clang loop unroll(full)
    for (uint j = 0; j < 8; j++) acc[j] = 0.0f;
    #pragma clang loop unroll(full)
    for (uint k = 0; k < K; k++) {{
        const float wk = w[t * K + k];
        const uint4 raw = *((const device uint4*)(y + ((ulong)t * K + k) * D + d8 * 8));
        {cvt}
        #pragma clang loop unroll(full)
        for (uint j = 0; j < 8; j++) {{
            const float p = v[j] * wk;
            acc[j] = (k == 0) ? p : (acc[j] + p);
        }}
    }}
    device float4* o = (device float4*)(out + (ulong)t * D + d8 * 8);
    o[0] = float4(acc[0], acc[1], acc[2], acc[3]);
    o[1] = float4(acc[4], acc[5], acc[6], acc[7]);
    """


def combine(y: mx.array, weights: mx.array) -> mx.array:
    """y [rows, k, dim] (fp16 / bf16), weights [rows, k] fp32 -> [rows, dim] fp32 = sum_k fp32(y[:, k]) * weights[:, k] (slot order)."""
    rows, k, dim = (int(s) for s in y.shape)
    key = (k, str(y.dtype))
    ker = _KERNELS.get(key)
    if ker is None:
        ker = _KERNELS[key] = mx.fast.metal_kernel(
            name=f"dsv41_moe_combine_k{k}_{'h' if y.dtype == mx.float16 else 'b'}", input_names=["y", "w", "dims"], output_names=["out"],
            source=_source(k, y.dtype), header=_HEADER)
    (out,) = ker(inputs=[y, weights.astype(mx.float32), mx.array([dim], dtype=mx.uint32)],
                 grid=(dim // 8, rows, 1), threadgroup=(min(dim // 8, 128), 1, 1), output_shapes=[(rows, dim)], output_dtypes=[mx.float32])
    return out


def reference(y: mx.array, weights: mx.array) -> mx.array:
    return mx.sum(y.astype(mx.float32) * weights[..., None], axis=-2)
