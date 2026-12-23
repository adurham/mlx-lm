# Copyright © 2026 Apple Inc.

"""An RMS norm whose weights are centered at zero, and may be different per group.

``mx.fast.rms_norm`` takes the gain itself, in the type of its input. The gains of Qwen4 are
``1 + weight`` with bfloat16 weights near zero, and rounding that sum to bfloat16 would
lose most of the weight. This kernel adds the 1 in float32, and only the result is rounded.
As ops that takes three passes over the data that wait for each other.
"""

from functools import lru_cache
from typing import Optional

import mlx.core as mx

__all__ = ["rms_norm"]

_SOURCE = """
    constexpr int NSG = DIMS / 4 / 32;
    const int i = 4 * thread_position_in_threadgroup.x;
    const int row = threadgroup_position_in_grid.y;
    const int group = row % GROUPS;

    // The input can be a view with gaps, for example one part of a split.
    size_t at = 0;
    int r = row / GROUPS;
    for (int d = x_ndim - 2; d >= 0; d--) {
      at += (size_t)(r % x_shape[d]) * x_strides[d];
      r /= x_shape[d];
    }
    const size_t s = x_strides[x_ndim - 1];
    at += (size_t)(group * DIMS + i) * s;
    const float4 v = float4(x[at], x[at + s], x[at + 2 * s], x[at + 3 * s]);
    float squares = simd_sum(dot(v, v));
    if (NSG > 1) {
      threadgroup float parts[NSG];
      if (thread_index_in_simdgroup == 0) {
        parts[simdgroup_index_in_threadgroup] = squares;
      }
      threadgroup_barrier(mem_flags::mem_threadgroup);
      squares = 0.0f;
      for (int p = 0; p < NSG; p++) {
        squares += parts[p];
      }
    }
    const float norm = metal::precise::rsqrt(squares / DIMS + eps[0]);
    for (int e = 0; e < 4; e++) {
      const float w = float(weight[(size_t)(group * DIMS + i + e) * weight_strides[0]]);
      out[(size_t)row * DIMS + i + e] = T(v[e] * norm * (1.0f + w));
    }
"""


@lru_cache(maxsize=None)
def _kernel():
    return mx.fast.metal_kernel(
        name="centered_rms_norm",
        input_names=["x", "weight", "eps"],
        output_names=["out"],
        source=_SOURCE,
        ensure_row_contiguous=False,
    )


@lru_cache(maxsize=None)
def _epsilon(eps: float) -> mx.array:
    # A one-element input would become a scalar in the kernel.
    return mx.full((8,), eps, dtype=mx.float32)


@lru_cache(maxsize=None)
def _ops(group_size: Optional[int], eps: float):
    @mx.compile
    def normalize(x, weight):
        dtype = x.dtype
        y = x.astype(mx.float32)
        if group_size is not None:
            y = y.reshape(*y.shape[:-1], -1, group_size)
            weight = weight.reshape(-1, group_size)
        y = y * mx.rsqrt(mx.mean(mx.square(y), axis=-1, keepdims=True) + eps)
        y = y * (1.0 + weight.astype(mx.float32))
        return y.reshape(x.shape).astype(dtype)

    return normalize


def rms_norm(
    x: mx.array,
    weight: mx.array,
    eps: float,
    group_size: Optional[int] = None,
    *,
    use_kernel: bool = True,
) -> mx.array:
    """``x * rsqrt(mean(x**2) + eps) * (1 + weight)``, the mean over the last axis or over
    each ``group_size`` values of it."""
    dims = group_size or x.shape[-1]
    floats = (mx.bfloat16, mx.float16, mx.float32)
    if (
        not use_kernel
        or dims % 128
        or dims > 4096
        or x.size == 0
        or x.dtype not in floats
        or weight.dtype not in floats
        or not mx.metal.is_available()
        or mx.default_device() != mx.gpu
    ):
        return _ops(group_size, eps)(x, weight)
    return _kernel()(
        inputs=[x, weight, _epsilon(eps)],
        template=[
            ("T", x.dtype),
            ("W", weight.dtype),
            ("DIMS", dims),
            ("GROUPS", weight.size // dims),
        ],
        grid=(dims // 4, x.size // dims, 1),
        threadgroup=(dims // 4, 1, 1),
        output_shapes=[x.shape],
        output_dtypes=[x.dtype],
    )[0]
