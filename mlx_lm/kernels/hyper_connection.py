# Copyright © 2026 Apple Inc.

"""The hyper connections of Qwen4-MoE for a few tokens, with 8-bit weights.

A site mixes the ``hc`` residual streams into the input of a block: an RMS norm of each
stream, a low-rank projection down (silu) and up (sigmoid), and the mean of the gated
streams. It also projects the ``hc`` gates with which the output of the block is added to
the streams. As ops, that is a chain of about 10 dispatches that each wait for the one
before: 40 us per site and token on an M4 Max, and a token passes 80 sites. The kernels
take 13 us.

Two kernels do the same:

- ``down`` adds the output of the block before to the streams, takes the norms, and does
  the down projection with its activation, and the gates. One threadgroup has 8 rows of
  the weights, and each of its simdgroups one part of one stream.
- ``up`` does the up projection, the sigmoid gates and the mean. One threadgroup has 2
  dims of every stream.

The layout of the kernels is that of the 4-bit ones in rltakashige/mlx-lm (MIT). Values
are rounded to the type of the streams where the ops round them. The sums are float32, and
their order differs from ``mx.quantized_matmul``, so the results are equal up to rounding.
"""

from functools import lru_cache
from typing import Optional, Tuple

import mlx.core as mx
import mlx.nn as nn

__all__ = ["MAX_TOKENS", "mix", "supports"]

# With more tokens the ops are faster: their dispatches have more work each.
MAX_TOKENS = 8

_ROWS = 8  # rows of the down projection per threadgroup
_PARTS = 4  # simdgroups per stream in a threadgroup
_LANES = 16  # threads per row of the up projection

_DOWN = """
    constexpr int HCD = HC * DIMS;
    constexpr int N = LOW + (GATES ? HC : 0);
    constexpr int NSG = HC * PARTS;
    constexpr int CHUNKS = DIMS / 512;  // of 16 values per thread
    constexpr int MINE = (CHUNKS + PARTS - 1) / PARTS;  // chunks per simdgroup
    typedef vec<T, 4> T4;

    const int lane = thread_index_in_simdgroup;
    const int sg = simdgroup_index_in_threadgroup;
    const int s = sg % HC, part = sg / HC;
    const int tg = threadgroup_position_in_grid.x;
    const int row0 = tg * ROWS;

    // Ask for the weights first: they arrive while the norms are made.
    uint4 q[MINE][ROWS];
    for (int j = 0; j < MINE; j++) {
      const int i = part + j * PARTS;
      const int k = s * DIMS + 16 * (lane + 32 * i);
      for (int r = 0; r < ROWS; r++) {
        const int row = row0 + r;
        if (i >= CHUNKS || row >= N) {
          q[j][r] = uint4(0);
        } else if (row < LOW) {
          q[j][r] = *(const device uint4*)(w + (row * HCD + k) / 4);
        } else {
          q[j][r] = *(const device uint4*)(gw + ((row - LOW) * HCD + k) / 4);
        }
      }
    }

    threadgroup float squares[NSG];
    threadgroup float sums[NSG][ROWS];
    for (int m = 0; m < TOKENS; m++) {
      // The streams, with the output of the block before
      float4 v[MINE][4];
      float ss = 0.0f;
      for (int j = 0; j < MINE; j++) {
        const int i = part + j * PARTS;
        const int c = 16 * (lane + 32 * i);
        const int k = m * HCD + s * DIMS + c;
        for (int e = 0; e < 4; e++) {
          if (i >= CHUNKS) {
            v[j][e] = 0.0f;
            continue;
          }
          float4 a = float4(*(const device T4*)(h + k + 4 * e));
          if (PENDING) {
            const float4 b = float4(*(const device T4*)(x + m * DIMS + c + 4 * e));
            a = float4(T4(a + float4(T4(b * float(xg[m * HC + s])))));
            if (tg == 0) {
              *(device T4*)(streams + k + 4 * e) = T4(a);
            }
          }
          v[j][e] = a;
          ss += dot(a, a);
        }
      }
      ss = simd_sum(ss);
      if (lane == 0) {
        squares[sg] = ss;
      }
      threadgroup_barrier(mem_flags::mem_threadgroup);
      float mean = 0.0f;
      for (int p = 0; p < PARTS; p++) {
        mean += squares[s + p * HC];
      }
      mean /= DIMS;
      const float norm = metal::precise::rsqrt(mean + eps[0]);
      if (tg == 0 && part == 0 && lane == 0) {
        norms[m * HC + s] = norm;
      }

      float acc[ROWS];
      for (int r = 0; r < ROWS; r++) {
        acc[r] = 0.0f;
      }
      for (int j = 0; j < MINE; j++) {
        const int i = part + j * PARTS;
        if (i >= CHUNKS) {
          break;
        }
        const int k = s * DIMS + 16 * (lane + 32 * i);
        float vs = 0.0f;
        for (int e = 0; e < 4; e++) {
          const float4 g = 1.0f + float4(*(const device T4*)(gain + k + 4 * e));
          v[j][e] = float4(T4(v[j][e] * norm * g));
          vs += v[j][e].x + v[j][e].y + v[j][e].z + v[j][e].w;
        }
        for (int r = 0; r < ROWS; r++) {
          const int row = row0 + r;
          if (row >= N) {
            break;
          }
          const bool low_row = row < LOW;
          const int at = ((low_row ? row : row - LOW) * HCD + k) / GROUP;
          const float scale = float(low_row ? ws[at] : gs[at]);
          const float bias = float(low_row ? wb[at] : gb[at]);
          float d = 0.0f;
          for (int e = 0; e < 4; e++) {
            d += dot(float4(as_type<uchar4>(q[j][r][e])), v[j][e]);
          }
          acc[r] += scale * d + bias * vs;
        }
      }
      for (int r = 0; r < ROWS; r++) {
        const float a = simd_sum(acc[r]);
        if (lane == 0) {
          sums[sg][r] = a;
        }
      }
      threadgroup_barrier(mem_flags::mem_threadgroup);
      const int row = row0 + lane;
      if (sg == 0 && lane < ROWS && row < N) {
        float total = 0.0f;
        for (int p = 0; p < NSG; p++) {
          total += sums[p][lane];
        }
        const float d = float(T(total)) / HC;
        const float up = 1.0f / (1.0f + metal::exp(-d));
        if (row < LOW) {
          low[m * LOW + row] = T(d * up);
        } else {
          gates[m * HC + row - LOW] = T(2.0f * up);
        }
      }
      threadgroup_barrier(mem_flags::mem_threadgroup);
    }
"""

_UP = """
    constexpr int HCD = HC * DIMS;
    constexpr int ROWS = 32 / LANES;  // dims per simdgroup
    constexpr int WORDS = LOW / 4 / LANES;  // 4 weights each, per thread
    constexpr int THREADS = 32 * HC;

    const int lane = thread_index_in_simdgroup;
    const int s = simdgroup_index_in_threadgroup;
    const int r = lane / LANES, l = lane % LANES;
    const int d = threadgroup_position_in_grid.x * ROWS + r;
    const int row = s * DIMS + d;
    const int first = l * WORDS * 4;

    uchar4 q[WORDS];
    for (int i = 0; i < WORDS; i++) {
      q[i] = as_type<uchar4>(w[(row * LOW + first) / 4 + i]);
    }
    // All weights of a thread are in one group.
    const float scale = float(ws[(row * LOW + first) / GROUP]);
    const float bias = float(wb[(row * LOW + first) / GROUP]);

    threadgroup float4 values[TOKENS][LOW / 4];
    for (int i = thread_position_in_threadgroup.x; i < TOKENS * LOW / 4; i += THREADS) {
      values[i / (LOW / 4)][i % (LOW / 4)] = float4(*(const device vec<T, 4>*)(low + 4 * i));
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    threadgroup float gated[HC][ROWS];
    for (int m = 0; m < TOKENS; m++) {
      float a = 0.0f, vs = 0.0f;
      for (int i = 0; i < WORDS; i++) {
        const float4 v = values[m][first / 4 + i];
        a += dot(float4(q[i]), v);
        vs += v.x + v.y + v.z + v.w;
      }
      a = scale * a + bias * vs;
      for (int o = LANES / 2; o > 0; o >>= 1) {
        a += simd_shuffle_xor(a, o);
      }
      if (l == 0) {
        const float up = float(T(1.0f / (1.0f + metal::exp(-float(T(a))))));
        const float g = 1.0f + float(gain[row]);
        const float v = float(T(float(h[m * HCD + row]) * norms[m * HC + s] * g));
        gated[s][r] = float(T(up * v));
      }
      threadgroup_barrier(mem_flags::mem_threadgroup);
      if (s == 0 && l == 0) {
        float total = 0.0f;
        for (int p = 0; p < HC; p++) {
          total += gated[p][r];
        }
        mixed[m * DIMS + d] = T(total / HC);
      }
      threadgroup_barrier(mem_flags::mem_threadgroup);
    }
"""


@lru_cache(maxsize=None)
def _down():
    return mx.fast.metal_kernel(
        name="qwen4_hyper_down",
        input_names=[
            *("h", "x", "xg", "gain", "eps"),
            *("w", "ws", "wb"),
            *("gw", "gs", "gb"),
        ],
        output_names=["streams", "norms", "low", "gates"],
        source=_DOWN,
    )


@lru_cache(maxsize=None)
def _up():
    return mx.fast.metal_kernel(
        name="qwen4_hyper_up",
        input_names=["h", "norms", "gain", "low", "w", "ws", "wb"],
        output_names=["mixed"],
        source=_UP,
    )


@lru_cache(maxsize=None)
def _epsilon(eps: float) -> mx.array:
    # A one-element input would become a scalar in the kernel.
    return mx.full((8,), eps, dtype=mx.float32)


def _is_8bit(linear) -> bool:
    return (
        isinstance(linear, nn.QuantizedLinear)
        and linear.bits == 8
        and linear.mode == "affine"
        and linear.biases is not None
        and "bias" not in linear
        and linear.group_size % 32 == 0
        and linear.scales.dtype == linear.biases.dtype
    )


def supports(
    dtype: mx.Dtype,
    streams: int,
    dims: int,
    low: int,
    down: nn.Module,
    up: nn.Module,
    gates: Optional[nn.Module],
) -> bool:
    """Whether ``mix`` runs for a site with these projections on this device."""
    linears = [x for x in (down, up, gates) if x is not None]
    return (
        dtype in (mx.bfloat16, mx.float16)
        and mx.metal.is_available()
        and mx.default_device() == mx.gpu
        and all(_is_8bit(x) and x.scales.dtype == dtype for x in linears)
        and (gates is None or gates.group_size == down.group_size)
        and streams * _PARTS <= 32
        and dims % 512 == 0
        and low % (4 * _LANES) == 0
        and up.group_size % (low // _LANES) == 0
    )


def mix(
    streams: mx.array,
    pending: Optional[Tuple[mx.array, mx.array]],
    hc: int,
    norm: mx.array,
    eps: float,
    down: nn.Module,
    up: nn.Module,
    gates: Optional[nn.Module],
) -> Tuple[mx.array, mx.array, Optional[mx.array]]:
    """The block input [.., dims], the streams [.., hc * dims] and the gates [.., hc].

    ``pending`` is the output of the block before and its gates, which are not yet added to
    ``streams``. ``norm`` has the weights of the RMS norm, centered at zero. Use it for at
    most ``MAX_TOKENS`` tokens, if ``supports`` is true.
    """
    *lead, size = streams.shape
    tokens = streams.size // size
    dims, low = size // hc, down.weight.shape[0]
    dtype = streams.dtype
    h = streams.reshape(tokens, size)
    x, xg = (h, h) if pending is None else pending
    g = down if gates is None else gates
    combined, norms, values, new_gates = _down()(
        inputs=[
            *(h, x.astype(dtype), xg, norm, _epsilon(eps)),
            *(down.weight, down.scales, down.biases),
            *(g.weight, g.scales, g.biases),
        ],
        template=[
            ("T", dtype),
            ("TOKENS", tokens),
            ("HC", hc),
            ("DIMS", dims),
            ("LOW", low),
            ("GROUP", down.group_size),
            ("ROWS", _ROWS),
            ("PARTS", _PARTS),
            ("PENDING", pending is not None),
            ("GATES", gates is not None),
        ],
        grid=(32 * hc * _PARTS * -(-(low + hc * (gates is not None)) // _ROWS), 1, 1),
        threadgroup=(32 * hc * _PARTS, 1, 1),
        output_shapes=[(tokens, size), (tokens, hc), (tokens, low), (tokens, hc)],
        output_dtypes=[dtype, mx.float32, dtype, dtype],
    )
    if pending is not None:
        h = combined
    mixed = _up()(
        inputs=[h, norms, norm, values, up.weight, up.scales, up.biases],
        template=[
            ("T", dtype),
            ("TOKENS", tokens),
            ("HC", hc),
            ("DIMS", dims),
            ("LOW", low),
            ("GROUP", up.group_size),
            ("LANES", _LANES),
        ],
        grid=(32 * hc * (dims * _LANES // 32), 1, 1),
        threadgroup=(32 * hc, 1, 1),
        output_shapes=[(tokens, dims)],
        output_dtypes=[dtype],
    )[0]
    return (
        mixed.reshape(*lead, dims),
        h.reshape(streams.shape),
        None if gates is None else new_gates.reshape(*lead, hc),
    )
