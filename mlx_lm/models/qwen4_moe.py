# Copyright © 2026 Apple Inc.

"""Qwen4-MoE text model (hybrid linear attention + QSA + hyper connections + PLE)."""

from __future__ import annotations

import math
import os
import re
from dataclasses import dataclass, field
from functools import lru_cache, partial
from typing import Any, Dict, List, Optional, Union

import mlx.core as mx
import mlx.nn as nn
import numpy as np
from mlx.nn.layers.distributed import shard_inplace, sum_gradients
from mlx.utils import tree_map

from mlx_lm.kernels import hyper_connection
from mlx_lm.kernels.rms_norm import rms_norm
from mlx_lm.layers.attention import create_attention_mask
from mlx_lm.layers.common import swiglu
from mlx_lm.layers.distributed import gather_last_axis
from mlx_lm.layers.moe import SwitchGLU
from mlx_lm.layers.recurrent import gated_delta_update

from .base import BaseModelArgs
from .cache import ArraysCache
from .qwen4_qsa import (  # noqa: F401 (part of this module's interface)
    QSAQuantizedKVCache,
)
from .qwen4_qsa import (
    BatchQSAKVCache,
    QSAKVCache,
    Selection,
    attend,
    select_rows,
)


def _row_invariant_quantized_projection(linear, x: mx.array) -> mx.array:
    """Use decode-equivalent quantized reductions for each token row."""

    if (
        x.ndim == 3
        and x.shape[1] > 1
        and isinstance(linear, nn.QuantizedLinear)
        and "bias" not in linear
        and x.shape[-1] == linear.weight.shape[1] * 32 // linear.bits
    ):
        indices = mx.zeros((*x.shape[:2], 1), dtype=mx.int32)
        projected = mx.expand_dims(mx.contiguous(x), (-2, -3))
        return (
            mx.gather_qmm(
                projected,
                linear.weight[None],
                linear.scales[None],
                None if linear.biases is None else linear.biases[None],
                rhs_indices=indices,
                transpose=True,
                group_size=linear.group_size,
                bits=linear.bits,
                mode=linear.mode,
                sorted_indices=False,
            )
            .squeeze(-2)
            .squeeze(-2)
        )
    return linear(x)


class Qwen4LinearCache(ArraysCache):
    """Arrays cache with causal window updates and optional per-row lengths."""

    metadata_revision = 0

    def __init__(self, size: int = 2, left_padding=None):
        super().__init__(size, left_padding)

    def update_window(self, index, source, width, *, lengths=None):
        width = int(width)
        length = source.shape[1] - width
        if width < 0 or length < 0:
            raise ValueError("Invalid causal cache window width.")
        if lengths is None:
            state = mx.contiguous(source[:, length : length + width])
        else:
            positions = mx.clip(lengths, 0, length)[:, None] + mx.arange(width)
            positions = positions.reshape(*positions.shape, *([1] * (source.ndim - 2)))
            state = mx.take_along_axis(source, positions, axis=1)
        self.cache[index] = state
        return state

    def extract(self, idx):
        cache = type(self)(len(self.cache))
        cache.cache = [None if c is None else c[idx : idx + 1] for c in self.cache]
        if self.left_padding is not None:
            cache.left_padding = self.left_padding[idx : idx + 1]
        if self.lengths is not None:
            cache.lengths = self.lengths[idx : idx + 1]
        return cache

    def empty(self):
        return all(c is None for c in self.cache)


def _qwen4_cache_window_update(cache, index, source, width):
    """Window update that works on any ArraysCache (a serving engine may hand us a plain copy)."""
    lengths = getattr(cache, "lengths", None)
    width = int(width)
    length = source.shape[1] - width
    if length < 0:
        raise ValueError("Invalid causal cache window width.")
    if lengths is None:
        state = mx.contiguous(source[:, length : length + width])
    else:
        positions = mx.clip(lengths, 0, length)[:, None] + mx.arange(width)
        positions = positions.reshape(*positions.shape, *([1] * (source.ndim - 2)))
        state = mx.take_along_axis(source, positions, axis=1)
    cache[index] = state
    return state


def _create_qwen3_5_ssm_mask(h: mx.array, cache):
    if cache is None or not hasattr(cache, "make_mask"):
        return None
    lengths = getattr(cache, "lengths", None)
    left_padding = getattr(cache, "left_padding", None)
    max_left = 0
    if (
        isinstance(left_padding, mx.array)
        and left_padding.ndim > 0
        and left_padding.size > 0
    ):
        max_left = max(int(p) for p in left_padding.tolist())
    if max_left <= 0 and lengths is None:
        return None
    if (
        isinstance(lengths, mx.array)
        and lengths.ndim > 0
        and lengths.size > 0
        and min(int(v) for v in lengths.tolist()) >= h.shape[1]
    ):
        return None
    return cache.make_mask(h.shape[1])


# Decode gives the GPU this many layers at a time while Python builds the next ones.
_EVAL_EVERY = int(os.environ.get("MLX_LM_QWEN4_EVAL_EVERY", "4"))
_EVAL_MAX_TOKENS = 16


def _linear_row_cache(cache, row: int):
    """The states of one sequence of a batch, without the batch's padding data."""
    row_cache = type(cache)(len(cache.cache))
    row_cache.cache = [None if c is None else c[row : row + 1] for c in cache.cache]
    return row_cache


def _stack_linear_rows(cache, rows, layer) -> None:
    """Put the states of the sequences back into the batch cache."""
    if "ple" in layer:
        # A sequence that has no tokens yet has the context of an empty prompt.
        embedding = layer.ple.ple_embedding
        for row in rows:
            if row[3] is None:
                row[3] = embedding.empty_context(1)
    for index in range(len(cache.cache)):
        states = [row[index] for row in rows]
        known = next((s for s in states if s is not None), None)
        if known is not None:
            states = [mx.zeros_like(known) if s is None else s for s in states]
            cache[index] = mx.concatenate(states, axis=0)


class Qwen4RMSNorm(nn.Module):
    """Qwen4 RMSNorm, whose checkpoint weights are centered at zero."""

    def __init__(self, dim: int, group_size: int | None = None, eps: float = 1e-6):
        super().__init__()
        self.eps = eps
        self.group_size = group_size
        if group_size is not None and dim % group_size:
            raise ValueError(f"{dim=} must be divisible by {group_size=}")
        self.weight = mx.zeros(dim)

    def __call__(self, x: mx.array) -> mx.array:
        return rms_norm(
            x,
            self.weight,
            self.eps,
            self.group_size,
            use_kernel=not self.training,
        )


@partial(mx.compile, shapeless=True)
def _sigmoid_gated(x, gate):
    gate = mx.sigmoid(gate.astype(mx.float32))
    return (x.astype(mx.float32) * gate).astype(x.dtype)


@partial(mx.compile, shapeless=True)
def _silu_gated(x, gate):
    gate = nn.silu(gate.astype(mx.float32))
    return (x.astype(mx.float32) * gate).astype(x.dtype)


class Qwen4RMSNormGated(nn.Module):
    def __init__(self, dim: int, eps: float, activation: str):
        super().__init__()
        self.eps = eps
        self.activation = activation
        self.weight = mx.ones(dim)

    def __call__(self, x: mx.array, gate: mx.array) -> mx.array:
        gated = _sigmoid_gated if self.activation == "sigmoid" else _silu_gated
        return gated(mx.fast.rms_norm(x, self.weight, self.eps), gate)


def _compute_inv_freq(dim: int, base: float):
    return 1.0 / (base ** (mx.arange(0, dim, 2).astype(mx.float32) / dim))


def _yarn_inv_freq(dim, base, rope_parameters, max_position_embeddings):
    factor = float(rope_parameters["factor"])
    original_max = rope_parameters.get(
        "original_max_position_embeddings", max_position_embeddings
    )
    beta_fast = rope_parameters.get("beta_fast") or 32
    beta_slow = rope_parameters.get("beta_slow") or 1

    def get_mscale(scale, mscale=1):
        return 1.0 if scale <= 1 else 0.1 * mscale * math.log(scale) + 1.0

    attention_factor = rope_parameters.get("attention_factor")
    if attention_factor is None:
        mscale = rope_parameters.get("mscale")
        mscale_all_dim = rope_parameters.get("mscale_all_dim")
        if mscale and mscale_all_dim:
            attention_factor = get_mscale(factor, mscale) / get_mscale(
                factor, mscale_all_dim
            )
        else:
            attention_factor = get_mscale(factor)

    def correction_dim(num_rotations):
        return (dim * math.log(original_max / (num_rotations * 2 * math.pi))) / (
            2 * math.log(base)
        )

    low, high = correction_dim(beta_fast), correction_dim(beta_slow)
    if rope_parameters.get("truncate", True):
        low, high = math.floor(low), math.ceil(high)
    low, high = max(low, 0), min(high, dim - 1)
    if low == high:
        high += 0.001
    ramp = mx.clip((mx.arange(dim // 2, dtype=mx.float32) - low) / (high - low), 0, 1)
    extrapolation = 1 - ramp
    pos_freqs = base ** (mx.arange(0, dim, 2).astype(mx.float32) / dim)
    inv_freq = (1.0 / (factor * pos_freqs)) * (1 - extrapolation) + (
        1.0 / pos_freqs
    ) * extrapolation
    return inv_freq, float(attention_factor)


def _interleaved_position_selector(mrope_section, freq_dim):
    selector = [0] * freq_dim
    for dim, offset in enumerate((1, 2), start=1):
        for idx in range(offset, min(mrope_section[dim] * 3, freq_dim), 3):
            selector[idx] = dim
    return selector


class Qwen4RotaryEmbedding(nn.Module):
    """MRoPE rotary embedding with half-split rotation, computed in float32."""

    def __init__(
        self,
        dim: int,
        max_position_embeddings: int = 2048,
        base: float = 10000,
        mrope_section=None,
        rope_parameters=None,
    ):
        super().__init__()
        self.dim = dim
        self.max_position_embeddings = max_position_embeddings
        self.base = base
        self._mrope_section = list(mrope_section or [11, 11, 10])
        self.attention_scaling = 1.0
        self._text_rope = True
        self._inv_freq = _compute_inv_freq(dim, base)
        rope_type = (rope_parameters or {}).get("type") or (rope_parameters or {}).get(
            "rope_type"
        )
        if rope_type == "yarn":
            self._text_rope = False
            self._inv_freq, self.attention_scaling = _yarn_inv_freq(
                dim, base, rope_parameters, max_position_embeddings
            )
        self._position_selector = mx.array(
            _interleaved_position_selector(self._mrope_section, dim // 2),
            dtype=mx.int32,
        )
        mx.eval(self._inv_freq, self._position_selector)

    @property
    def inv_freq(self):
        return self._inv_freq

    def _angles(self, position_ids):
        if position_ids.ndim == 2:
            return position_ids.astype(mx.float32)[..., None] * self.inv_freq
        if position_ids.ndim == 3:
            positions = mx.take(position_ids, self._position_selector, axis=0)
            return positions.transpose(1, 2, 0).astype(mx.float32) * self.inv_freq
        raise ValueError(f"Unsupported position_ids rank {position_ids.ndim}")

    def apply_rotary(self, q, k, position_ids, *, unsqueeze_dim: int = 1):
        angle = self._angles(position_ids)
        cos = mx.cos(angle)
        sin = mx.sin(angle)
        if self.attention_scaling != 1.0:
            cos = cos * self.attention_scaling
            sin = sin * self.attention_scaling
        cos = mx.concatenate([cos, cos], axis=-1)
        sin = mx.concatenate([sin, sin], axis=-1)
        if unsqueeze_dim == 1:
            cos = cos[:, None, :, :]
            sin = sin[:, None, :, :]
        else:
            cos = mx.expand_dims(cos, axis=unsqueeze_dim)
            sin = mx.expand_dims(sin, axis=unsqueeze_dim)

        def apply(x):
            rotary_dim = cos.shape[-1]
            x_rot = x[..., :rotary_dim]
            x_pass = x[..., rotary_dim:]
            x_rot_f = x_rot.astype(mx.float32)
            half = rotary_dim // 2
            x1 = x_rot_f[..., :half]
            x2 = x_rot_f[..., half:]
            rotated = mx.concatenate([-x2, x1], axis=-1)
            out = (x_rot_f * cos + rotated * sin).astype(x.dtype)
            if x_pass.shape[-1] == 0:
                return out
            return mx.concatenate([out, x_pass], axis=-1)

        return apply(q), apply(k)

    def rotate(
        self,
        x: mx.array,
        offset: Union[int, mx.array],
        position_ids: Optional[mx.array] = None,
        *,
        step: int = 1,
    ) -> mx.array:
        """Rotate `x` [B, heads, L, d]. Its rows are at `position_ids`, or for text at
        `(offset + i) * step`, where `offset` is an int or has one entry per sequence.
        """
        if position_ids is None and self._text_rope:
            # One op instead of 15. All three parts of a text position are the same.
            return mx.fast.rope(
                x,
                self.dim,
                traditional=False,
                base=self.base,
                scale=float(step),
                offset=offset,
            )
        if position_ids is None:
            offset = mx.array(offset, dtype=mx.int32).reshape(-1, 1)
            position_ids = (offset + mx.arange(x.shape[2], dtype=mx.int32)) * step
        return self.apply_rotary(x, x, position_ids)[0]


@partial(mx.compile, shapeless=True)
def _conv_4(x0, x1, x2, x3, w0, w1, w2, w3):
    # Written out, this is one dispatch. A sum over an axis would be four.
    x = [v.astype(mx.float32) for v in (x0, x1, x2, x3)]
    out = x[0] * w0 + x[1] * w1 + x[2] * w2 + x[3] * w3
    return nn.silu(out.astype(x3.dtype))


@lru_cache(maxsize=None)
def _constant(size: int, value: float, dtype: mx.Dtype) -> mx.array:
    x = mx.full((size,), value, dtype=dtype)
    mx.eval(x)
    return x


class Qwen4GatedDeltaNet(nn.Module):
    def __init__(self, config):
        super().__init__()
        self.hidden_size = config.hidden_size
        self.num_v_heads = config.linear_num_value_heads
        self.num_k_heads = config.linear_num_key_heads
        self.head_k_dim = config.linear_key_head_dim
        self.head_v_dim = config.linear_value_head_dim
        self.key_dim = self.head_k_dim * self.num_k_heads
        self.value_dim = self.head_v_dim * self.num_v_heads
        if self.num_v_heads % self.num_k_heads != 0:
            raise ValueError(
                f"num_v_heads ({self.num_v_heads}) must be divisible by num_k_heads ({self.num_k_heads})"
            )

        self.conv_kernel_size = config.linear_conv_kernel_dim
        self.layer_norm_epsilon = config.rms_norm_eps

        self.conv_dim = self.key_dim * 2 + self.value_dim
        self.conv1d = nn.Conv1d(
            in_channels=self.conv_dim,
            out_channels=self.conv_dim,
            bias=False,
            kernel_size=self.conv_kernel_size,
            groups=self.conv_dim,
            padding=0,
        )

        self.in_proj_qkv = nn.Linear(
            self.hidden_size, self.key_dim * 2 + self.value_dim, bias=False
        )
        self.in_proj_z = nn.Linear(self.hidden_size, self.value_dim, bias=False)
        self.in_proj_b = nn.Linear(self.hidden_size, self.num_v_heads, bias=False)
        self.in_proj_a = nn.Linear(self.hidden_size, self.num_v_heads, bias=False)

        self.dt_bias = mx.ones(self.num_v_heads)

        A = mx.random.uniform(low=0, high=16, shape=(self.num_v_heads,))
        self.A_log = mx.log(A)

        self.norm = Qwen4RMSNormGated(
            self.head_v_dim,
            eps=self.layer_norm_epsilon,
            activation=config.output_gate_type or config.hidden_act,
        )

        self.out_proj = nn.Linear(self.value_dim, self.hidden_size, bias=False)
        self.sharding_group = None

    def _conv_step(self, state: mx.array, x: mx.array) -> mx.array:
        """silu of the causal convolution for one token `x` [B, 1, C] after `state`."""
        weight, cached = self.conv1d.weight, self.__dict__.get("_step_weights")
        if cached is None or cached[0] is not weight:
            rows = [weight[None, None, :, i, 0].astype(mx.float32) for i in range(4)]
            rows = [mx.contiguous(row) for row in rows]
            mx.eval(rows)
            cached = (weight, rows)
            object.__setattr__(self, "_step_weights", cached)
        return _conv_4(*mx.split(state, 3, axis=1), x, *cached[1])

    def _normalize_qk(self, q: mx.array, k: mx.array):
        # Transformers/FLA uses L2 normalization (epsilon after the sum), followed by the
        # usual 1/sqrt(head_dim) query scaling. That is an RMS norm times a constant.
        dims = q.shape[-1]
        q = mx.fast.rms_norm(q, _constant(dims, 1 / dims, q.dtype), 1e-6 / dims)
        k = mx.fast.rms_norm(k, _constant(dims, dims**-0.5, k.dtype), 1e-6 / dims)
        return q, k

    def _project_gates(self, inputs: mx.array):
        return (
            _row_invariant_quantized_projection(self.in_proj_b, inputs),
            _row_invariant_quantized_projection(self.in_proj_a, inputs),
        )

    def __call__(
        self,
        inputs: mx.array,
        mask: Optional[mx.array] = None,
        cache: Optional[Any] = None,
    ) -> mx.array:
        B, S, _ = inputs.shape
        if self.sharding_group is not None:
            inputs = sum_gradients(self.sharding_group)(inputs)
        mixed_qkv = self.in_proj_qkv(inputs)
        z = self.in_proj_z(inputs)
        b, a = self._project_gates(inputs)

        z = z.reshape(B, S, -1, self.head_v_dim)

        if cache is not None and cache[0] is not None:
            conv_state = cache[0]
            if conv_state.shape[0] != B:
                conv_state = mx.zeros(
                    (B, self.conv_kernel_size - 1, self.conv_dim),
                    dtype=inputs.dtype,
                )
        else:
            conv_state = mx.zeros(
                (B, self.conv_kernel_size - 1, self.conv_dim),
                dtype=inputs.dtype,
            )

        if mask is not None:
            if mask.shape[0] != B:
                mask = None
            else:
                mixed_qkv = mx.where(mask[..., None], mixed_qkv, 0)
        conv_input = mx.concatenate([conv_state, mixed_qkv], axis=1)
        if cache is not None:
            _qwen4_cache_window_update(cache, 0, conv_input, self.conv_kernel_size - 1)
        if (
            S == 1
            and self.conv_kernel_size == 4
            and self.conv1d.weight.dtype in (mx.bfloat16, mx.float16)
        ):
            conv_out = self._conv_step(conv_state, mixed_qkv)
        else:
            conv_out = nn.silu(self.conv1d(conv_input))

        q, k, v = [
            t.reshape(B, S, h, d)
            for t, h, d in zip(
                mx.split(conv_out, [self.key_dim, 2 * self.key_dim], -1),
                [self.num_k_heads, self.num_k_heads, self.num_v_heads],
                [self.head_k_dim, self.head_k_dim, self.head_v_dim],
            )
        ]

        q, k = self._normalize_qk(q, k)

        state = None if cache is None else cache[1]
        out, state = gated_delta_update(
            q,
            k,
            v,
            a,
            b,
            self.A_log,
            self.dt_bias,
            state,
            mask=mask,
            use_kernel=not self.training,
        )

        if cache is not None:
            cache[1] = mx.contiguous(state)
            cache.advance(S)

        out = self.norm(out, z)
        out = self.out_proj(out.reshape(B, S, -1))
        if self.sharding_group is not None:
            out = mx.distributed.all_sum(out, group=self.sharding_group)
        return out


@partial(mx.compile, shapeless=True)
def _gated_output(x, gate):
    return x * mx.sigmoid(gate)


class Qwen4QSAIndexer(nn.Module):
    """Select compressed key blocks using Qwen Sparse Attention scores."""

    def __init__(self, config, rotary_emb):
        super().__init__()
        self.n_heads = config.indexer_n_heads
        self.kv_heads = config.indexer_kv_heads
        self.head_dim = config.indexer_head_dim
        self.token_budget = config.indexer_budget
        self.compress_ratio = config.indexer_compress_ratio
        self.block_topk = self.token_budget // self.compress_ratio
        self.rotary_emb = rotary_emb
        self.index_qk_proj = nn.Linear(
            config.hidden_size,
            (self.n_heads + self.kv_heads) * self.head_dim,
            bias=False,
        )
        self.q_layernorm = Qwen4RMSNorm(self.head_dim, eps=config.rms_norm_eps)
        self.k_layernorm = Qwen4RMSNorm(self.head_dim, eps=config.rms_norm_eps)

    def project(self, hidden_states: mx.array) -> tuple[mx.array, mx.array]:
        """The index queries [B, heads, L, d] and the raw index keys [B, L, d]."""
        batch, length, _ = hidden_states.shape
        qk = self.index_qk_proj(hidden_states)
        qk = qk.reshape(batch, length, self.n_heads + self.kv_heads, self.head_dim)
        queries = self.q_layernorm(qk[:, :, : self.n_heads])
        return queries.transpose(0, 2, 1, 3), qk[:, :, self.n_heads]

    def _pool(self, raw_keys, first_block, positions):
        """The keys of complete blocks: the mean of their raw keys."""
        batch, rows, dims = raw_keys.shape
        blocks = raw_keys.reshape(batch, -1, self.compress_ratio, dims)
        keys = blocks.astype(mx.float32).mean(axis=2).astype(raw_keys.dtype)
        # A block has the position of its first token.
        keys = self.rotary_emb.rotate(
            self.k_layernorm(keys)[:, None],
            first_block,
            positions,
            step=self.compress_ratio,
        )
        return keys[:, 0]

    def select(
        self,
        queries: mx.array,
        raw_keys: mx.array,
        cache: QSAKVCache,
        position_ids: Optional[mx.array] = None,
    ) -> Optional[Selection]:
        """Add the raw keys to the index of `cache` and select what each query reads.

        None when the budget has space for all rows.
        """
        start = cache.index_offset
        cache.update_indexer(raw_keys, position_ids)
        keys = cache.block_keys(self.compress_ratio, self._pool)
        if cache.index_offset // self.compress_ratio <= self.block_topk:
            return None
        return select_rows(
            self.rotary_emb.rotate(queries, start, position_ids),
            keys,
            start,
            ratio=self.compress_ratio,
            topk=self.block_topk,
        )


class Qwen4Attention(nn.Module):
    def __init__(self, config):
        super().__init__()
        self.num_key_value_heads = config.num_key_value_heads
        self.num_attention_heads = config.num_attention_heads
        self.head_dim = config.head_dim
        self.scale = self.head_dim**-0.5

        self.q_proj = nn.Linear(
            config.hidden_size,
            self.num_attention_heads * self.head_dim * 2,
            bias=config.attention_bias,
        )
        self.k_proj = nn.Linear(
            config.hidden_size,
            self.num_key_value_heads * self.head_dim,
            bias=config.attention_bias,
        )
        self.v_proj = nn.Linear(
            config.hidden_size,
            self.num_key_value_heads * self.head_dim,
            bias=config.attention_bias,
        )
        self.o_proj = nn.Linear(
            self.num_attention_heads * self.head_dim,
            config.hidden_size,
            bias=config.attention_bias,
        )

        self.q_norm = Qwen4RMSNorm(self.head_dim, eps=config.rms_norm_eps)
        self.k_norm = Qwen4RMSNorm(self.head_dim, eps=config.rms_norm_eps)

        self.rotary_emb = Qwen4RotaryEmbedding(
            int(self.head_dim * config.rope_parameters["partial_rotary_factor"]),
            max_position_embeddings=config.max_position_embeddings,
            base=config.rope_parameters["rope_theta"],
            mrope_section=config.rope_parameters["mrope_section"],
            rope_parameters=config.rope_parameters,
        )
        self.indexer = Qwen4QSAIndexer(config, self.rotary_emb)
        self.sharding_group = None

    def _attend(self, parts, cache, mask, position_ids):
        """Add the new rows to one cache and let their queries read it."""
        if not isinstance(cache, QSAKVCache):
            name = type(cache).__name__
            raise TypeError(f"Qwen4 attention needs a QSA cache, not {name}.")
        if cache.index_offset != cache.offset:
            # The index selects rows of the keys and values by their number.
            raise ValueError(
                f"The QSA cache has {cache.offset} rows, but {cache.index_offset} in its index."
            )
        queries, keys, values, index_queries, index_keys = parts
        selection = self.indexer.select(index_queries, index_keys, cache, position_ids)
        if selection is None:
            # Nothing reads the index yet: tie it to the keys, or its graph grows.
            keys = mx.depends(keys, cache.pending())
        cache.append(keys, values)
        return attend(
            queries, cache, selection, self.scale, mask, fused=not self.training
        )

    def __call__(
        self,
        x: mx.array,
        mask: Optional[mx.array] = None,
        cache: Optional[Any] = None,
        position_ids: Optional[mx.array] = None,
    ) -> mx.array:
        if self.sharding_group is not None:
            x = sum_gradients(self.sharding_group)(x)
        B, L, _ = x.shape
        if cache is None:
            cache = QSAKVCache()
        rows = cache.rows if isinstance(cache, BatchQSAKVCache) else [cache]
        if isinstance(cache, BatchQSAKVCache) and cache.padded:
            raise ValueError("Read a padded batch one sequence at a time.")

        queries, gate = mx.split(
            self.q_proj(x).reshape(B, L, self.num_attention_heads, -1), 2, axis=-1
        )
        gate = gate.reshape(B, L, -1)
        keys = self.k_proj(x).reshape(B, L, self.num_key_value_heads, -1)
        values = self.v_proj(x).reshape(B, L, self.num_key_value_heads, -1)
        queries = self.q_norm(queries).transpose(0, 2, 1, 3)
        keys = self.k_norm(keys).transpose(0, 2, 1, 3)
        values = values.transpose(0, 2, 1, 3)

        offset = rows[0].offset if len(rows) == 1 else cache.offset
        queries = self.rotary_emb.rotate(queries, offset, position_ids)
        keys = self.rotary_emb.rotate(keys, offset, position_ids)
        parts = (queries, keys, values, *self.indexer.project(x))

        if len(rows) == 1:
            out = self._attend(parts, rows[0], mask, position_ids)
        else:
            outs = []
            for r, row in enumerate(rows):
                ids = position_ids
                if ids is not None:
                    ids = ids[..., r : r + 1, :]
                part = [p[r : r + 1] for p in parts]
                outs.append(self._attend(part, row, mask, ids))
            out = mx.concatenate(outs, axis=0)

        out = out.transpose(0, 2, 1, 3).reshape(B, L, -1)
        out = self.o_proj(_gated_output(out, gate))
        if self.sharding_group is not None:
            out = mx.distributed.all_sum(out, group=self.sharding_group)
        return out


class Qwen4GatedResidual(nn.Module):
    def __init__(self, config, use_combine: bool = True):
        super().__init__()
        self.hc_count = config.hc_count
        self.hidden_size = config.hidden_size
        hc_hidden_size = self.hc_count * self.hidden_size
        self.hc_norm = Qwen4RMSNorm(
            hc_hidden_size,
            group_size=self.hidden_size,
            eps=config.rms_norm_eps,
        )
        self.input_mix_weight_down = nn.Linear(
            hc_hidden_size, config.hc_lowrank, bias=False
        )
        self.input_mix_weight_up = nn.Linear(
            config.hc_lowrank, hc_hidden_size, bias=False
        )
        if use_combine:
            self.block_inject_weight = nn.Linear(
                hc_hidden_size, self.hc_count, bias=False
            )

    def mix(self, streams: mx.array, pending=None):
        """The input of a block, the streams, and the gates for the block's output.

        ``pending`` is the output of the block before with its gates, to add first.
        """
        if self._fused(streams):
            return hyper_connection.mix(
                streams,
                pending,
                self.hc_count,
                self.hc_norm.weight,
                self.hc_norm.eps,
                self.input_mix_weight_down,
                self.input_mix_weight_up,
                self.block_inject_weight,
            )
        if pending is not None:
            streams = _inject(streams, *pending)
        return self(streams)

    def _fused(self, streams: mx.array) -> bool:
        if (
            streams.size > hyper_connection.MAX_TOKENS * streams.shape[-1]
            or self.training
            or "block_inject_weight" not in self
        ):
            return False
        # The weights can change (loading, quantization), so remember for which it was.
        weight, checked = self.input_mix_weight_down.weight, self.__dict__.get(
            "_checked"
        )
        if checked is None or checked[0] is not weight:
            fused = hyper_connection.supports(
                streams.dtype,
                self.hc_count,
                self.hidden_size,
                self.input_mix_weight_down.weight.shape[0],
                self.input_mix_weight_down,
                self.input_mix_weight_up,
                self.block_inject_weight,
            )
            checked = (weight, fused)
            object.__setattr__(self, "_checked", checked)
        return checked[1]

    def __call__(self, hyper_input: mx.array):
        normed = self.hc_norm(hyper_input)
        activate, mix_streams, injection_gate = _qwen4_hyper_pointwise(
            self.hc_count, self.hidden_size
        )
        mix = activate(self.input_mix_weight_down(normed))
        mixed_input = mix_streams(self.input_mix_weight_up(mix), normed)
        if "block_inject_weight" not in self:
            return mixed_input
        injection = _row_invariant_quantized_projection(
            self.block_inject_weight, normed
        )
        injection_weights = injection_gate(injection)
        return mixed_input, hyper_input, injection_weights


@mx.compile
def _add_gated(streams, output, gates):
    return streams + output * gates


def _inject(streams: mx.array, output: mx.array, gates: mx.array) -> mx.array:
    """Add the output of a block to the residual streams."""
    split = streams.reshape(*gates.shape, -1)
    added = _add_gated(split, output[..., None, :], gates[..., None])
    return added.reshape(streams.shape)


@lru_cache(maxsize=None)
def _qwen4_hyper_pointwise(hc_count: int, hidden_size: int):
    @mx.compile
    def activate(projected):
        return nn.silu(projected / hc_count)

    @mx.compile
    def mix_streams(projected, normed):
        mix = mx.sigmoid(projected).reshape(
            *projected.shape[:-1], hc_count, hidden_size
        )
        streams = normed.reshape(*normed.shape[:-1], hc_count, hidden_size)
        return mx.mean(mix * streams, axis=-2)

    @mx.compile
    def injection_gate(projected):
        return 2 * mx.sigmoid(projected / hc_count)

    return activate, mix_streams, injection_gate


class Qwen4MLP(nn.Module):
    def __init__(self, dim, hidden_dim):
        super().__init__()
        self.gate_proj = nn.Linear(dim, hidden_dim, bias=False)
        self.down_proj = nn.Linear(hidden_dim, dim, bias=False)
        self.up_proj = nn.Linear(dim, hidden_dim, bias=False)

    def __call__(self, x) -> mx.array:
        return self.down_proj(swiglu(self.gate_proj(x), self.up_proj(x)))


@partial(mx.compile, shapeless=True)
def _shared_scaled(y, gate):
    return mx.sigmoid(gate) * y


class Qwen4SparseMoeBlock(nn.Module):
    def __init__(self, args):
        super().__init__()
        dim = args.hidden_size
        intermediate_size = args.moe_intermediate_size
        shared_expert_intermediate_size = args.shared_expert_intermediate_size

        self.num_experts = num_experts = args.num_experts
        self.top_k = args.num_experts_per_tok
        self.norm_topk_prob = args.norm_topk_prob

        self.gate = nn.Linear(dim, num_experts, bias=False)
        self.switch_mlp = SwitchGLU(dim, intermediate_size, num_experts)

        self.shared_expert = Qwen4MLP(dim, shared_expert_intermediate_size)
        self.shared_expert_gate = nn.Linear(dim, 1, bias=False)
        self.sharding_group = None

    def __call__(self, x: mx.array) -> mx.array:
        if self.sharding_group is not None:
            x = sum_gradients(self.sharding_group)(x)
        gates = self.gate(x)
        k = self.top_k
        inds = mx.argpartition(gates, kth=-k, axis=-1)[..., -k:]
        inds = mx.stop_gradient(inds)
        if self.norm_topk_prob:
            # The normalized probabilities of the k best are the softmax of only these.
            scores = mx.take_along_axis(gates, inds, axis=-1)
            scores = mx.softmax(scores, axis=-1, precise=True)
        else:
            scores = mx.softmax(gates, axis=-1, precise=True)
            scores = mx.take_along_axis(scores, inds, axis=-1)

        y = self.switch_mlp(x, inds)
        shared_y = _shared_scaled(
            self.shared_expert(x),
            _row_invariant_quantized_projection(self.shared_expert_gate, x),
        )
        y = mx.addmm(shared_y[..., None, :], scores[..., None, :], y).squeeze(-2)
        if self.sharding_group is not None:
            y = mx.distributed.all_sum(y, group=self.sharding_group)
        return y


_MASK64 = (1 << 64) - 1
_SPLITMIX_GAMMA = 0x9E3779B97F4A7C15
_SPLITMIX_M1 = 0xBF58476D1CE4E5B9
_SPLITMIX_M2 = 0x94D049BB133111EB
_PRIME_1 = 10007


def _splitmix64(value: int) -> int:
    value = (value + _SPLITMIX_GAMMA) & _MASK64
    value = ((value ^ (value >> 30)) * _SPLITMIX_M1) & _MASK64
    value = ((value ^ (value >> 27)) * _SPLITMIX_M2) & _MASK64
    return (value ^ (value >> 31)) & _MASK64


def _build_layer_multipliers(
    unigram_vocab_size: int, ngram_size: int, ple_layer_index: int, seed: int
):
    max_long = (1 << 63) - 1
    multiplier_max = max_long // max(unigram_vocab_size, 1)
    half_bound = max(1, multiplier_max // 2)
    base_seed = seed + _PRIME_1 * ple_layer_index
    multipliers = []
    for index in range(ngram_size):
        value = (base_seed + _SPLITMIX_GAMMA * (index + 1)) & _MASK64
        multipliers.append(2 * (_splitmix64(value) % half_bound) + 1)
    return mx.array(multipliers, dtype=mx.int64)


def _is_prime(value: int) -> bool:
    if value < 2:
        return False
    if value % 2 == 0:
        return value == 2
    for divisor in range(3, math.isqrt(value) + 1, 2):
        if value % divisor == 0:
            return False
    return True


def _find_nth_prime_after(start: int, count: int) -> int:
    prime = start
    for _ in range(count):
        prime += 1
        while not _is_prime(prime):
            prime += 1
    return prime


class ShardedEmbedding(nn.Module):
    """Embedding kept in checkpoint-sized row shards to avoid a large join."""

    def __init__(self, num_embeddings: int, dims: int, num_shards: int):
        super().__init__()
        if num_shards <= 0 or num_shards > num_embeddings:
            raise ValueError("num_shards must be in [1, num_embeddings]")
        base, remainder = divmod(num_embeddings, num_shards)
        self.shard_sizes = tuple(
            base + (1 if index < remainder else 0) for index in range(num_shards)
        )
        self.shards = [nn.Embedding(size, dims) for size in self.shard_sizes]
        self.dims = dims

    @property
    def shard_offsets(self) -> np.ndarray:
        offsets = self.__dict__.get("_offsets")
        if offsets is None:
            offsets = np.concatenate([[0], np.cumsum(self.shard_sizes)]).astype(
                np.int64
            )
            object.__setattr__(self, "_offsets", offsets)
        return offsets

    def __call__(self, indices) -> mx.array:
        """The rows of `indices`, an array on the host or an MLX array (then it waits)."""
        indices = np.asarray(indices).astype(np.int64)
        flat, offsets = indices.reshape(-1), self.shard_offsets
        if not flat.size:
            return mx.zeros((*indices.shape, self.dims), self._dtype())
        if flat.min() < 0 or flat.max() >= offsets[-1]:
            raise IndexError("embedding index is outside the sharded vocabulary")

        # Read shard by shard, then put the rows back into the order of `indices`.
        shard_of = np.searchsorted(offsets, flat, side="right") - 1
        order = np.argsort(shard_of, kind="stable")
        shards, starts = np.unique(shard_of[order], return_index=True)
        local = (flat - offsets[shard_of])[order].astype(np.int32)
        parts = [
            self.shards[int(shard)](mx.array(rows))
            for shard, rows in zip(shards, np.split(local, starts[1:]))
        ]
        values = parts[0]
        if len(parts) > 1:
            place = np.empty(flat.size, dtype=np.int32)
            place[order] = np.arange(flat.size, dtype=np.int32)
            values = mx.concatenate(parts, axis=0)[mx.array(place)]
        return values.reshape(*indices.shape, self.dims)

    def _dtype(self):
        shard = self.shards[0]
        return shard.scales.dtype if "scales" in shard else shard.weight.dtype


class Qwen4NGramEmbedding(nn.Module):
    def __init__(
        self,
        config,
        embedding_dim: int,
        layer_idx: int,
        ple_layer_index: int,
    ):
        super().__init__()
        self.layer_idx = layer_idx
        self.ngram_size = config.ngram_size
        self.context_len = self.ngram_size - 1
        self.heads_per_ngram = config.heads_per_ngram
        self.ngram_heads = self.context_len * self.heads_per_ngram
        self.ple_layer_index = ple_layer_index
        self.unigram_vocab_size = config.vocab_size
        self.seed = config.seed
        eos = config.eos_token_id
        self.eos_token_id = eos[0] if isinstance(eos, list) else eos

        head_vocab_sizes = []
        head_offsets = []
        total_vocab_size = 0
        for head_idx in range(self.ngram_heads):
            global_head_idx = ple_layer_index * self.ngram_heads + head_idx
            size = _find_nth_prime_after(
                config.ngram_vocab_size_base - 1, global_head_idx + 1
            )
            head_vocab_sizes.append(size)
            head_offsets.append(total_vocab_size)
            total_vocab_size += size

        self.layer_multipliers = _build_layer_multipliers(
            self.unigram_vocab_size,
            self.ngram_size,
            ple_layer_index,
            self.seed,
        )
        self.ngram_heads_vocab_sizes = mx.array(head_vocab_sizes, dtype=mx.int64)
        self.ngram_heads_offsets = mx.array(head_offsets, dtype=mx.int64)
        divisor = config.make_ngram_vocab_size_divisible_by
        padded_vocab_size = math.ceil(total_vocab_size / divisor) * divisor
        self.ngram_embedding = ShardedEmbedding(
            padded_vocab_size,
            embedding_dim // self.ngram_heads,
            config.split_ngram_parts,
        )

    def _host_tables(self):
        """The hash constants as numpy arrays. They are parameters: the checkpoint has them."""
        source = (
            self.layer_multipliers,
            self.ngram_heads_vocab_sizes,
            self.ngram_heads_offsets,
        )
        cached = self.__dict__.get("_tables")
        if cached is None or any(a is not b for a, b in zip(cached[0], source)):
            tables = tuple(np.array(x).astype(np.int64) for x in source)
            cached = (source, tables)
            object.__setattr__(self, "_tables", cached)
        return cached[1]

    def empty_context(self, batch: int) -> mx.array:
        """The tokens before the start of a prompt."""
        return mx.full((batch, self.context_len), self.eos_token_id, dtype=mx.int64)

    def _shift_right_ignore_eos(self, token_ids: np.ndarray, shift: int) -> np.ndarray:
        """The token `shift` places before each one, or EOS if an EOS is in between."""
        if shift == 0:
            return token_ids
        positions = np.arange(token_ids.shape[1])
        eos_positions = np.where(token_ids == self.eos_token_id, positions, -1)
        previous_eos = np.maximum.accumulate(eos_positions, axis=1)
        previous_eos = np.concatenate(
            [np.full((len(token_ids), 1), -1), previous_eos[:, :-1]], axis=1
        )
        shifted = token_ids[:, np.maximum(positions - shift, 0)]
        valid = (positions - previous_eos - 1 >= shift) & (positions >= shift)
        return np.where(valid, shifted, self.eos_token_id)

    def ngram_rows(self, token_history: np.ndarray) -> np.ndarray:
        """The table rows [B, L, heads] of a history of tokens [B, L]."""
        multipliers, sizes, offsets = self._host_tables()
        shifted = [
            self._shift_right_ignore_eos(token_history, shift)
            for shift in range(self.ngram_size)
        ]
        blocks = []
        # The hash is the int64 arithmetic of the reference, with its wrap-around.
        with np.errstate(over="ignore"):
            mixed = shifted[0] * multipliers[0]
            for position in range(1, self.ngram_size):
                mixed = np.bitwise_xor(mixed, shifted[position] * multipliers[position])
                start = (position - 1) * self.heads_per_ngram
                heads = slice(start, start + self.heads_per_ngram)
                blocks.append(mixed[..., None] % sizes[heads] + offsets[heads])
        return np.concatenate(blocks, axis=-1)

    def __call__(self, input_ids: mx.array, cache: Optional[ArraysCache]):
        """The n-gram features of each token. This waits for the tokens on the host."""
        tokens = np.array(input_ids).astype(np.int64)
        batch, length = tokens.shape
        context = None if cache is None else cache[3]
        if context is None:
            context = np.full((batch, self.context_len), self.eos_token_id, np.int64)
        history = np.concatenate([np.array(context).astype(np.int64), tokens], axis=1)
        if cache is not None:
            keep = np.arange(length, length + self.context_len)[None]
            lengths = getattr(cache, "lengths", None)
            if lengths is not None:
                real = np.clip(np.array(lengths), 0, length)[:, None]
                keep = real + np.arange(self.context_len)[None]
            keep = np.broadcast_to(keep, (batch, self.context_len))
            cache[3] = mx.array(np.take_along_axis(history, keep, axis=1))

        rows = self.ngram_rows(history)[:, -length:]
        embeddings = self.ngram_embedding(rows)
        return embeddings.reshape(*embeddings.shape[:-2], -1)


class Qwen4PLELayer(nn.Module):
    def __init__(self, config, layer_idx: int, ple_layer_index: int):
        super().__init__()
        self.hidden_size = config.hidden_size
        self.hc_count = config.hc_count
        hc_hidden_size = self.hidden_size * self.hc_count
        self.ple_embedding = Qwen4NGramEmbedding(
            config, config.ple_embed_dim, layer_idx, ple_layer_index
        )
        self.key_proj = nn.Linear(config.ple_embed_dim, hc_hidden_size, bias=False)
        self.value_proj = nn.Linear(config.ple_embed_dim, self.hidden_size, bias=False)
        self.norm_key = Qwen4RMSNorm(
            hc_hidden_size,
            group_size=self.hidden_size,
            eps=config.rms_norm_eps,
        )
        self.norm_query = Qwen4RMSNorm(
            hc_hidden_size,
            group_size=self.hidden_size,
            eps=config.rms_norm_eps,
        )
        self.norm_conv = Qwen4RMSNorm(
            hc_hidden_size,
            group_size=self.hidden_size,
            eps=config.rms_norm_eps,
        )
        self.conv_dilation = config.ngram_size
        self.short_conv_state_len = (
            config.ple_conv_kernel_size - 1
        ) * self.conv_dilation
        self.conv1d = nn.Conv1d(
            hc_hidden_size,
            hc_hidden_size,
            kernel_size=config.ple_conv_kernel_size,
            dilation=self.conv_dilation,
            groups=hc_hidden_size,
            bias=False,
        )

    def _short_conv(self, x: mx.array, cache: Optional[ArraysCache]):
        batch = x.shape[0]
        if cache is not None and cache[2] is not None:
            state = cache[2]
        else:
            state = mx.zeros(
                (batch, self.short_conv_state_len, x.shape[-1]), dtype=x.dtype
            )
        conv_input = mx.concatenate([state, x], axis=1)
        if cache is not None:
            _qwen4_cache_window_update(cache, 2, conv_input, self.short_conv_state_len)
        return nn.silu(self.conv1d(conv_input))

    def __call__(
        self,
        hidden_states: mx.array,
        input_ids: mx.array,
        cache: Optional[ArraysCache],
        mask: Optional[mx.array],
    ):
        embeddings = self.ple_embedding(input_ids, cache)
        keys = self.norm_key(self.key_proj(embeddings)).reshape(
            *hidden_states.shape[:-1], self.hc_count, self.hidden_size
        )
        values = self.value_proj(embeddings)
        queries = self.norm_query(hidden_states).reshape(
            *hidden_states.shape[:-1], self.hc_count, self.hidden_size
        )
        gate = mx.sum(keys * queries, axis=-1, keepdims=True) / math.sqrt(
            self.hidden_size
        )
        gate = mx.sign(gate) * mx.sqrt(mx.maximum(mx.abs(gate), 1e-6))
        gated_values = mx.sigmoid(gate) * values[..., None, :]
        gated_values = gated_values.reshape(*hidden_states.shape)
        normed = self.norm_conv(gated_values)
        if mask is not None and isinstance(mask, mx.array) and mask.ndim == 2:
            gated_values = mx.where(mask[..., None], gated_values, 0)
            normed = mx.where(mask[..., None], normed, 0)
        return gated_values + self._short_conv(normed, cache)


class Qwen4DecoderLayer(nn.Module):
    mlp_class = Qwen4SparseMoeBlock

    def __init__(self, config, layer_idx: int):
        super().__init__()
        self.layer_type = config.layer_types[layer_idx]
        self.is_linear = self.layer_type == "linear_attention"
        if self.is_linear:
            self.linear_attn = Qwen4GatedDeltaNet(config)
        else:
            self.self_attn = Qwen4Attention(config)
        self.mlp = self.mlp_class(config)
        ple_index = (
            config.ple_layer_ids.index(layer_idx + 1)
            if layer_idx + 1 in config.ple_layer_ids
            else None
        )
        if ple_index is not None:
            self.ple = Qwen4PLELayer(config, layer_idx, ple_index)
        self.attn_hyper_connection = Qwen4GatedResidual(config)
        self.mlp_hyper_connection = Qwen4GatedResidual(config)

    def __call__(
        self,
        hidden_states: mx.array,
        input_ids: mx.array,
        mask: Optional[mx.array],
        cache: Optional[Any],
        position_ids: Optional[mx.array],
    ):
        if "ple" in self:
            hidden_states = hidden_states + self.ple(
                hidden_states, input_ids, cache, mask
            )

        mixed, streams, gates = self.attn_hyper_connection.mix(hidden_states)
        if self.is_linear:
            branch = self.linear_attn(mixed, mask=mask, cache=cache)
        else:
            branch = self.self_attn(
                mixed, mask=mask, cache=cache, position_ids=position_ids
            )
        mixed, streams, gates = self.mlp_hyper_connection.mix(streams, (branch, gates))
        return _inject(streams, self.mlp(mixed), gates)


class Qwen4Model(nn.Module):
    decoder_layer_class = Qwen4DecoderLayer

    def __init__(self, config):
        super().__init__()
        self.args = config
        self.embed_tokens = nn.Embedding(config.vocab_size, config.hidden_size)
        self.layers = [
            self.decoder_layer_class(config, layer_idx)
            for layer_idx in range(config.num_hidden_layers)
        ]
        self.hyper_connection_mixer = Qwen4GatedResidual(config, use_combine=False)
        self.ssm_idx = next(
            (i for i, layer in enumerate(self.layers) if layer.is_linear), 0
        )
        self.fa_idx = next(
            (i for i, layer in enumerate(self.layers) if not layer.is_linear), 0
        )
        self.ple_idx = next(
            (i for i, layer in enumerate(self.layers) if "ple" in layer), 0
        )

    def _read_rows(self, inputs, embeds, mask, cache, position_ids):
        """Read a batch of prompts one sequence at a time, without its padding."""
        length = embeds.shape[1]
        outs, row_caches = [], []
        for row, (start, stop) in enumerate(cache[self.fa_idx].spans(length)):
            row_cache = [
                (
                    None
                    if c is None
                    else (
                        c.rows[row]
                        if isinstance(c, BatchQSAKVCache)
                        else _linear_row_cache(c, row)
                    )
                )
                for c in cache
            ]
            row_caches.append(row_cache)
            if start == stop:
                outs.append(mx.zeros_like(embeds[row : row + 1]))
                continue
            row_mask, row_ids = mask, position_ids
            if isinstance(mask, mx.array) and mask.ndim == 2:
                row_mask = mask[row : row + 1, start:stop]
            if position_ids is not None:
                row_ids = position_ids[..., row : row + 1, start:stop]
            out = self(
                inputs[row : row + 1, start:stop],
                inputs_embeds=embeds[row : row + 1, start:stop],
                mask=row_mask,
                cache=row_cache,
                position_ids=row_ids,
            )
            if stop - start < length:
                out = mx.pad(out, [(0, 0), (start, length - stop), (0, 0)])
            outs.append(out)

        for index, c in enumerate(cache):
            if c is None:
                continue
            if not isinstance(c, BatchQSAKVCache):
                rows = [row_cache[index] for row_cache in row_caches]
                _stack_linear_rows(c, rows, self.layers[index])
            c.advance(length)
        return mx.concatenate(outs, axis=0)

    def __call__(
        self,
        inputs: mx.array,
        inputs_embeds: Optional[mx.array] = None,
        mask: Optional[mx.array] = None,
        cache=None,
        position_ids: Optional[mx.array] = None,
    ):
        hidden_states = (
            self.embed_tokens(inputs) if inputs_embeds is None else inputs_embeds
        )
        if cache is None:
            cache = [None] * len(self.layers)

        fa_cache = cache[self.fa_idx]
        if isinstance(fa_cache, BatchQSAKVCache) and fa_cache.padded:
            return self._read_rows(inputs, hidden_states, mask, cache, position_ids)

        hidden_states = mx.tile(hidden_states, (1, 1, self.args.hc_count))
        fa_mask = create_attention_mask(hidden_states, fa_cache)
        ssm_mask = _create_qwen3_5_ssm_mask(hidden_states, cache[self.ssm_idx])
        if mask is not None and isinstance(mask, mx.array) and mask.ndim == 2:
            ssm_mask = mask

        # The n-gram layer waits for the last token on the host. So nothing of this step
        # can be queued ahead, and the GPU would be idle while the graph is built: give
        # it the first layers early. (To queue a step behind a running one is worse: MLX
        # then copies the full key and value buffers for each write.)
        early = 0
        if (
            _EVAL_EVERY
            and hidden_states.shape[1] <= _EVAL_MAX_TOKENS
            and cache[0] is not None
            and not self.training
        ):
            early = self.ple_idx

        for index, (layer, layer_cache) in enumerate(zip(self.layers, cache)):
            layer_mask = ssm_mask if layer.is_linear else fa_mask
            hidden_states = layer(
                hidden_states,
                inputs,
                mask=layer_mask,
                cache=layer_cache,
                position_ids=position_ids,
            )
            if early and index >= early and (index - early) % _EVAL_EVERY == 0:
                mx.async_eval(hidden_states)
        return self.hyper_connection_mixer(hidden_states)


# ---------------------------------------------------------------------------
# Checkpoint sanitization


_EXPERT_WEIGHT_SUFFIXES = (
    "weight",
    "scales",
    "biases",
    "weight_scale_2",
    "weight_global_scale",
)
_GLOBAL_SCALE_SUFFIXES = ("weight_scale_2", "weight_global_scale")


def _expert_scale_rows(scale, shape):
    if scale.size == 1:
        scale = scale.reshape(())
    else:
        scale = scale.reshape(*shape[:-1], -1)
    return mx.broadcast_to(scale, shape)


def _expand_expert_scales(weights, prefixes):
    for prefix in prefixes:
        for suffix in _GLOBAL_SCALE_SUFFIXES:
            key = f"{prefix}.{suffix}"
            if key in weights:
                weights[key] = _expert_scale_rows(
                    weights[key], weights[f"{prefix}.weight"].shape[:-1]
                )


def _stack_expert_projection(weights, source, projection, target, num_experts):
    for suffix in (*_EXPERT_WEIGHT_SUFFIXES, "bias"):
        if f"{source}.0.{projection}.{suffix}" in weights:
            weights[f"{target}.{suffix}"] = mx.stack(
                [
                    weights.pop(f"{source}.{i}.{projection}.{suffix}")
                    for i in range(num_experts)
                ]
            )


def _split_expert_projection(weights, source, targets):
    weight_key = f"{source}.weight"
    if source in weights:
        weights[weight_key] = weights.pop(source)
    if weight_key not in weights:
        return
    if weights[weight_key].ndim != 3:
        raise ValueError(
            f"{source} has shape {weights[weight_key].shape}; expected "
            "[num_experts, output_rows, input_columns]"
        )
    shape = weights[weight_key].shape[:-1]
    for suffix in (*_EXPERT_WEIGHT_SUFFIXES, "bias"):
        key = f"{source}.{suffix}"
        if key not in weights:
            continue
        value = weights.pop(key)
        if suffix in _GLOBAL_SCALE_SUFFIXES:
            value = _expert_scale_rows(value, shape)
        axis = -1 if suffix in (*_GLOBAL_SCALE_SUFFIXES, "bias") else -2
        parts = mx.split(value, len(targets), axis=axis)
        for target, part in zip(targets, parts):
            weights[f"{target}.{suffix}"] = mx.contiguous(part)


def _move_expert_projection(weights, source, target):
    for suffix in (*_EXPERT_WEIGHT_SUFFIXES, "bias"):
        key = (
            source if suffix == "weight" and source in weights else f"{source}.{suffix}"
        )
        if key in weights:
            weights[f"{target}.{suffix}"] = weights.pop(key)


_EXPERT_WEIGHT_RE = re.compile(
    r"^(.*\.layers\.\d+\.mlp)\.experts\.(\d+)\."
    r"(gate_proj|up_proj|down_proj)\.weight$"
)
_PLE_SCALE_SUFFIX = ".ple.ple_embedding.ngram_embedding.weight_scale"
_NGRAM_SHARD_RE = re.compile(r"\.ngram_embedding\.shard_(\d+)(?=\.)")


def _dequantize_fp8_weight(
    weight: mx.array, scale_inv: mx.array, block_size: int = 128
):
    if weight.dtype != mx.uint8 or weight.ndim != 2:
        raise ValueError(
            "Fine-grained FP8 weights must be 2D E4M3 bytes loaded as "
            f"uint8; got dtype={weight.dtype}, shape={weight.shape}."
        )
    rows, cols = weight.shape
    expected_scale_shape = (
        (rows + block_size - 1) // block_size,
        (cols + block_size - 1) // block_size,
    )
    if scale_inv.shape != expected_scale_shape:
        raise ValueError(
            "Fine-grained FP8 scale shape does not match its weight: "
            f"weight={weight.shape}, scales={scale_inv.shape}, "
            f"expected={expected_scale_shape}."
        )
    pad_rows = (-rows) % block_size
    pad_cols = (-cols) % block_size
    decoded = mx.from_fp8(weight, dtype=mx.bfloat16)
    if pad_rows or pad_cols:
        decoded = mx.pad(decoded, ((0, pad_rows), (0, pad_cols)))
    decoded = decoded.reshape(
        (rows + pad_rows) // block_size,
        block_size,
        (cols + pad_cols) // block_size,
        block_size,
    )
    decoded = (decoded * scale_inv[:, None, :, None]).reshape(
        rows + pad_rows, cols + pad_cols
    )
    return decoded[:rows, :cols]


def _convert_fp8_weights(weights: dict[str, mx.array]):
    from collections import defaultdict

    has_fp8_experts = any(
        _EXPERT_WEIGHT_RE.match(key)
        and (
            f"{key}_scale_inv" in weights
            or f"{key[: -len('.weight')]}.scales" in weights
        )
        for key in weights
    )
    has_fp8_ple = any(key.endswith(_PLE_SCALE_SUFFIX) for key in weights)
    if not (has_fp8_experts or has_fp8_ple):
        return weights

    converted = dict(weights)
    expert_groups = defaultdict(lambda: defaultdict(dict))
    for key in list(converted):
        match = _EXPERT_WEIGHT_RE.match(key)
        if match is None:
            continue
        prefix, expert, projection = match.groups()
        scale_inv_key = f"{key}_scale_inv"
        parameter_prefix = key[: -len(".weight")]
        scale_key = f"{parameter_prefix}.scales"
        if scale_inv_key in converted:
            expert_groups[prefix][projection][int(expert)] = {
                "dense": _dequantize_fp8_weight(
                    converted.pop(key), converted.pop(scale_inv_key)
                )
            }
        elif scale_key in converted:
            parameters = {
                "weight": converted.pop(key),
                "scales": converted.pop(scale_key),
            }
            bias_key = f"{parameter_prefix}.biases"
            if bias_key in converted:
                parameters["biases"] = converted.pop(bias_key)
            expert_groups[prefix][projection][int(expert)] = parameters
        else:
            raise ValueError(f"Missing FP8 scale for expert tensor {key!r}.")

    for prefix, projections in expert_groups.items():
        if set(projections) != {"gate_proj", "up_proj", "down_proj"}:
            raise ValueError(f"Incomplete FP8 expert projections under {prefix!r}.")
        expert_ids = sorted(projections["gate_proj"])
        if expert_ids != list(range(len(expert_ids))) or any(
            sorted(projections[name]) != expert_ids for name in projections
        ):
            raise ValueError(f"FP8 expert IDs must be contiguous under {prefix!r}.")

        parameter_names = set(projections["gate_proj"][expert_ids[0]])
        if any(
            set(projections[name][expert]) != parameter_names
            for name in projections
            for expert in expert_ids
        ):
            raise ValueError(f"Inconsistent FP8 expert layout under {prefix!r}.")

        stacked = {
            name: {
                parameter: mx.stack(
                    [projections[name][expert][parameter] for expert in expert_ids]
                )
                for parameter in parameter_names
            }
            for name in projections
        }
        if parameter_names == {"dense"}:
            converted[f"{prefix}.experts.gate_up_proj"] = mx.concatenate(
                [stacked["gate_proj"]["dense"], stacked["up_proj"]["dense"]],
                axis=-2,
            )
            converted[f"{prefix}.experts.down_proj"] = stacked["down_proj"]["dense"]
        else:
            for parameter in parameter_names:
                converted[f"{prefix}.experts.gate_up_proj.{parameter}"] = (
                    mx.concatenate(
                        [
                            stacked["gate_proj"][parameter],
                            stacked["up_proj"][parameter],
                        ],
                        axis=-2,
                    )
                )
                converted[f"{prefix}.experts.down_proj.{parameter}"] = stacked[
                    "down_proj"
                ][parameter]

    ple_scale_keys = [key for key in converted if key.endswith(_PLE_SCALE_SUFFIX)]
    for scale_key in ple_scale_keys:
        prefix = scale_key[: -len("weight_scale")]
        if any(key.startswith(prefix + "shards.") for key in converted):
            converted.pop(scale_key)
            continue
        if prefix + "weight" in converted:
            converted.pop(scale_key)
            continue
        scale = converted.pop(scale_key)
        shard_keys = sorted(
            (key for key in converted if key.startswith(prefix + "shard_")),
            key=lambda key: int(key.split(".shard_", 1)[1].split(".", 1)[0]),
        )
        if not shard_keys:
            raise ValueError(
                "PLE table weights are missing (only ngram_embedding.weight_scale "
                "is present). Load the full checkpoint with in-memory PLE shards "
                "instead of an external PLE view."
            )
        for shard_key in shard_keys:
            weight = converted[shard_key]
            if weight.dtype != mx.uint8:
                raise ValueError(f"FP8 PLE shard must load as uint8: {shard_key!r}.")
            converted[shard_key] = mx.from_fp8(
                weight, dtype=mx.bfloat16
            ) * scale.reshape(())

    return converted


def _sanitize_key(key: str) -> Optional[str]:
    if key.startswith("vision_tower.") or key.startswith("model.visual."):
        return None
    if key.startswith("model.language_model.visual.") or key.startswith(
        "language_model.visual."
    ):
        return None
    if "mtp." in key:
        return None
    if key.startswith("model.language_model."):
        return "language_model.model." + key[len("model.language_model.") :]
    if key.startswith("model.language_model"):
        return "language_model.model." + key[len("model.language_model") :]
    if key.startswith("lm_head"):
        return "language_model.lm_head" + key[len("lm_head") :]
    if key.startswith("language_model."):
        return key
    if key.startswith("model."):
        return "language_model.model." + key[len("model.") :]
    if key.startswith(("layers.", "embed_tokens.", "hyper_connection_mixer.", "norm.")):
        return "language_model.model." + key
    return key


@dataclass
class ModelArgs(BaseModelArgs):
    model_type: str = "qwen4_moe"
    hidden_size: int = 2048
    num_hidden_layers: int = 40
    num_attention_heads: int = 16
    num_key_value_heads: int = 2
    head_dim: Optional[int] = None
    linear_num_value_heads: int = 32
    linear_num_key_heads: int = 16
    linear_key_head_dim: int = 128
    linear_value_head_dim: int = 128
    linear_conv_kernel_dim: int = 4
    num_experts: int = 256
    num_experts_per_tok: int = 8
    shared_expert_intermediate_size: int = 512
    moe_intermediate_size: int = 512
    rms_norm_eps: float = 1e-6
    vocab_size: int = 248320
    max_position_embeddings: int = 1048576
    hc_count: int = 4
    hc_lowrank: int = 256
    layer_types: Optional[List[str]] = None
    full_attention_interval: int = 4
    ple_layer_ids: List[int] = field(default_factory=list)
    ple_embed_dim: Optional[int] = None
    ple_conv_kernel_size: int = 4
    ngram_size: int = 3
    heads_per_ngram: int = 8
    ngram_vocab_size_base: int = 10_000_000
    make_ngram_vocab_size_divisible_by: int = 512
    split_ngram_parts: int = 128
    seed: int = 1234
    indexer_n_heads: int = 4
    indexer_kv_heads: int = 1
    indexer_head_dim: int = 128
    indexer_budget: int = 2048
    indexer_compress_ratio: int = 4
    output_gate_type: str = "sigmoid"
    hidden_act: str = "silu"
    norm_topk_prob: bool = True
    eos_token_id: Optional[Union[int, List[int]]] = None
    tie_word_embeddings: bool = False
    attention_bias: bool = False
    rope_parameters: Optional[Dict[str, Any]] = None

    @classmethod
    def from_dict(cls, params):
        params = dict(params)
        if isinstance(params.get("text_config"), dict):
            text_config = dict(params.pop("text_config"))
            if "model_type" in text_config:
                text_config.pop("model_type")
            if text_config.get("eos_token_id") is None and "eos_token_id" in params:
                text_config["eos_token_id"] = params["eos_token_id"]
            for key in ("tie_word_embeddings", "attention_bias"):
                if key in params and key not in text_config:
                    text_config[key] = params[key]
            params.update(text_config)
        params.pop("vision_config", None)
        params.pop("quantization_config", None)
        return cls(**{k: v for k, v in params.items() if k in cls.__dataclass_fields__})

    def __post_init__(self):
        if self.head_dim is None:
            self.head_dim = self.hidden_size // self.num_attention_heads
        if self.ple_embed_dim is None:
            self.ple_embed_dim = self.hidden_size
        if self.rope_parameters is None:
            self.rope_parameters = {
                "type": "default",
                "mrope_section": [11, 11, 10],
                "rope_theta": 10_000_000,
                "partial_rotary_factor": 0.25,
            }
        else:
            self.rope_parameters = dict(self.rope_parameters)
        if "type" not in self.rope_parameters and "rope_type" in self.rope_parameters:
            self.rope_parameters["type"] = self.rope_parameters.pop("rope_type")
        required_keys = {
            "mrope_section",
            "type",
            "rope_theta",
            "partial_rotary_factor",
        }
        if not required_keys.issubset(self.rope_parameters):
            raise ValueError(f"rope_parameters must contain keys {required_keys}")

        self.ple_layer_ids = sorted(set(self.ple_layer_ids or []))
        if self.layer_types is None:
            self.layer_types = [
                (
                    "linear_attention"
                    if (i + 1) % self.full_attention_interval
                    else "qwen_sparse_attention"
                )
                for i in range(self.num_hidden_layers)
            ]
        else:
            self.layer_types = [
                (
                    "qwen_sparse_attention"
                    if kind in {"full_attention", "indexed_attention"}
                    else kind
                )
                for kind in self.layer_types
            ]
        if len(self.layer_types) != self.num_hidden_layers:
            raise ValueError(
                "layer_types must contain one entry per decoder layer: "
                f"{len(self.layer_types)} != {self.num_hidden_layers}"
            )
        unsupported = set(self.layer_types) - {
            "linear_attention",
            "qwen_sparse_attention",
        }
        if unsupported:
            raise ValueError(f"Unsupported Qwen4-MoE layer types: {unsupported}")
        if self.hc_count <= 1:
            raise ValueError("Qwen4-MoE requires hc_count > 1")
        self.output_gate_type = self.output_gate_type or self.hidden_act
        if self.output_gate_type not in {"sigmoid", "silu"}:
            raise ValueError("Qwen4-MoE output_gate_type must be 'sigmoid' or 'silu'")
        if self.indexer_kv_heads != 1:
            raise ValueError("Qwen4-MoE QSA requires indexer_kv_heads=1")
        if self.indexer_budget % self.indexer_compress_ratio:
            raise ValueError(
                "indexer_budget must be divisible by indexer_compress_ratio"
            )
        ngram_heads = (self.ngram_size - 1) * self.heads_per_ngram
        if self.ple_layer_ids and (
            ngram_heads <= 0 or self.ple_embed_dim % ngram_heads
        ):
            raise ValueError(
                "ple_embed_dim must be divisible by the total number of n-gram heads"
            )
        invalid_ple_layers = [
            layer_id
            for layer_id in self.ple_layer_ids
            if layer_id < 1 or layer_id > self.num_hidden_layers
        ]
        if invalid_ple_layers:
            raise ValueError(f"Invalid one-indexed PLE layers: {invalid_ple_layers}")
        non_linear_ple_layers = [
            layer_id
            for layer_id in self.ple_layer_ids
            if self.layer_types[layer_id - 1] != "linear_attention"
        ]
        if non_linear_ple_layers:
            raise ValueError(
                "PLE is only supported on linear-attention layers, got "
                f"{non_linear_ple_layers}"
            )
        if self.ple_layer_ids and self.eos_token_id is None:
            raise ValueError("eos_token_id is required when PLE is enabled")


class Qwen4TextModel(nn.Module):
    def __init__(self, args: ModelArgs):
        super().__init__()
        self.args = args
        self.model_type = args.model_type
        self.model = Qwen4Model(args)
        if not args.tie_word_embeddings:
            self.lm_head = nn.Linear(args.hidden_size, args.vocab_size, bias=False)
        self.sharding_group = None

    def __call__(
        self,
        inputs: mx.array,
        cache: Optional[Any] = None,
        input_embeddings: Optional[mx.array] = None,
        mask: Optional[mx.array] = None,
        position_ids: Optional[mx.array] = None,
    ) -> mx.array:
        out = self.model(
            inputs,
            cache=cache,
            inputs_embeds=input_embeddings,
            mask=mask,
            position_ids=position_ids,
        )
        if getattr(self, "_skip_lm_head", False):
            return out
        if self.args.tie_word_embeddings:
            out = self.model.embed_tokens.as_linear(out)
        else:
            out = self.lm_head(out)
            if self.sharding_group is not None:
                out = gather_last_axis(out, self.sharding_group)
        return out

    @property
    def layers(self):
        return self.model.layers

    def make_cache(self):
        return [
            (
                Qwen4LinearCache(size=4 if "ple" in layer else 2)
                if layer.is_linear
                else QSAKVCache()
            )
            for layer in self.layers
        ]

    def sanitize(self, weights):
        return weights

    @property
    def quant_predicate(self):
        def predicate(path, _module):
            if ".ple.ple_embedding.ngram_embedding.shards." in path:
                return {"group_size": 32, "bits": 8, "mode": "affine"}
            if path.endswith("mlp.gate") or path.endswith("shared_expert_gate"):
                return {"group_size": 64, "bits": 8, "mode": "affine"}
            return True

        return predicate

    @property
    def cast_predicate(self):
        def predicate(path: str):
            if path.endswith("A_log"):
                return False
            return True

        return predicate


class Model(nn.Module):
    model_args = ModelArgs

    def __init__(self, args: ModelArgs):
        super().__init__()
        self.args = args
        self.model_type = args.model_type
        self.language_model = Qwen4TextModel(args)

    def __call__(
        self,
        inputs: mx.array,
        cache: Optional[Any] = None,
        input_embeddings: Optional[mx.array] = None,
        mask: Optional[mx.array] = None,
        position_ids: Optional[mx.array] = None,
    ):
        return self.language_model(
            inputs,
            cache=cache,
            input_embeddings=input_embeddings,
            mask=mask,
            position_ids=position_ids,
        )

    @property
    def model(self):
        return self.language_model.model

    @property
    def layers(self):
        return self.language_model.model.layers

    def make_cache(self):
        return self.language_model.make_cache()

    def shard(self, group: Optional[mx.distributed.Group] = None):
        """Tensor-parallel shard the model in place (no-op for world size 1)."""

        if group is None:
            try:
                group = mx.distributed.init()
            except Exception:
                return self
        N = group.size()
        if N <= 1:
            return self
        rank = group.rank()

        def conv_sharding(key_dim):
            return lambda p, w: (0, [key_dim, 2 * key_dim])

        def repeat_kv_linear(linear, kv_heads):
            if N <= kv_heads:
                if kv_heads % N:
                    raise ValueError(
                        f"num_key_value_heads={kv_heads} is not divisible by {N}"
                    )
                return
            if N % kv_heads:
                raise ValueError(
                    f"group size {N} is not a multiple of kv heads {kv_heads}"
                )
            factor = N // kv_heads

            def _repeat(p):
                shape = p.shape
                p = p.reshape(kv_heads, shape[0] // kv_heads, *shape[1:])
                p = mx.repeat(p, factor, axis=0)
                return p.reshape(-1, *shape[1:])

            linear.update(tree_map(_repeat, linear.parameters()))

        for layer in self.layers:
            if layer.is_linear:
                linear_attn = layer.linear_attn
                if linear_attn.num_k_heads % N or linear_attn.num_v_heads % N:
                    raise ValueError(
                        "linear attention heads "
                        f"{linear_attn.num_k_heads}/{linear_attn.num_v_heads} "
                        f"are not divisible by {N}"
                    )
                key_dim = linear_attn.key_dim
                linear_attn.sharding_group = group
                shard_inplace(linear_attn.conv1d, conv_sharding(key_dim), group=group)
                linear_attn.conv1d.groups //= N
                shard_inplace(
                    linear_attn.in_proj_qkv,
                    "all-to-sharded",
                    segments=[key_dim, 2 * key_dim],
                    group=group,
                )
                shard_inplace(linear_attn.in_proj_z, "all-to-sharded", group=group)
                shard_inplace(linear_attn.in_proj_b, "all-to-sharded", group=group)
                shard_inplace(linear_attn.in_proj_a, "all-to-sharded", group=group)
                linear_attn.dt_bias = mx.contiguous(
                    mx.split(linear_attn.dt_bias, N)[rank]
                )
                linear_attn.A_log = mx.contiguous(mx.split(linear_attn.A_log, N)[rank])
                shard_inplace(linear_attn.out_proj, "sharded-to-all", group=group)
                linear_attn.num_k_heads //= N
                linear_attn.num_v_heads //= N
                linear_attn.key_dim //= N
                linear_attn.value_dim //= N
                linear_attn.conv_dim //= N
            else:
                attention = layer.self_attn
                if attention.num_attention_heads % N:
                    raise ValueError(
                        f"num_attention_heads={attention.num_attention_heads} "
                        f"is not divisible by {N}"
                    )
                # The indexer stays replicated so every rank selects the same
                # QSA blocks; q/k/v/o attend to the locally sharded heads.
                attention.sharding_group = group
                shard_inplace(attention.q_proj, "all-to-sharded", group=group)
                repeat_kv_linear(attention.k_proj, attention.num_key_value_heads)
                repeat_kv_linear(attention.v_proj, attention.num_key_value_heads)
                shard_inplace(attention.k_proj, "all-to-sharded", group=group)
                shard_inplace(attention.v_proj, "all-to-sharded", group=group)
                shard_inplace(attention.o_proj, "sharded-to-all", group=group)
                attention.num_attention_heads //= N
                attention.num_key_value_heads = max(
                    1, attention.num_key_value_heads // N
                )

            mlp = layer.mlp
            # Router gate and shared_expert_gate stay replicated so all ranks
            # pick the same experts/scores; projections are reduced once.
            mlp.sharding_group = group
            shard_inplace(mlp.switch_mlp.gate_proj, "all-to-sharded", group=group)
            shard_inplace(mlp.switch_mlp.down_proj, "sharded-to-all", group=group)
            shard_inplace(mlp.switch_mlp.up_proj, "all-to-sharded", group=group)
            shard_inplace(mlp.shared_expert.gate_proj, "all-to-sharded", group=group)
            shard_inplace(mlp.shared_expert.down_proj, "sharded-to-all", group=group)
            shard_inplace(mlp.shared_expert.up_proj, "all-to-sharded", group=group)
            mx.eval(layer.parameters())
        return self

    def sanitize(self, weights):
        sanitized = {}
        for key, value in weights.items():
            key = _sanitize_key(key)
            if key is None:
                continue
            sanitized[key] = value
        weights = sanitized

        if self.args.tie_word_embeddings:
            weights = {
                key: value
                for key, value in weights.items()
                if not key.startswith("language_model.lm_head.")
                and not key.startswith("lm_head.")
            }

        weights = _convert_fp8_weights(weights)

        # PLE tables: convert a single runtime weight into checkpoint shards
        # and normalize shard_N keys to shards.N.
        sanitized = {}
        shard_present = any(".ngram_embedding.shards." in key for key in weights)
        for key, value in weights.items():
            key = _NGRAM_SHARD_RE.sub(r".ngram_embedding.shards.\1", key)
            if key.endswith(".ngram_embedding.weight"):
                base, remainder = divmod(value.shape[0], self.args.split_ngram_parts)
                offset = 0
                for index in range(self.args.split_ngram_parts):
                    size = base + (index < remainder)
                    shard_key = key.removesuffix("weight") + f"shards.{index}.weight"
                    sanitized[shard_key] = value[offset : offset + size]
                    offset += size
                continue
            if key.endswith(_PLE_SCALE_SUFFIX):
                if shard_present:
                    continue
                raise ValueError(
                    "PLE table weights are missing from this checkpoint (only "
                    "ngram_embedding.weight_scale is present). Load the full "
                    "checkpoint with in-memory PLE shards instead of an "
                    "external PLE view."
                )
            if "conv1d.weight" in key and value.shape[-1] != 1:
                value = value.moveaxis(2, 1)
            sanitized[key] = value
        weights = sanitized

        for layer_idx in range(self.args.num_hidden_layers):
            prefix = f"language_model.model.layers.{layer_idx}.mlp"
            for name in ("gate_proj", "up_proj", "down_proj"):
                _stack_expert_projection(
                    weights,
                    f"{prefix}.experts",
                    name,
                    f"{prefix}.switch_mlp.{name}",
                    self.args.num_experts,
                )
            gate_up_key = f"{prefix}.experts.gate_up_proj"
            if gate_up_key in weights or f"{gate_up_key}.weight" in weights:
                for name in ("gate_up_proj", "down_proj"):
                    key = f"{prefix}.experts.{name}"
                    if f"{key}_scales" in weights:
                        weights[f"{key}.scales"] = weights.pop(f"{key}_scales")
                _split_expert_projection(
                    weights,
                    gate_up_key,
                    [
                        f"{prefix}.switch_mlp.gate_proj",
                        f"{prefix}.switch_mlp.up_proj",
                    ],
                )
                _move_expert_projection(
                    weights,
                    f"{prefix}.experts.down_proj",
                    f"{prefix}.switch_mlp.down_proj",
                )
        return weights

    @property
    def quant_predicate(self):
        return self.language_model.quant_predicate

    @property
    def cast_predicate(self):
        return self.language_model.cast_predicate
