# Copyright © 2026 Apple Inc.

"""Qwen4-MoE text model (hybrid linear attention + QSA + hyper connections + PLE)."""

from __future__ import annotations

import math
import re
import sys
from bisect import bisect_right
from dataclasses import dataclass, field
from enum import Enum
from functools import lru_cache
from types import SimpleNamespace
from typing import Any, Callable, Dict, List, Optional, Union

import mlx.core as mx
import mlx.nn as nn
from mlx.nn.layers.distributed import shard_inplace, sum_gradients
from mlx.utils import tree_map

from .activations import swiglu
from .base import (
    BaseModelArgs,
    create_attention_mask,
    gather_last_axis,
    scaled_dot_product_attention,
)
from .cache import (
    ArraysCache,
    BatchKVCache,
    KVCache,
    QuantizedKVCache,
    dynamic_roll,
)
from .gated_delta import gated_delta_update
from .quantized_verifier import pad_token_mask as _target_verify_pad_token_mask
from .quantized_verifier import supports_optimized_affine_head
from .speculative_cache import commit_speculative_round, start_speculative_cache
from .switch_layers import SwitchGLU
from .verify_ops import (
    _can_target_verify_quantized_head,
    _target_verify_embedding_as_linear,
    _target_verify_linear,
    _target_verify_linears,
    _target_verify_quantized_argmax,
    _target_verify_quantized_linear,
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


def _append_indexer_positions(
    cached: Optional[mx.array], position_ids: mx.array
) -> mx.array:
    if cached is None:
        return position_ids
    if cached.ndim == 3 and position_ids.ndim == 2:
        position_ids = mx.broadcast_to(
            position_ids[None],
            (cached.shape[0], *position_ids.shape),
        )
    elif cached.ndim == 2 and position_ids.ndim == 3:
        cached = mx.broadcast_to(cached[None], (position_ids.shape[0], *cached.shape))
    elif cached.ndim != position_ids.ndim:
        raise ValueError(
            "QSA position IDs must be 2-D text positions or 3-D MRoPE positions, "
            f"got cached={cached.shape} and current={position_ids.shape}."
        )
    return mx.concatenate([cached, position_ids], axis=-1)


class QSAKVCache(KVCache):
    """KV cache with the raw indexer keys and positions used by QSA."""

    preserve_auxiliary_kv_state = True

    def __init__(self):
        super().__init__()
        self.index_keys = None
        self.index_position_ids = None
        self.index_block_keys = None
        self.index_block_ratio = None

    def update_indexer(self, keys: mx.array, position_ids: mx.array):
        if self.index_keys is None:
            self.index_keys = keys
            self.index_position_ids = position_ids
        else:
            self.index_keys = mx.concatenate([self.index_keys, keys], axis=1)
            self.index_position_ids = _append_indexer_positions(
                self.index_position_ids, position_ids
            )
        return self.index_keys, self.index_position_ids

    @property
    def state(self):
        if self.keys is None:
            return (
                None,
                None,
                self.index_keys,
                self.index_position_ids,
                self.index_block_keys,
                self.index_block_ratio,
            )
        return (
            self.keys[..., : self.offset, :],
            self.values[..., : self.offset, :],
            self.index_keys,
            self.index_position_ids,
            self.index_block_keys,
            self.index_block_ratio,
        )

    @state.setter
    def state(self, value):
        if len(value) == 4:
            self.keys, self.values, self.index_keys, self.index_position_ids = value
            self.index_block_keys = None
            self.index_block_ratio = None
        else:
            (
                self.keys,
                self.values,
                self.index_keys,
                self.index_position_ids,
                self.index_block_keys,
                self.index_block_ratio,
            ) = value
        self.offset = 0 if self.keys is None else self.keys.shape[2]

    def clear_index_blocks(self):
        self.index_block_keys = None
        self.index_block_ratio = None

    def trim(self, n):
        n = min(self.offset, n)
        super().trim(n)
        if self.index_keys is not None:
            self.index_keys = self.index_keys[:, : self.offset]
            self.index_position_ids = self.index_position_ids[..., : self.offset]
        self.clear_index_blocks()
        return n

    def extract(self, idx):
        cache = QSAKVCache()
        if self.keys is not None:
            cache.keys = mx.contiguous(self.keys[idx : idx + 1])
            cache.values = mx.contiguous(self.values[idx : idx + 1])
            cache.offset = self.offset
        if self.index_keys is not None:
            cache.index_keys = mx.contiguous(self.index_keys[idx : idx + 1])
            if self.index_position_ids.ndim == 3:
                cache.index_position_ids = mx.contiguous(
                    self.index_position_ids[:, idx : idx + 1]
                )
            else:
                cache.index_position_ids = mx.contiguous(
                    self.index_position_ids[idx : idx + 1]
                )
        if self.index_block_keys is not None:
            cache.index_block_keys = mx.contiguous(self.index_block_keys[idx : idx + 1])
            cache.index_block_ratio = self.index_block_ratio
        return cache

    def filter(self, batch_indices):
        if self.keys is not None:
            self.keys = self.keys[batch_indices]
            self.values = self.values[batch_indices]
        if self.index_keys is not None:
            self.index_keys = self.index_keys[batch_indices]
            if self.index_position_ids.ndim == 3:
                self.index_position_ids = self.index_position_ids[:, batch_indices]
            else:
                self.index_position_ids = self.index_position_ids[batch_indices]
        if self.index_block_keys is not None:
            self.index_block_keys = self.index_block_keys[batch_indices]

    def to_batch(self, left_padding):
        """Convert a singleton QSA cache, including its indexer state."""

        padding = mx.array(left_padding)
        batch = BatchQSAKVCache(left_padding)
        if self.empty() and self.index_keys is None:
            return batch
        if padding.size != 1:
            raise ValueError(
                "A warm QSA cache can only seed one batch row, got "
                f"left_padding={padding.tolist()}"
            )
        pad = int(padding.item())
        if not self.empty():
            keys, values = self.state[:2]
            if pad:
                keys = mx.pad(keys, [(0, 0), (0, 0), (pad, 0), (0, 0)])
                values = mx.pad(values, [(0, 0), (0, 0), (pad, 0), (0, 0)])
            batch.kv_cache.state = (
                keys,
                values,
                mx.array([self.offset], dtype=mx.int32),
                padding.astype(mx.int32),
                self.offset + pad,
            )
        if self.index_keys is not None:
            index_keys = self.index_keys[:, : self.offset]
            positions = self.index_position_ids[..., : self.offset]
            if pad:
                index_keys = mx.pad(index_keys, [(0, 0), (pad, 0), (0, 0)])
                positions = mx.pad(
                    positions,
                    (
                        [(0, 0), (0, 0), (pad, 0)]
                        if positions.ndim == 3
                        else [(0, 0), (pad, 0)]
                    ),
                )
            batch.index_keys = index_keys
            batch.index_position_ids = positions
            batch.index_offset = index_keys.shape[1]
        if pad == 0 and self.index_block_keys is not None:
            batch.index_block_keys = self.index_block_keys
            batch.index_block_ratio = self.index_block_ratio
        return batch

    @classmethod
    def merge(cls, caches, prefix_lens=None):
        return BatchQSAKVCache.merge(caches, prefix_lens=prefix_lens)

    def prefix_cache_merge(self, rows, prefix_lens):
        return self.merge(rows, prefix_lens=prefix_lens)

    def to_quantized(self, group_size: int = 64, bits: int = 4):
        base = super().to_quantized(group_size=group_size, bits=bits)
        cache = QSAQuantizedKVCache(group_size=group_size, bits=bits)
        cache.keys = base.keys
        cache.values = base.values
        cache.offset = base.offset
        cache.index_keys = self.index_keys
        cache.index_position_ids = self.index_position_ids
        cache.index_block_keys = self.index_block_keys
        cache.index_block_ratio = self.index_block_ratio
        return cache

    @property
    def nbytes(self):
        size = super().nbytes
        if self.index_keys is not None:
            size += self.index_keys.nbytes + self.index_position_ids.nbytes
        if self.index_block_keys is not None:
            size += self.index_block_keys.nbytes
        return size


class BatchQSAKVCache:
    """Batch KV cache that keeps QSA keys and text/MRoPE positions aligned."""

    step = BatchKVCache.step

    def __init__(self, left_padding):
        self.kv_cache = BatchKVCache(left_padding)
        self.index_keys = None
        self.index_position_ids = None
        self.index_offset = 0
        self.index_block_keys = None
        self.index_block_ratio = None
        self.metadata_revision = 0

    def clear_index_blocks(self):
        self.index_block_keys = None
        self.index_block_ratio = None

    @property
    def offset(self):
        return self.kv_cache.offset

    @offset.setter
    def offset(self, value):
        self.kv_cache.offset = value

    @property
    def left_padding(self):
        return self.kv_cache.left_padding

    @left_padding.setter
    def left_padding(self, value):
        self.kv_cache.left_padding = value

    @property
    def _idx(self):
        return self.kv_cache._idx

    def update_and_fetch(self, keys, values):
        return self.kv_cache.update_and_fetch(keys, values)

    def update_indexer(self, keys: mx.array, position_ids: mx.array):
        if self.index_keys is None:
            self.index_keys = keys
            self.index_position_ids = position_ids
        else:
            self.index_keys = mx.concatenate(
                [self.index_keys[:, : self.index_offset], keys], axis=1
            )
            self.index_position_ids = _append_indexer_positions(
                self.index_position_ids[..., : self.index_offset], position_ids
            )
        self.index_offset = self.index_keys.shape[1]
        return self.index_keys, self.index_position_ids

    def prepare(self, **kwargs):
        right_padding = kwargs.get("right_padding")
        if right_padding is not None and any(int(x) for x in right_padding):
            self.clear_index_blocks()
        self.kv_cache.prepare(**kwargs)

    def finalize(self):
        right_padding = getattr(self.kv_cache, "_right_padding", None)
        self.kv_cache.finalize()
        if right_padding is None or self.index_keys is None:
            return
        self.clear_index_blocks()
        self.index_keys = dynamic_roll(self.index_keys, right_padding, axis=1)
        if self.index_position_ids.ndim == 3:
            self.index_position_ids = dynamic_roll(
                self.index_position_ids, right_padding[None], axis=2
            )
        else:
            self.index_position_ids = dynamic_roll(
                self.index_position_ids, right_padding, axis=1
            )

    def make_mask(self, *args, **kwargs):
        return self.kv_cache.make_mask(*args, **kwargs)

    def filter(self, batch_indices):
        previous_length = self.kv_cache._idx
        self.kv_cache.filter(batch_indices)
        trimmed = previous_length - self.kv_cache._idx
        self.clear_index_blocks()
        if self.index_keys is None:
            return
        self.index_keys = self.index_keys[batch_indices]
        if self.index_position_ids.ndim == 3:
            self.index_position_ids = self.index_position_ids[:, batch_indices]
        else:
            self.index_position_ids = self.index_position_ids[batch_indices]
        if trimmed > 0:
            self.index_keys = self.index_keys[:, trimmed:]
            self.index_position_ids = self.index_position_ids[..., trimmed:]
            self.index_offset -= trimmed

    @staticmethod
    def _promote_positions(positions, sample_positions):
        if positions.ndim == sample_positions.ndim:
            return positions
        if positions.ndim == 2 and sample_positions.ndim == 3:
            return mx.broadcast_to(
                positions[None], (sample_positions.shape[0], *positions.shape)
            )
        raise ValueError(
            "QSA batch position IDs must be 2-D text positions or compatible "
            f"3-D MRoPE positions, got {positions.shape} and "
            f"{sample_positions.shape}."
        )

    @classmethod
    def _pad_index(cls, cache, target, sample_keys, sample_positions):
        length = 0 if cache.index_keys is None else cache.index_offset
        left = target - length
        if cache.index_keys is None:
            keys = mx.zeros(
                (cache.offset.shape[0], 0, sample_keys.shape[-1]),
                dtype=sample_keys.dtype,
            )
            if sample_positions.ndim == 3:
                positions = mx.zeros(
                    (sample_positions.shape[0], cache.offset.shape[0], 0),
                    dtype=sample_positions.dtype,
                )
            else:
                positions = mx.zeros(
                    (cache.offset.shape[0], 0), dtype=sample_positions.dtype
                )
        else:
            keys = cache.index_keys[:, :length]
            positions = cache.index_position_ids[..., :length]
            positions = cls._promote_positions(positions, sample_positions)
        if left:
            keys = mx.pad(keys, [(0, 0), (left, 0), (0, 0)])
            positions = mx.pad(
                positions,
                (
                    [(0, 0), (0, 0), (left, 0)]
                    if positions.ndim == 3
                    else [(0, 0), (left, 0)]
                ),
            )
        return keys, positions

    @staticmethod
    def _samples(*caches):
        sample_keys = next(
            (cache.index_keys for cache in caches if cache.index_keys is not None),
            None,
        )
        positions = [
            cache.index_position_ids
            for cache in caches
            if cache.index_position_ids is not None
        ]
        sample_positions = max(positions, key=lambda value: value.ndim, default=None)
        return sample_keys, sample_positions

    def extend(self, other):
        if not isinstance(other, BatchQSAKVCache):
            raise TypeError(f"Cannot extend BatchQSAKVCache with {type(other)}")
        sample_keys, sample_positions = self._samples(self, other)
        if sample_keys is not None:
            target = max(self.index_offset, other.index_offset)
            left = self._pad_index(self, target, sample_keys, sample_positions)
            right = self._pad_index(other, target, sample_keys, sample_positions)
        self.kv_cache.extend(other.kv_cache)
        self.clear_index_blocks()
        if sample_keys is not None:
            self.index_keys = mx.concatenate([left[0], right[0]], axis=0)
            position_axis = 1 if sample_positions.ndim == 3 else 0
            self.index_position_ids = mx.concatenate(
                [left[1], right[1]], axis=position_axis
            )
            self.index_offset = target

    def extract(self, idx):
        cache = QSAKVCache()
        if not self.kv_cache.empty():
            base = self.kv_cache.extract(idx)
            cache.keys, cache.values, cache.offset = (
                base.keys,
                base.values,
                base.offset,
            )
        if self.index_keys is not None:
            padding = int(self.left_padding[idx].item())
            cache.index_keys = mx.contiguous(
                self.index_keys[idx : idx + 1, padding : self.index_offset]
            )
            if self.index_position_ids.ndim == 3:
                cache.index_position_ids = mx.contiguous(
                    self.index_position_ids[
                        :, idx : idx + 1, padding : self.index_offset
                    ]
                )
            else:
                cache.index_position_ids = mx.contiguous(
                    self.index_position_ids[idx : idx + 1, padding : self.index_offset]
                )
            if padding == 0 and self.index_block_keys is not None:
                cache.index_block_keys = mx.contiguous(
                    self.index_block_keys[idx : idx + 1]
                )
                cache.index_block_ratio = self.index_block_ratio
        return cache

    @classmethod
    def merge(cls, caches, prefix_lens=None):
        caches = list(caches)
        out = cls([0] * len(caches))
        if not caches:
            return out
        if prefix_lens is not None and len(prefix_lens) != len(caches):
            raise ValueError("prefix_lens must have one entry per QSA cache")
        if not all(isinstance(cache, QSAKVCache) for cache in caches):
            types = ", ".join(type(cache).__name__ for cache in caches)
            raise TypeError(
                f"Cannot merge non-QSA caches into BatchQSAKVCache: {types}"
            )
        out.kv_cache = BatchKVCache.merge(caches)
        sample_keys, sample_positions = cls._samples(*caches)
        if sample_keys is None:
            return out
        target = max(cache.offset for cache in caches)
        rows = [
            cls._pad_index(
                SimpleNamespace(
                    index_keys=cache.index_keys,
                    index_position_ids=cache.index_position_ids,
                    index_offset=cache.offset,
                    offset=mx.array([cache.offset]),
                ),
                target,
                sample_keys,
                sample_positions,
            )
            for cache in caches
        ]
        out.index_keys = mx.concatenate([row[0] for row in rows], axis=0)
        position_axis = 1 if sample_positions.ndim == 3 else 0
        out.index_position_ids = mx.concatenate(
            [row[1] for row in rows], axis=position_axis
        )
        out.index_offset = target
        summaries = [cache.index_block_keys for cache in caches]
        ratios = [cache.index_block_ratio for cache in caches]
        if (
            all(summary is not None for summary in summaries)
            and len(set(ratios)) == 1
            and len({cache.offset for cache in caches}) == 1
            and len({summary.shape[2] for summary in summaries}) == 1
        ):
            out.index_block_keys = mx.concatenate(summaries, axis=0)
            out.index_block_ratio = ratios[0]
        return out

    def size(self):
        return self.kv_cache.size()

    def empty(self):
        return self.kv_cache.empty()

    def is_trimmable(self):
        return self.kv_cache.is_trimmable()

    def trim(self, n):
        trimmed = self.kv_cache.trim(n)
        self.index_offset = max(0, self.index_offset - trimmed)
        self.clear_index_blocks()
        return trimmed

    @property
    def state(self):
        if self.kv_cache.empty():
            kv_state = (
                None,
                None,
                self.kv_cache.offset,
                self.kv_cache.left_padding,
                self.kv_cache._idx,
            )
        else:
            kv_state = self.kv_cache.state
        return (
            kv_state,
            (
                None
                if self.index_keys is None
                else self.index_keys[:, : self.index_offset]
            ),
            (
                None
                if self.index_position_ids is None
                else self.index_position_ids[..., : self.index_offset]
            ),
            self.index_block_keys,
            self.index_block_ratio,
        )

    @state.setter
    def state(self, value):
        if len(value) == 3:
            kv_state, self.index_keys, self.index_position_ids = value
            self.index_block_keys = None
            self.index_block_ratio = None
        else:
            (
                kv_state,
                self.index_keys,
                self.index_position_ids,
                self.index_block_keys,
                self.index_block_ratio,
            ) = value
        left_padding = (
            [0]
            if kv_state is None or len(kv_state) < 4 or kv_state[3] is None
            else kv_state[3]
        )
        if isinstance(left_padding, mx.array):
            left_padding = left_padding.tolist()
        self.kv_cache = BatchKVCache(left_padding)
        if kv_state is not None:
            if len(kv_state) == 5:
                self.kv_cache.state = kv_state
            elif kv_state[0] is None:
                if kv_state[2] is not None:
                    self.kv_cache.offset = kv_state[2]
            else:
                self.kv_cache.state = (*kv_state, self.kv_cache._idx)
        self.index_offset = 0 if self.index_keys is None else self.index_keys.shape[1]

    @classmethod
    def from_state(cls, state, meta_state):
        cache = cls.__new__(cls)
        cache.state = state
        cache.meta_state = meta_state
        return cache

    @property
    def meta_state(self):
        return ""

    @meta_state.setter
    def meta_state(self, value):
        if value:
            raise ValueError("BatchQSAKVCache has no separate metadata state")

    @property
    def nbytes(self):
        extra = 0
        if self.index_keys is not None:
            extra = self.index_keys.nbytes + self.index_position_ids.nbytes
        if self.index_block_keys is not None:
            extra += self.index_block_keys.nbytes
        return self.kv_cache.nbytes + extra


class QSAQuantizedKVCache(QuantizedKVCache):
    """Uniformly quantized QSA cache that retains float indexer state."""

    preserve_auxiliary_kv_state = True

    def __init__(self, group_size: int = 64, bits: int = 8):
        super().__init__(group_size=group_size, bits=bits)
        self.index_keys = None
        self.index_position_ids = None
        self.index_block_keys = None
        self.index_block_ratio = None

    def update_indexer(self, keys: mx.array, position_ids: mx.array):
        if self.index_keys is None:
            self.index_keys = keys
            self.index_position_ids = position_ids
        else:
            self.index_keys = mx.concatenate([self.index_keys, keys], axis=1)
            self.index_position_ids = _append_indexer_positions(
                self.index_position_ids, position_ids
            )
        return self.index_keys, self.index_position_ids

    @property
    def state(self):
        keys, values, offset, group_size, bits = super().state
        return (
            keys,
            values,
            offset,
            group_size,
            bits,
            self.index_keys,
            self.index_position_ids,
            self.index_block_keys,
            self.index_block_ratio,
        )

    @state.setter
    def state(self, value):
        if len(value) == 4:
            self.keys, self.values, self.index_keys, self.index_position_ids = value
            self.index_block_keys = None
            self.index_block_ratio = None
            self.offset = 0 if self.keys is None else self.keys[0].shape[2]
            return
        (
            self.keys,
            self.values,
            self.offset,
            self.group_size,
            self.bits,
            self.index_keys,
            self.index_position_ids,
            self.index_block_keys,
            self.index_block_ratio,
        ) = value

    def clear_index_blocks(self):
        self.index_block_keys = None
        self.index_block_ratio = None

    def trim(self, n):
        n = min(self.offset, n)
        super().trim(n)
        if self.index_keys is not None:
            self.index_keys = self.index_keys[:, : self.offset]
            self.index_position_ids = self.index_position_ids[..., : self.offset]
        self.clear_index_blocks()
        return n

    def extract(self, idx):
        cache = QSAQuantizedKVCache(self.group_size, self.bits)
        if self.keys is not None:
            cache.keys = tuple(mx.contiguous(x[idx : idx + 1]) for x in self.keys)
            cache.values = tuple(mx.contiguous(x[idx : idx + 1]) for x in self.values)
            cache.offset = self.offset
        if self.index_keys is not None:
            cache.index_keys = mx.contiguous(self.index_keys[idx : idx + 1])
            if self.index_position_ids.ndim == 3:
                cache.index_position_ids = mx.contiguous(
                    self.index_position_ids[:, idx : idx + 1]
                )
            else:
                cache.index_position_ids = mx.contiguous(
                    self.index_position_ids[idx : idx + 1]
                )
        if self.index_block_keys is not None:
            cache.index_block_keys = mx.contiguous(self.index_block_keys[idx : idx + 1])
            cache.index_block_ratio = self.index_block_ratio
        return cache

    def filter(self, batch_indices):
        if self.keys is not None:
            self.keys = tuple(x[batch_indices] for x in self.keys)
            self.values = tuple(x[batch_indices] for x in self.values)
        if self.index_keys is not None:
            self.index_keys = self.index_keys[batch_indices]
            if self.index_position_ids.ndim == 3:
                self.index_position_ids = self.index_position_ids[:, batch_indices]
            else:
                self.index_position_ids = self.index_position_ids[batch_indices]
        if self.index_block_keys is not None:
            self.index_block_keys = self.index_block_keys[batch_indices]

    @property
    def nbytes(self):
        size = 0 if self.keys is None else super().nbytes
        if self.index_keys is not None:
            size += self.index_keys.nbytes + self.index_position_ids.nbytes
        if self.index_block_keys is not None:
            size += self.index_block_keys.nbytes
        return size


class Qwen4LinearCache(ArraysCache):
    """Arrays cache with causal window updates and optional per-row lengths."""

    metadata_revision = 0

    def __init__(self, size: int = 2, left_padding=None):
        super().__init__(size, left_padding)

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
    updater = getattr(cache, "update_window", None)
    if callable(updater):
        return updater(index, source, width, lengths=lengths)
    if lengths is None:
        state = mx.contiguous(source[:, length : length + width])
    else:
        positions = mx.clip(lengths, 0, length)[:, None] + mx.arange(width)
        positions = positions.reshape(*positions.shape, *([1] * (source.ndim - 2)))
        state = mx.take_along_axis(source, positions, axis=1)
    cache[index] = state
    return state


def _qwen3_5_left_padding_info(cache):
    left_padding = getattr(cache, "left_padding", None)
    if not (
        isinstance(left_padding, mx.array)
        and left_padding.ndim > 0
        and left_padding.size > 0
    ):
        return None
    pads = tuple(int(p) for p in left_padding.tolist())
    return pads, max(pads)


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


def _create_qwen3_5_attention_mask(h: mx.array, cache):
    return create_attention_mask(h, cache)


def _create_qwen4_exp_attention_mask(h: mx.array, cache):
    if isinstance(cache, BatchQSAKVCache):
        padding_info = _qwen3_5_left_padding_info(cache)
        pending_right_padding = getattr(cache.kv_cache, "_right_padding", None)
        if (
            padding_info is not None
            and padding_info[1] == 0
            and pending_right_padding is None
        ):
            return None if h.shape[1] == 1 else "causal"
    return _create_qwen3_5_attention_mask(h, cache)


def _extract_row_cache(cache_entry, row: int):
    if isinstance(cache_entry, Qwen4LinearCache):
        return cache_entry.extract(row)
    if isinstance(cache_entry, ArraysCache):
        row_cache = type(cache_entry)(len(cache_entry.cache))
        row_cache.cache = [
            None if cached is None else cached[row : row + 1]
            for cached in cache_entry.cache
        ]
        lengths = getattr(cache_entry, "lengths", None)
        if lengths is not None:
            row_cache.lengths = lengths[row : row + 1]
        left_padding = getattr(cache_entry, "left_padding", None)
        if left_padding is not None:
            row_cache.left_padding = left_padding[row : row + 1]
        return row_cache
    if hasattr(cache_entry, "extract") and not cache_entry.empty():
        return cache_entry.extract(row)
    if hasattr(cache_entry, "left_padding"):
        return KVCache()
    return cache_entry


def _pad_row_time(x: mx.array, pad: int, target_length: int) -> mx.array:
    if pad <= 0:
        return x
    if x.shape[1] >= target_length:
        return x
    return mx.concatenate(
        [
            mx.zeros((x.shape[0], pad, *x.shape[2:]), dtype=x.dtype),
            x,
        ],
        axis=1,
    )


def _restore_batch_padding_metadata(cache_entry, offsets, steps: int):
    if offsets is None:
        return cache_entry
    if not (
        hasattr(cache_entry, "offset")
        and hasattr(cache_entry, "left_padding")
        and hasattr(cache_entry, "_idx")
    ):
        return cache_entry
    cache_entry.offset = offsets + steps
    cache_entry.left_padding = cache_entry._idx - cache_entry.offset
    return cache_entry


@lru_cache(maxsize=None)
def _qwen4_rms_norm(group_size: int | None, eps: float):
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
        return _qwen4_rms_norm(self.group_size, self.eps)(x, self.weight)


class Qwen4RMSNormGated(nn.Module):
    def __init__(self, dim: int, eps: float, activation: str):
        super().__init__()
        self.eps = eps
        self.activation = activation
        self.weight = mx.ones(dim)

    def __call__(self, x: mx.array, gate: mx.array) -> mx.array:
        dtype = x.dtype
        y = mx.fast.rms_norm(x, self.weight, self.eps).astype(mx.float32)
        gate = gate.astype(mx.float32)
        if self.activation == "sigmoid":
            gate = mx.sigmoid(gate)
        else:
            gate = nn.silu(gate)
        return (y * gate).astype(dtype)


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
        self._inv_freq = _compute_inv_freq(dim, base)
        rope_type = (rope_parameters or {}).get("type") or (rope_parameters or {}).get(
            "rope_type"
        )
        if rope_type == "yarn":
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

    def _causal_conv1d_decode(self, conv_input: mx.array) -> mx.array:
        cached = getattr(self, "_qwen3_5_decode_conv_weight", None)
        cache_key = id(self.conv1d.weight)
        if cached is None or cached[0] != cache_key:
            weight = self.conv1d.weight[:, :, 0].T.astype(mx.float32)
            mx.eval(weight)
            cached = (cache_key, weight)
            self._qwen3_5_decode_conv_weight = cached
        weight = cached[1]
        x = conv_input.astype(mx.float32)
        out = mx.sum(x * weight[None, :, :], axis=1)
        return out.astype(conv_input.dtype)[:, None, :]

    def _normalize_qk(self, q: mx.array, k: mx.array):
        # Transformers/FLA uses L2 normalization (epsilon after the sum),
        # followed by the usual 1/sqrt(head_dim) query scaling.
        scale = q.shape[-1] ** -0.5
        q = q * mx.rsqrt(mx.sum(mx.square(q), axis=-1, keepdims=True) + 1e-6)
        k = k * mx.rsqrt(mx.sum(mx.square(k), axis=-1, keepdims=True) + 1e-6)
        return q * scale, k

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
            and conv_input.shape[1] == self.conv_kernel_size
            and self.conv1d.weight.dtype in (mx.bfloat16, mx.float16)
        ):
            conv_out = nn.silu(self._causal_conv1d_decode(conv_input))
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

    @staticmethod
    def _default_position_ids(batch: int, start: int | mx.array, length: int):
        steps = mx.arange(length, dtype=mx.int32)
        if isinstance(start, mx.array) and start.ndim > 0:
            return start[:batch, None].astype(mx.int32) + steps[None]
        if isinstance(start, mx.array):
            start = int(start.item())
        return mx.broadcast_to((start + steps)[None], (batch, length))

    def _apply_rope(self, x: mx.array, position_ids: mx.array) -> mx.array:
        rotated, _ = self.rotary_emb.apply_rotary(x, x, position_ids, unsqueeze_dim=1)
        return rotated

    def __call__(
        self,
        hidden_states: mx.array,
        cache: Optional[QSAKVCache],
        position_ids: Optional[mx.array],
    ) -> Optional[mx.array]:
        return self.from_projected(
            self.index_qk_proj(hidden_states), cache, position_ids
        )

    def select(
        self,
        hidden_states: mx.array,
        cache: Optional[QSAKVCache],
        position_ids: Optional[mx.array],
    ) -> Optional[SimpleNamespace]:
        return self.select_from_projected(
            self.index_qk_proj(hidden_states), cache, position_ids
        )

    def from_projected(
        self,
        qk: mx.array,
        cache: Optional[QSAKVCache],
        position_ids: Optional[mx.array],
    ) -> Optional[mx.array]:
        selection = self.select_from_projected(qk, cache, position_ids)
        return None if selection is None else self.build_mask(selection)

    def select_from_projected(
        self,
        qk: mx.array,
        cache: Optional[QSAKVCache],
        position_ids: Optional[mx.array],
    ) -> Optional[SimpleNamespace]:
        batch, seq_len, _ = qk.shape
        past_len = cache.offset if cache is not None else 0
        past_index_len = getattr(cache, "index_offset", past_len)
        if position_ids is None:
            position_ids = self._default_position_ids(batch, past_len, seq_len)

        qk = qk.reshape(batch, seq_len, self.n_heads + self.kv_heads, self.head_dim)
        query = qk[:, :, : self.n_heads]
        raw_keys = qk[:, :, self.n_heads :].squeeze(2)
        query = self.q_layernorm(query).transpose(0, 2, 1, 3)

        if cache is not None:
            raw_keys, full_position_ids = cache.update_indexer(raw_keys, position_ids)
        else:
            full_position_ids = position_ids

        key_len = raw_keys.shape[1]
        max_complete_blocks = key_len // self.compress_ratio
        if seq_len == 1 and max_complete_blocks <= self.block_topk:
            return None

        query = self._apply_rope(query, position_ids)
        left_padding = getattr(cache, "left_padding", None)
        padding_info = _qwen3_5_left_padding_info(cache)
        zero_padding = padding_info is None or padding_info[1] == 0
        if not isinstance(left_padding, mx.array) or left_padding.ndim == 0:
            left_padding = mx.zeros((batch,), dtype=mx.int32)
        else:
            left_padding = left_padding[:batch].astype(mx.int32)

        block_ids = mx.arange(max_complete_blocks, dtype=mx.int32)
        block_starts = left_padding[:, None] + block_ids[None] * self.compress_ratio
        cached_block_keys = getattr(cache, "index_block_keys", None)
        cached_block_ratio = getattr(cache, "index_block_ratio", None)
        can_reuse_blocks = (
            zero_padding
            and isinstance(cached_block_keys, mx.array)
            and cached_block_keys.ndim == 4
            and cached_block_keys.shape[0] == batch
            and cached_block_keys.shape[1] == 1
            and cached_block_keys.shape[-1] == self.head_dim
            and cached_block_keys.shape[2] <= max_complete_blocks
            and cached_block_ratio == self.compress_ratio
        )
        first_new_block = cached_block_keys.shape[2] if can_reuse_blocks else 0
        new_block_ids = mx.arange(first_new_block, max_complete_blocks, dtype=mx.int32)
        if zero_padding:
            new_token_start = first_new_block * self.compress_ratio
            complete_key_len = max_complete_blocks * self.compress_ratio
            pooled_keys = raw_keys[:, new_token_start:complete_key_len].reshape(
                batch,
                max_complete_blocks - first_new_block,
                self.compress_ratio,
                self.head_dim,
            )
        else:
            block_token_indices = (
                block_starts[..., None]
                + mx.arange(self.compress_ratio, dtype=mx.int32)[None, None]
            )
            safe_token_indices = mx.minimum(block_token_indices, key_len - 1)
            flat_token_indices = safe_token_indices.reshape(batch, -1)
            flat_token_indices = mx.broadcast_to(
                flat_token_indices[..., None],
                (*flat_token_indices.shape, self.head_dim),
            )
            pooled_keys = mx.take_along_axis(raw_keys, flat_token_indices, axis=1)
            pooled_keys = pooled_keys.reshape(
                batch, max_complete_blocks, self.compress_ratio, self.head_dim
            )
        if max_complete_blocks > first_new_block:
            pooled_keys = mx.expand_dims(
                self.k_layernorm(
                    mx.mean(pooled_keys.astype(mx.float32), axis=2).astype(
                        raw_keys.dtype
                    )
                ),
                axis=1,
            )
            if zero_padding:
                block_position_ids = full_position_ids[
                    ..., new_block_ids * self.compress_ratio
                ]
            elif full_position_ids.ndim == 3:
                safe_block_starts = mx.minimum(block_starts, key_len - 1)
                position_indices = mx.broadcast_to(
                    safe_block_starts[None],
                    (full_position_ids.shape[0], *safe_block_starts.shape),
                )
                block_position_ids = mx.take_along_axis(
                    full_position_ids, position_indices, axis=2
                )
            else:
                safe_block_starts = mx.minimum(block_starts, key_len - 1)
                block_position_ids = mx.take_along_axis(
                    full_position_ids, safe_block_starts, axis=1
                )
            pooled_keys = self._apply_rope(pooled_keys, block_position_ids)
            if can_reuse_blocks and first_new_block > 0:
                pooled_keys = mx.concatenate([cached_block_keys, pooled_keys], axis=2)
        else:
            pooled_keys = (
                cached_block_keys
                if cached_block_keys is not None
                else mx.zeros((batch, 1, 0, self.head_dim), dtype=raw_keys.dtype)
            )

        if zero_padding and cache is not None:
            cache.index_block_keys = pooled_keys
            cache.index_block_ratio = self.compress_ratio
        elif cache is not None:
            clear_index_blocks = getattr(cache, "clear_index_blocks", None)
            if callable(clear_index_blocks):
                clear_index_blocks()

        scores = query.astype(mx.float32) @ pooled_keys.astype(mx.float32).transpose(
            0, 1, 3, 2
        )
        scores = mx.sum(mx.maximum(scores, 0), axis=1)
        scores = scores / math.sqrt(self.head_dim)

        query_ends = past_index_len + mx.arange(seq_len, dtype=mx.int32) + 1
        visible_counts = mx.maximum(query_ends[None] - left_padding[:, None], 0)
        complete_counts = visible_counts // self.compress_ratio
        valid_blocks = block_ids[None, None] < complete_counts[..., None]
        scores = mx.where(valid_blocks, scores, -mx.inf)
        if max_complete_blocks < self.block_topk:
            scores = mx.pad(
                scores,
                [(0, 0), (0, 0), (0, self.block_topk - max_complete_blocks)],
                constant_values=-mx.inf,
            )
        selected_blocks = mx.argpartition(scores, kth=-self.block_topk, axis=-1)[
            ..., -self.block_topk :
        ].astype(mx.int32)
        selected_blocks = mx.where(
            selected_blocks < complete_counts[..., None], selected_blocks, -1
        )

        return SimpleNamespace(
            selected_blocks=selected_blocks,
            query_ends=mx.broadcast_to(query_ends[None], (batch, seq_len)),
            complete_counts=complete_counts,
            left_padding=left_padding,
            key_len=key_len,
            zero_padding=zero_padding,
        )

    def build_mask(self, selection: SimpleNamespace) -> mx.array:
        selected_blocks = selection.selected_blocks
        query_ends = selection.query_ends
        complete_counts = selection.complete_counts
        left_padding = selection.left_padding
        key_len = selection.key_len
        batch, seq_len, _ = selected_blocks.shape

        selected_token_indices = (
            left_padding[:, None, None, None]
            + selected_blocks[..., None] * self.compress_ratio
            + mx.arange(self.compress_ratio, dtype=mx.int32)[None, None, None]
        ).reshape(batch, seq_len, -1)
        valid_selected_tokens = selected_token_indices < key_len
        selected_token_indices = mx.where(
            valid_selected_tokens, selected_token_indices, key_len
        )
        selected_tokens = mx.put_along_axis(
            mx.zeros((batch, seq_len, key_len + 1), dtype=mx.bool_),
            selected_token_indices,
            valid_selected_tokens,
            axis=-1,
        )[..., :key_len]

        token_indices = mx.arange(key_len)
        tail_starts = left_padding[:, None] + complete_counts * self.compress_ratio
        tail = (token_indices[None, None, :] >= tail_starts[..., None]) & (
            token_indices[None, None, :] < query_ends[..., None]
        )
        causal = (token_indices[None, None, :] >= left_padding[:, None, None]) & (
            token_indices[None, None, :] < query_ends[..., None]
        )
        use_sparse = complete_counts > self.block_topk
        selected_tokens = mx.where(
            use_sparse[..., None], selected_tokens | tail, causal
        )
        return selected_tokens[:, None]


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

    def _project_output(self, output, gate):
        out = self.o_proj(output * mx.sigmoid(gate))
        if self.sharding_group is not None:
            out = mx.distributed.all_sum(out, group=self.sharding_group)
        return out

    def _prepare_projected_qkv(
        self,
        q_proj_output,
        keys,
        values,
        cache,
        position_ids,
        mask,
    ):
        B, L, _ = q_proj_output.shape
        queries, gate = mx.split(
            q_proj_output.reshape(B, L, self.num_attention_heads, -1), 2, axis=-1
        )
        gate = gate.reshape(B, L, -1)

        queries = self.q_norm(queries).transpose(0, 2, 1, 3)
        keys = self.k_norm(keys.reshape(B, L, self.num_key_value_heads, -1)).transpose(
            0, 2, 1, 3
        )
        values = values.reshape(B, L, self.num_key_value_heads, -1).transpose(
            0, 2, 1, 3
        )

        kv_seq_len = keys.shape[-2]

        if position_ids is None:
            cache_offset = cache.offset if cache is not None else 0
            if isinstance(cache_offset, mx.array) and cache_offset.ndim > 0:
                offsets = mx.maximum(cache_offset[:B], 0)
                kv_seq_len = kv_seq_len + offsets + 1
                position_ids = offsets[:, None] + mx.arange(L)[None, :]
                position_ids = mx.expand_dims(position_ids, axis=0)
                position_ids = mx.tile(position_ids, (3, 1, 1))
            else:
                if isinstance(cache_offset, mx.array):
                    cache_offset = int(cache_offset.item())
                kv_seq_len += cache_offset + 1
                position_ids = mx.arange(cache_offset, cache_offset + L)
                position_ids = mx.expand_dims(position_ids, axis=0)
                position_ids = mx.tile(position_ids, (3, 1, 1))
        else:
            kv_seq_len += cache.offset + 1 if cache is not None else 0

        queries, keys = self.rotary_emb.apply_rotary(
            queries, keys, position_ids, unsqueeze_dim=1
        )

        if mask is not None and isinstance(mask, mx.array):
            if (
                cache is not None
                and hasattr(cache, "_idx")
                and hasattr(cache, "left_padding")
            ):
                kv_seq_len = int(cache._idx) + L
            elif isinstance(kv_seq_len, mx.array):
                kv_seq_len = kv_seq_len.max().item()
            mask = mask[..., : int(kv_seq_len)]

        if cache is not None:
            keys, values = cache.update_and_fetch(keys, values)
        return queries, keys, values, gate, mask

    def _attention(self, x, mask, cache, position_ids):
        B, L, _ = x.shape
        q_proj_output, keys, values = (
            self.q_proj(x),
            self.k_proj(x),
            self.v_proj(x),
        )
        queries, keys, values, gate, mask = self._prepare_projected_qkv(
            q_proj_output, keys, values, cache, position_ids, mask
        )
        output = scaled_dot_product_attention(
            queries, keys, values, cache=cache, scale=self.scale, mask=mask
        )
        output = output.transpose(0, 2, 1, 3).reshape(B, L, -1)
        return self._project_output(output, gate)

    def __call__(
        self,
        x: mx.array,
        mask: Optional[mx.array] = None,
        cache: Optional[Any] = None,
        position_ids: Optional[mx.array] = None,
    ) -> mx.array:
        if self.sharding_group is not None:
            x = sum_gradients(self.sharding_group)(x)
        selection = self.indexer.select(x, cache, position_ids)
        if selection is None:
            return self._attention(x, mask, cache, position_ids)

        standard_causal_mask = mask is None or (
            isinstance(mask, str) and mask == "causal"
        )
        if isinstance(mask, str) and not standard_causal_mask:
            return self._attention(x, mask, cache, position_ids)
        sparse_candidate = selection.zero_padding and standard_causal_mask
        qsa_mask = None if sparse_candidate else self.indexer.build_mask(selection)
        if qsa_mask is not None:
            if standard_causal_mask:
                mask = qsa_mask
            elif isinstance(mask, mx.array):
                if mask.dtype == mx.bool_:
                    mask = mask & qsa_mask
                else:
                    sparse_bias = mx.where(qsa_mask, 0.0, -mx.inf).astype(mask.dtype)
                    mask = mask + sparse_bias

        B, L, _ = x.shape
        q_proj_output, keys, values = self.q_proj(x), self.k_proj(x), self.v_proj(x)
        queries, keys, values, gate, mask = self._prepare_projected_qkv(
            q_proj_output,
            keys,
            values,
            cache,
            position_ids,
            None if sparse_candidate else mask,
        )
        output = dispatch_qsa_attention(
            queries,
            keys,
            values,
            selection.selected_blocks,
            selection.query_ends,
            cache=cache,
            scale=self.scale,
            block_size=self.indexer.compress_ratio,
            causal=standard_causal_mask,
            mask=mask,
            mask_factory=lambda: self.indexer.build_mask(selection),
        )
        output = output.transpose(0, 2, 1, 3).reshape(B, L, -1)
        return self._project_output(output, gate)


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

    def _shared_expert_scale(self, x: mx.array) -> mx.array:
        gate = _row_invariant_quantized_projection(self.shared_expert_gate, x)
        return mx.sigmoid(gate)

    def __call__(self, x: mx.array) -> mx.array:
        if self.sharding_group is not None:
            x = sum_gradients(self.sharding_group)(x)
        gates = self.gate(x)
        gates = mx.softmax(gates, axis=-1, precise=True)

        k = self.top_k
        inds = mx.argpartition(gates, kth=-k, axis=-1)[..., -k:]
        inds = mx.stop_gradient(inds)
        scores = mx.take_along_axis(gates, inds, axis=-1)
        if self.norm_topk_prob:
            scores = scores / scores.sum(axis=-1, keepdims=True)

        y = self.switch_mlp(x, inds)
        y = (y * scores[..., None]).sum(axis=-2)

        shared_y = self.shared_expert(x)
        shared_y = self._shared_expert_scale(x) * shared_y
        y = y + shared_y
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
        offsets = [0]
        for size in self.shard_sizes:
            offsets.append(offsets[-1] + size)
        self.shard_offsets = tuple(offsets)
        self.dims = dims

    def __call__(self, indices: mx.array) -> mx.array:
        flat = indices.reshape(-1)
        mx.eval(flat)
        host_indices = [int(index) for index in flat.tolist()]
        if not host_indices:
            return self.shards[0](flat).reshape(*indices.shape, self.dims)
        if any(index < 0 or index >= self.shard_offsets[-1] for index in host_indices):
            raise IndexError("embedding index is outside the sharded vocabulary")

        shard_indices = [
            bisect_right(self.shard_offsets, index) - 1 for index in host_indices
        ]
        result = None
        for shard_index in sorted(set(shard_indices)):
            positions_list = [
                position
                for position, current_shard in enumerate(shard_indices)
                if current_shard == shard_index
            ]
            local_indices = [
                host_indices[position] - self.shard_offsets[shard_index]
                for position in positions_list
            ]
            positions = mx.array(positions_list, dtype=mx.int32)
            values = self.shards[shard_index](mx.array(local_indices, dtype=mx.int32))
            if result is None:
                result = mx.zeros((len(host_indices), self.dims), dtype=values.dtype)
            result = result.at[positions].add(values)
        return result.reshape(*indices.shape, self.dims)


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

    def _shift_right_ignore_eos(self, token_ids: mx.array, shift: int):
        if shift == 0:
            return token_ids
        batch, seq_len = token_ids.shape
        positions = mx.arange(seq_len, dtype=mx.int64)
        eos_positions = mx.where(token_ids == self.eos_token_id, positions, -1)
        previous_eos_inclusive = mx.cummax(eos_positions, axis=1)
        previous_eos = mx.concatenate(
            [mx.full((batch, 1), -1, dtype=mx.int64), previous_eos_inclusive[:, :-1]],
            axis=1,
        )
        segment_start = previous_eos + 1
        position_in_segment = positions[None] - segment_start
        source_positions = positions - shift
        gather_positions = mx.broadcast_to(
            mx.maximum(source_positions, 0)[None], (batch, seq_len)
        )
        shifted = mx.take_along_axis(token_ids, gather_positions, axis=1)
        valid = (position_in_segment >= shift) & (source_positions[None] >= 0)
        return mx.where(valid, shifted, self.eos_token_id)

    def __call__(self, input_ids: mx.array, cache: Optional[ArraysCache]):
        input_ids = input_ids.astype(mx.int64)
        batch = input_ids.shape[0]
        if cache is not None and cache[3] is not None:
            previous_context = cache[3]
        else:
            previous_context = mx.full(
                (batch, self.context_len), self.eos_token_id, dtype=mx.int64
            )

        token_history = mx.concatenate([previous_context, input_ids], axis=-1)
        if cache is not None:
            _qwen4_cache_window_update(cache, 3, token_history, self.context_len)

        shifted_tokens = [
            self._shift_right_ignore_eos(token_history, shift)
            for shift in range(self.ngram_size)
        ]
        blocks = []
        for ngram in range(2, self.ngram_size + 1):
            start = (ngram - 2) * self.heads_per_ngram
            end = start + self.heads_per_ngram
            mixed_ids = shifted_tokens[0] * self.layer_multipliers[0]
            for position in range(1, ngram):
                mixed_ids = mx.bitwise_xor(
                    mixed_ids,
                    shifted_tokens[position] * self.layer_multipliers[position],
                )
            sizes = self.ngram_heads_vocab_sizes[start:end]
            offsets = self.ngram_heads_offsets[start:end]
            ngram_ids = mixed_ids[..., None] % sizes[None, None]
            blocks.append(ngram_ids + offsets[None, None])

        ngram_ids = mx.concatenate(blocks, axis=-1)[:, -input_ids.shape[1] :]
        embeddings = self.ngram_embedding(ngram_ids)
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

        mixed, hyper_input, injection_weights = self.attn_hyper_connection(
            hidden_states
        )
        if self.is_linear:
            branch = self.linear_attn(mixed, mask=mask, cache=cache)
        else:
            branch = self.self_attn(
                mixed, mask=mask, cache=cache, position_ids=position_ids
            )
        injection = branch[..., None, :] * injection_weights[..., None]
        hidden_states = hyper_input + injection.reshape(*hyper_input.shape)

        mixed, hyper_input, injection_weights = self.mlp_hyper_connection(hidden_states)
        branch = self.mlp(mixed)
        injection = branch[..., None, :] * injection_weights[..., None]
        return hyper_input + injection.reshape(*hyper_input.shape)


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
        if (
            hidden_states.shape[0] > 1
            and hidden_states.shape[1] > 1
            and fa_cache is not None
            and hasattr(fa_cache, "extract")
            and hasattr(fa_cache.__class__, "merge")
            and isinstance(getattr(fa_cache, "offset", None), mx.array)
            and fa_cache.offset.ndim > 0
        ):
            query_left_padding = mx.minimum(
                mx.maximum(-fa_cache.offset, 0), hidden_states.shape[1]
            )
            row_outputs = []
            row_caches = [[] for _ in cache]
            batch_offsets = []
            for cache_entry in cache:
                offsets = getattr(cache_entry, "offset", None)
                if (
                    isinstance(offsets, mx.array)
                    and offsets.ndim > 0
                    and offsets.size >= hidden_states.shape[0]
                ):
                    batch_offsets.append(offsets[: hidden_states.shape[0]])
                else:
                    batch_offsets.append(None)

            for row, pad in enumerate(query_left_padding.tolist()):
                pad = min(max(int(pad), 0), hidden_states.shape[1])
                current_cache = []
                for cache_entry in cache:
                    if cache_entry is None:
                        current_cache.append(None)
                    elif isinstance(cache_entry, BatchQSAKVCache):
                        current_cache.append(cache_entry.extract(row))
                    else:
                        current_cache.append(_extract_row_cache(cache_entry, row))
                if pad == hidden_states.shape[1]:
                    row_outputs.append(mx.zeros_like(hidden_states[row : row + 1]))
                    for index, cache_entry in enumerate(current_cache):
                        layer = self.layers[index]
                        if (
                            isinstance(cache_entry, ArraysCache)
                            and "ple" in layer
                            and cache_entry[3] is None
                        ):
                            embedding = layer.ple.ple_embedding
                            cache_entry[3] = mx.full(
                                (1, embedding.context_len),
                                embedding.eos_token_id,
                                dtype=mx.int64,
                            )
                        row_caches[index].append(cache_entry)
                    continue

                row_position_ids = None
                if position_ids is not None:
                    if position_ids.ndim == 2:
                        row_position_ids = position_ids[row : row + 1, pad:]
                    else:
                        row_position_ids = position_ids[:, row : row + 1, pad:]
                row_mask = mask
                if isinstance(mask, mx.array) and mask.ndim == 2:
                    row_mask = mask[row : row + 1, pad:]
                row_output = self(
                    inputs[row : row + 1, pad:],
                    inputs_embeds=hidden_states[row : row + 1, pad:],
                    mask=row_mask,
                    cache=current_cache,
                    position_ids=row_position_ids,
                )
                if pad > 0:
                    row_output = _pad_row_time(row_output, pad, hidden_states.shape[1])
                row_outputs.append(row_output)
                for index, cache_entry in enumerate(current_cache):
                    row_caches[index].append(cache_entry)

            for index, entries in enumerate(row_caches):
                if cache[index] is None:
                    continue
                if hasattr(cache[index].__class__, "merge"):
                    previous = cache[index]
                    pending_right = getattr(
                        getattr(previous, "kv_cache", previous),
                        "_right_padding",
                        None,
                    )
                    merged = cache[index].__class__.merge(entries)
                    merged = _restore_batch_padding_metadata(
                        merged,
                        batch_offsets[index],
                        hidden_states.shape[1],
                    )
                    if pending_right is not None:
                        kv = getattr(merged, "kv_cache", merged)
                        if hasattr(kv, "_right_padding"):
                            kv._right_padding = pending_right
                    cache[index] = merged
            return mx.concatenate(row_outputs, axis=0)

        hidden_states = mx.tile(hidden_states, (1, 1, self.args.hc_count))
        fa_mask = _create_qwen4_exp_attention_mask(hidden_states, cache[self.fa_idx])
        ssm_mask = _create_qwen3_5_ssm_mask(hidden_states, cache[self.ssm_idx])
        if mask is not None and isinstance(mask, mx.array) and mask.ndim == 2:
            ssm_mask = mask

        for layer, layer_cache in zip(self.layers, cache):
            layer_mask = ssm_mask if layer.is_linear else fa_mask
            hidden_states = layer(
                hidden_states,
                inputs,
                mask=layer_mask,
                cache=layer_cache,
                position_ids=position_ids,
            )
        return self.hyper_connection_mixer(hidden_states)


# ---------------------------------------------------------------------------
# QSA dispatch (ported from mlx_vlm.models.qwen4_exp.qsa_kernel)


class QSAExecutionPlan(str, Enum):
    """Concrete attention implementation selected for one QSA invocation."""

    INDEXED_SPARSE_PREFILL = "indexed_sparse_prefill"
    DENSE_DECODE = "dense_decode"
    DENSE_MASKED = "dense_masked"
    DENSE_SHORT_CONTEXT = "dense_short_context"
    DENSE_UNSUPPORTED = "dense_unsupported"


_QSA_SPARSE_ATTENTION_SOURCE = r"""
    uint row_idx = threadgroup_position_in_grid.y;
    uint simd_gid = simdgroup_index_in_threadgroup;
    uint simd_lid = thread_index_in_simdgroup;

    constexpr int BN = 32;
    constexpr int BD = 32;
    constexpr int qk_per_thread = D_SIZE / BD;
    constexpr int v_per_thread = D_SIZE / BD;

    typedef float U;
    thread U q[qk_per_thread];
    thread U o[v_per_thread];
    threadgroup U outputs[BN * BD];
    threadgroup U max_scores[BN];
    threadgroup U sum_exp_scores[BN];

    int key_length = int(k_size[0]);
    int query_idx = int(row_idx % Q_LEN);
    int batch_head_idx = int(row_idx / Q_LEN);
    int batch_idx = batch_head_idx / NUM_Q_HEADS;
    int q_head_idx = batch_head_idx - batch_idx * NUM_Q_HEADS;
    int kv_head_idx = q_head_idx / GQA_FACTOR;
    int query_end = int(query_ends[batch_idx * Q_LEN + query_idx]);

    const device T* qptr =
        queries + ((batch_head_idx * Q_LEN + query_idx) * D_SIZE) +
        int(simd_lid) * qk_per_thread;
    device T* optr =
        out + ((batch_head_idx * Q_LEN + query_idx) * D_SIZE) +
        int(simd_gid) * v_per_thread;

    U s = U(scale[0]);
    for (int i = 0; i < qk_per_thread; ++i) {
        q[i] = s * static_cast<U>(qptr[i]);
    }
    for (int i = 0; i < v_per_thread; ++i) {
        o[i] = 0;
    }

    int blocks_offset = (batch_idx * Q_LEN + query_idx) * TOPK_BLOCKS;
    U max_score = -3.4028234663852886e38f;
    U sum_exp_score = 0;

    for (int selected_idx = int(simd_gid); selected_idx < SELECTED_LENGTH;
         selected_idx += BN) {
        int block_slot = selected_idx / BLOCK_SIZE;
        int block_offset = selected_idx - block_slot * BLOCK_SIZE;
        int block_idx = int(block_indices[blocks_offset + block_slot]);
        int key_pos = block_idx * BLOCK_SIZE + block_offset;
        bool valid = block_idx >= 0 && key_pos < key_length && key_pos < query_end;

        U score = -3.4028234663852886e38f;
        if (valid) {
            const device T* kptr =
                keys + (((batch_idx * NUM_KV_HEADS + kv_head_idx) * key_length +
                         key_pos) * D_SIZE) +
                int(simd_lid) * qk_per_thread;
            score = 0;
            for (int j = 0; j < qk_per_thread; ++j) {
                score += q[j] * static_cast<U>(kptr[j]);
            }
            score = simd_sum(score);
        }

        U new_max = max(max_score, score);
        U factor = fast::exp(max_score - new_max);
        U exp_score = valid ? fast::exp(score - new_max) : U(0);
        max_score = new_max;
        sum_exp_score = sum_exp_score * factor + exp_score;

        if (valid) {
            const device T* vptr =
                values + (((batch_idx * NUM_KV_HEADS + kv_head_idx) * key_length +
                           key_pos) * D_SIZE) +
                int(simd_lid) * v_per_thread;
            for (int j = 0; j < v_per_thread; ++j) {
                o[j] = o[j] * factor + exp_score * static_cast<U>(vptr[j]);
            }
        } else {
            for (int j = 0; j < v_per_thread; ++j) {
                o[j] *= factor;
            }
        }
    }

    int tail_start = (query_end / BLOCK_SIZE) * BLOCK_SIZE;
    int tail_pos = tail_start + int(simd_gid);
    bool valid_tail = tail_pos < query_end && tail_pos < key_length;
    if (valid_tail) {
        const device T* kptr =
            keys + (((batch_idx * NUM_KV_HEADS + kv_head_idx) * key_length +
                     tail_pos) * D_SIZE) +
            int(simd_lid) * qk_per_thread;
        U score = 0;
        for (int j = 0; j < qk_per_thread; ++j) {
            score += q[j] * static_cast<U>(kptr[j]);
        }
        score = simd_sum(score);

        U new_max = max(max_score, score);
        U factor = fast::exp(max_score - new_max);
        U exp_score = fast::exp(score - new_max);
        max_score = new_max;
        sum_exp_score = sum_exp_score * factor + exp_score;

        const device T* vptr =
            values + (((batch_idx * NUM_KV_HEADS + kv_head_idx) * key_length +
                       tail_pos) * D_SIZE) +
            int(simd_lid) * v_per_thread;
        for (int j = 0; j < v_per_thread; ++j) {
            o[j] = o[j] * factor + exp_score * static_cast<U>(vptr[j]);
        }
    }

    if (simd_lid == 0) {
        max_scores[simd_gid] = max_score;
        sum_exp_scores[simd_gid] = sum_exp_score;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    max_score = max_scores[simd_lid];
    U new_max = simd_max(max_score);
    U factor = fast::exp(max_score - new_max);
    U total_sum = simd_sum(sum_exp_scores[simd_lid] * factor);

    for (int i = 0; i < v_per_thread; ++i) {
        outputs[simd_lid * BD + simd_gid] = o[i];
        threadgroup_barrier(mem_flags::mem_threadgroup);
        o[i] = simd_sum(outputs[simd_gid * BD + simd_lid] * factor);
        o[i] = total_sum == 0 ? U(0) : (o[i] / total_sum);
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    if (simd_lid == 0) {
        for (int i = 0; i < v_per_thread; ++i) {
            optr[i] = static_cast<T>(o[i]);
        }
    }
"""


@lru_cache(maxsize=None)
def _qsa_sparse_attention_kernel(
    dtype,
    d_size: int,
    selected_length: int,
    block_size: int,
    topk_blocks: int,
    q_heads: int,
    kv_heads: int,
):
    dtype_name = {mx.bfloat16: "bf16", mx.float16: "fp16"}.get(dtype, "unk")
    return mx.fast.metal_kernel(
        name=(
            "qwen4_moe_qsa_sparse_attention_"
            f"{dtype_name}_d{d_size}_s{selected_length}_b{block_size}_"
            f"k{topk_blocks}_qh{q_heads}_kh{kv_heads}"
        ),
        input_names=[
            "queries",
            "keys",
            "values",
            "block_indices",
            "query_ends",
            "scale",
            "k_size",
        ],
        output_names=["out"],
        header="#include <metal_simdgroup>\nusing namespace metal;\n",
        source=_QSA_SPARSE_ATTENTION_SOURCE,
    )


@lru_cache(maxsize=128)
def _qsa_sparse_attention_scalars(scale: float, key_length: int):
    return (
        mx.array([scale], dtype=mx.float32),
        mx.array([key_length], dtype=mx.int32),
    )


def select_qsa_execution_plan(
    queries: mx.array,
    keys: mx.array,
    values: mx.array,
    block_indices: mx.array,
    query_ends: mx.array,
    *,
    block_size: int,
    causal: bool,
    allow_sparse_decode: bool = False,
) -> QSAExecutionPlan:
    """Select one QSA implementation without evaluating MLX arrays."""

    if not causal:
        return QSAExecutionPlan.DENSE_MASKED
    if (
        not isinstance(queries, mx.array)
        or not isinstance(keys, mx.array)
        or not isinstance(values, mx.array)
        or not isinstance(block_indices, mx.array)
        or not isinstance(query_ends, mx.array)
        or queries.ndim != 4
        or keys.ndim != 4
        or values.ndim != 4
        or block_indices.ndim != 3
        or query_ends.ndim != 2
    ):
        return QSAExecutionPlan.DENSE_UNSUPPORTED

    batch, q_heads, query_length, d_size = queries.shape
    kv_heads = keys.shape[1]
    topk_blocks = block_indices.shape[-1]
    selected_length = topk_blocks * block_size
    if query_length <= 1 and not allow_sparse_decode:
        return QSAExecutionPlan.DENSE_DECODE
    if kv_heads <= 0 or block_size <= 0 or selected_length <= 0:
        return QSAExecutionPlan.DENSE_SHORT_CONTEXT
    if (
        queries.dtype not in (mx.bfloat16, mx.float16)
        or keys.dtype != queries.dtype
        or values.dtype != queries.dtype
        or mx.default_device() != mx.gpu
        or not mx.metal.is_available()
        or batch != block_indices.shape[0]
        or batch != query_ends.shape[0]
        or query_length != block_indices.shape[1]
        or query_length != query_ends.shape[1]
        or values.shape != keys.shape
        or q_heads % kv_heads != 0
        or d_size != values.shape[-1]
        or d_size % 32 != 0
    ):
        return QSAExecutionPlan.DENSE_UNSUPPORTED
    return QSAExecutionPlan.INDEXED_SPARSE_PREFILL


def qsa_sparse_attention(
    queries: mx.array,
    keys: mx.array,
    values: mx.array,
    block_indices: mx.array,
    query_ends: mx.array,
    *,
    scale: float,
    block_size: int,
    allow_sparse_decode: bool = False,
    _plan: Optional[QSAExecutionPlan] = None,
) -> mx.array:
    """Attend directly to QSA-selected blocks without gathering or a dense mask."""

    plan = _plan or select_qsa_execution_plan(
        queries,
        keys,
        values,
        block_indices,
        query_ends,
        block_size=block_size,
        causal=True,
        allow_sparse_decode=allow_sparse_decode,
    )
    if plan is not QSAExecutionPlan.INDEXED_SPARSE_PREFILL:
        raise ValueError(
            "The indexed QSA kernel was called for an incompatible execution "
            f"plan: {plan.value}."
        )

    batch, q_heads, query_length, d_size = queries.shape
    kv_heads = keys.shape[1]
    key_length = keys.shape[2]
    topk_blocks = block_indices.shape[-1]
    selected_length = topk_blocks * block_size

    queries = mx.contiguous(queries)
    keys = mx.contiguous(keys)
    values = mx.contiguous(values)
    block_indices = mx.contiguous(mx.sort(block_indices.astype(mx.int32), axis=-1))
    query_ends = mx.contiguous(query_ends.astype(mx.int32))
    scale_array, key_length_array = _qsa_sparse_attention_scalars(
        float(scale), int(key_length)
    )
    kernel = _qsa_sparse_attention_kernel(
        queries.dtype,
        int(d_size),
        int(selected_length),
        int(block_size),
        int(topk_blocks),
        int(q_heads),
        int(kv_heads),
    )
    return kernel(
        inputs=[
            queries,
            keys,
            values,
            block_indices,
            query_ends,
            scale_array,
            key_length_array,
        ],
        template=[
            ("T", queries.dtype),
            ("D_SIZE", int(d_size)),
            ("Q_LEN", int(query_length)),
            ("NUM_Q_HEADS", int(q_heads)),
            ("NUM_KV_HEADS", int(kv_heads)),
            ("GQA_FACTOR", int(q_heads // kv_heads)),
            ("BLOCK_SIZE", int(block_size)),
            ("TOPK_BLOCKS", int(topk_blocks)),
            ("SELECTED_LENGTH", int(selected_length)),
        ],
        grid=(1024, batch * q_heads * query_length, 1),
        threadgroup=(1024, 1, 1),
        output_shapes=[queries.shape],
        output_dtypes=[queries.dtype],
    )[0]


def dispatch_qsa_attention(
    queries: mx.array,
    keys: mx.array,
    values: mx.array,
    block_indices: mx.array,
    query_ends: mx.array,
    *,
    cache,
    scale: float,
    block_size: int,
    causal: bool,
    mask: Optional[mx.array],
    mask_factory: Callable[[], mx.array],
    allow_sparse_decode: bool = False,
) -> mx.array:
    """Dispatch one QSA invocation to indexed or masked dense attention."""

    plan = select_qsa_execution_plan(
        queries,
        keys,
        values,
        block_indices,
        query_ends,
        block_size=block_size,
        causal=causal,
        allow_sparse_decode=allow_sparse_decode,
    )
    if plan is QSAExecutionPlan.INDEXED_SPARSE_PREFILL:
        return qsa_sparse_attention(
            queries,
            keys,
            values,
            block_indices,
            query_ends,
            scale=scale,
            block_size=block_size,
            _plan=plan,
        )
    if mask is None:
        mask = mask_factory()
    return scaled_dot_product_attention(
        queries,
        keys,
        values,
        cache=cache,
        scale=scale,
        mask=mask,
    )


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


def _dequantize_fp8_weight(weight: mx.array, scale_inv: mx.array, block_size: int = 128):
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
    if key.startswith(
        ("layers.", "embed_tokens.", "hyper_connection_mixer.", "norm.")
    ):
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
        return cls(
            **{
                k: v
                for k, v in params.items()
                if k in cls.__dataclass_fields__
            }
        )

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
        if (
            "type" not in self.rope_parameters
            and "rope_type" in self.rope_parameters
        ):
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
            raise ValueError("indexer_budget must be divisible by indexer_compress_ratio")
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

    # -- speculative verification hooks (ported from mlx_vlm qwen4_exp) ----

    def _mtp_logits_hidden(self, hidden: mx.array) -> mx.array:
        hc_width = self.args.hc_count * self.args.hidden_size
        if hidden.shape[-1] == hc_width:
            return _QWEN4_BATCH_INVARIANT_FORWARD._hyper_connection(
                self.model.hyper_connection_mixer, hidden
            )
        return hidden

    def speculative_logits_from_hidden(self, hidden: mx.array) -> mx.array:
        hidden = self._mtp_logits_hidden(hidden)
        if self.args.tie_word_embeddings:
            return self.model.embed_tokens.as_linear(hidden)
        out = _QWEN4_BATCH_INVARIANT_FORWARD.quantized_linear(self.lm_head, hidden)
        if out is not None:
            return out
        return self.lm_head(hidden)

    def speculative_argmax_from_hidden(self, hidden: mx.array):
        hidden = self._mtp_logits_hidden(hidden)
        if not self.args.tie_word_embeddings:
            out = _QWEN4_BATCH_INVARIANT_FORWARD.quantized_argmax(self.lm_head, hidden)
            if out is not None:
                return out
        logits = (
            self.model.embed_tokens.as_linear(hidden)
            if self.args.tie_word_embeddings
            else self.lm_head(hidden)
        )
        return mx.argmax(logits, axis=-1)

    def speculative_draft_hidden(self, hidden: mx.array) -> mx.array:
        expected = self.args.hc_count * self.args.hidden_size
        if hidden.ndim != 3 or hidden.shape[-1] != expected:
            raise ValueError(
                "Qwen4 MTP expects target hidden shape "
                "[batch, tokens, hc_count * hidden_size]."
            )
        return hidden

    def _speculative_verify(self, inputs: mx.array, cache, sampler=None):
        batch, length = inputs.shape
        mx.async_eval([entry.state for entry in cache])
        transaction = start_speculative_cache(cache, inputs.shape[1])
        try:
            output = _QWEN4_BATCH_INVARIANT_FORWARD(
                self,
                inputs,
                cache=cache,
                position_ids=None,
                skip_logits=sampler is None,
            )
            rollback_state = transaction
            hidden = output.hidden_states[-1]
            if sampler is None:
                return hidden, {}, rollback_state
            return hidden, {}, rollback_state, sampler(output.logits)
        except BaseException:
            transaction.abort()
            raise

    def speculative_verify_hidden(self, inputs: mx.array, cache):
        return self._speculative_verify(inputs, cache)

    def speculative_verify_logits(self, inputs: mx.array, cache, sampler):
        return self._speculative_verify(inputs, cache, sampler)

    @property
    def layers(self):
        return self.model.layers

    def make_cache(self):
        return [
            Qwen4LinearCache(size=4 if "ple" in layer else 2)
            if layer.is_linear
            else QSAKVCache()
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
                shard_inplace(
                    linear_attn.conv1d, conv_sharding(key_dim), group=group
                )
                linear_attn.conv1d.groups //= N
                shard_inplace(
                    linear_attn.in_proj_qkv,
                    "all-to-sharded",
                    segments=[key_dim, 2 * key_dim],
                    group=group,
                )
                shard_inplace(
                    linear_attn.in_proj_z, "all-to-sharded", group=group
                )
                shard_inplace(
                    linear_attn.in_proj_b, "all-to-sharded", group=group
                )
                shard_inplace(
                    linear_attn.in_proj_a, "all-to-sharded", group=group
                )
                linear_attn.dt_bias = mx.contiguous(
                    mx.split(linear_attn.dt_bias, N)[rank]
                )
                linear_attn.A_log = mx.contiguous(
                    mx.split(linear_attn.A_log, N)[rank]
                )
                shard_inplace(
                    linear_attn.out_proj, "sharded-to-all", group=group
                )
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
            shard_inplace(
                mlp.shared_expert.gate_proj, "all-to-sharded", group=group
            )
            shard_inplace(
                mlp.shared_expert.down_proj, "sharded-to-all", group=group
            )
            shard_inplace(
                mlp.shared_expert.up_proj, "all-to-sharded", group=group
            )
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
        shard_present = any(
            ".ngram_embedding.shards." in key for key in weights
        )
        for key, value in weights.items():
            key = _NGRAM_SHARD_RE.sub(r".ngram_embedding.shards.\1", key)
            if key.endswith(".ngram_embedding.weight"):
                base, remainder = divmod(value.shape[0], self.args.split_ngram_parts)
                offset = 0
                for index in range(self.args.split_ngram_parts):
                    size = base + (index < remainder)
                    shard_key = (
                        key.removesuffix("weight") + f"shards.{index}.weight"
                    )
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


# ---------------------------------------------------------------------------
# Exact speculative verifier (ported from mlx_vlm v0.8.3+adurham.9:
# models/qwen3_5/speculative_verifier.py + models/qwen4_exp/language.py)
# ---------------------------------------------------------------------------


@mx.compile
def _qwen4_inject(branch, hyper_input, injection_weights):
    injection = branch[..., None, :] * injection_weights[..., None]
    return hyper_input + injection.reshape(*hyper_input.shape)


@mx.compile
def _qwen4_normalize_gated_delta_qk(q, k):
    scale = q.shape[-1] ** -0.5
    q = q * mx.rsqrt(mx.sum(mx.square(q), axis=-1, keepdims=True) + 1e-6)
    k = k * mx.rsqrt(mx.sum(mx.square(k), axis=-1, keepdims=True) + 1e-6)
    return q * scale, k


def _kv_sequence_length(keys) -> int:
    if isinstance(keys, mx.array) or hasattr(keys, "shape"):
        return keys.shape[-2]
    if type(keys) in (tuple, list):
        return keys[0].shape[-2]
    return keys.shape[-2]


def _slice_kv_sequence(state, end: int):
    if type(state) in (tuple, list):
        return type(state)(x[:, :, :end, :] for x in state)
    return state[:, :, :end, :]


def _qwen3_5_lengths_info(cache):
    lengths = getattr(cache, "lengths", None)
    if not (isinstance(lengths, mx.array) and lengths.ndim > 0 and lengths.size > 0):
        return None
    return min(int(v) for v in lengths.tolist())


def _qwen3_5_advance_lengths_info(cache, steps: int):
    # Only used to skip mask construction in the fork; our mask helpers read
    # lengths directly, so this is a no-op kept for parity of the verifier code.
    del cache, steps


def _set_qwen3_5_decode_left_padding(caches, layers, pads):
    if caches is None:
        return
    for layer, cache_entry in zip(layers, caches):
        if layer.is_linear or cache_entry is None:
            continue
        if pads is None:
            if hasattr(cache_entry, "_qwen3_5_decode_left_padding"):
                delattr(cache_entry, "_qwen3_5_decode_left_padding")
        else:
            cache_entry._qwen3_5_decode_left_padding = pads


def _qwen3_5_ragged_decode_attention(queries, keys, values, pads, scale):
    # The single-stream MTP path never left-pads; return None so the portable
    # row-loop fallback below is used (ported verbatim from the fork).
    return None


def _qwen3_5_left_padded_attention(
    queries: mx.array,
    keys: mx.array,
    values: mx.array,
    *,
    cache,
    scale: float,
    mask: Optional[mx.array],
) -> Optional[mx.array]:
    if hasattr(cache, "bits") or queries.ndim != 4 or keys.ndim != 4:
        return None

    pads = getattr(cache, "_qwen3_5_decode_left_padding", None)
    if pads is None:
        left_padding_info = _qwen3_5_left_padding_info(cache)
        if left_padding_info is None or left_padding_info[1] <= 0:
            return None
        pads = list(left_padding_info[0])
    if max(pads) <= 0:
        return None

    output = _qwen3_5_ragged_decode_attention(queries, keys, values, pads, scale)
    if output is not None:
        return output

    row_outputs = {}
    for pad in sorted(set(pads)):
        rows = [i for i, row_pad in enumerate(pads) if row_pad == pad]
        row_idx = mx.array(rows, dtype=mx.int32)
        group_queries = mx.take(queries, row_idx, axis=0)
        group_keys = mx.take(keys, row_idx, axis=0)[:, :, pad:, :]
        group_values = mx.take(values, row_idx, axis=0)[:, :, pad:, :]

        if group_queries.shape[2] > 1:
            prefix_len = group_keys.shape[-2] - group_queries.shape[2]
            group_output = mx.concatenate(
                [
                    scaled_dot_product_attention(
                        group_queries[:, :, i : i + 1, :],
                        group_keys[:, :, : prefix_len + i + 1, :],
                        group_values[:, :, : prefix_len + i + 1, :],
                        cache=None,
                        scale=scale,
                        mask=None,
                    )
                    for i in range(group_queries.shape[2])
                ],
                axis=2,
            )
        else:
            group_output = scaled_dot_product_attention(
                group_queries,
                group_keys,
                group_values,
                cache=None,
                scale=scale,
                mask=None,
            )

        for j, row in enumerate(rows):
            row_outputs[row] = group_output[j : j + 1]

    return mx.concatenate([row_outputs[i] for i in range(queries.shape[0])], axis=0)


class _Qwen4VerifyOutput:
    __slots__ = ("logits", "hidden_states")

    def __init__(self, logits, hidden_states):
        self.logits = logits
        self.hidden_states = hidden_states


class Qwen3_5BatchInvariantForward:
    """Run Qwen3.5/Qwen4 rows with singleton-equivalent reductions.

    Ported from mlx_vlm.models.qwen3_5.speculative_verifier.
    """

    @staticmethod
    def _helpers():
        return sys.modules[__name__]

    def _linear(self, linear, x: mx.array) -> mx.array:
        return _target_verify_linear(linear, x)

    def _linears(self, linears, x: mx.array):
        return _target_verify_linears(linears, x)

    def _embedding_as_linear(self, embedding, x: mx.array) -> mx.array:
        return _target_verify_embedding_as_linear(embedding, x)

    def quantized_linear(self, linear, x: mx.array) -> Optional[mx.array]:
        return _target_verify_quantized_linear(linear, x)

    def quantized_argmax(
        self,
        linear,
        x: mx.array,
        token_mask: Optional[mx.array] = None,
    ) -> Optional[mx.array]:
        return _target_verify_quantized_argmax(linear, x, token_mask=token_mask)

    def can_quantized_head(self, linear) -> bool:
        return _can_target_verify_quantized_head(linear)

    def pad_token_mask(self, token_mask: mx.array, n_size: int) -> mx.array:
        return _target_verify_pad_token_mask(token_mask, n_size)

    def _attention(
        self,
        attention,
        x,
        mask,
        cache,
        position_ids,
        position_embeddings=None,
    ):
        batch, length, _ = x.shape
        q_proj_output, keys, values = self._linears(
            (attention.q_proj, attention.k_proj, attention.v_proj), x
        )
        queries, keys, values, gate, mask = attention._prepare_projected_qkv(
            q_proj_output,
            keys,
            values,
            cache,
            position_ids,
            mask,
        )

        left_padded_decode = (
            mask == "left_padded_decode" if isinstance(mask, str) else False
        )
        if left_padded_decode:
            mask = None

        output = None
        if length > 1 or left_padded_decode:
            output = _qwen3_5_left_padded_attention(
                queries,
                keys,
                values,
                cache=cache,
                scale=attention.scale,
                mask=mask,
            )

        if output is None and length == 2:
            if isinstance(mask, str) and mask == "causal":
                key_length = _kv_sequence_length(keys)
                prefix_length = key_length - length
                mask = (
                    mx.arange(key_length)[None, None, None, :]
                    < (prefix_length + mx.arange(length) + 1)[None, None, :, None]
                )
            output = scaled_dot_product_attention(
                queries,
                keys,
                values,
                cache=cache,
                scale=attention.scale,
                mask=mask,
            )
        elif output is None and length > 1:
            prefix_length = _kv_sequence_length(keys) - length
            output = mx.concatenate(
                [
                    scaled_dot_product_attention(
                        queries[:, :, index : index + 1, :],
                        _slice_kv_sequence(keys, prefix_length + index + 1),
                        _slice_kv_sequence(values, prefix_length + index + 1),
                        cache=cache,
                        scale=attention.scale,
                        mask=(
                            mask[
                                ...,
                                index : index + 1,
                                : prefix_length + index + 1,
                            ]
                            if isinstance(mask, mx.array) and mask.ndim >= 4
                            else None
                        ),
                    )
                    for index in range(length)
                ],
                axis=2,
            )
        elif output is None:
            output = scaled_dot_product_attention(
                queries,
                keys,
                values,
                cache=cache,
                scale=attention.scale,
                mask=mask,
            )

        output = output.transpose(0, 2, 1, 3).reshape(batch, length, -1)
        return self._linear(attention.o_proj, output * mx.sigmoid(gate))

    def _switch_glu(self, switch_mlp, x, indices):
        if x.ndim != 3 or not all(
            hasattr(switch_mlp, name)
            for name in ("up_proj", "gate_proj", "down_proj", "activation")
        ):
            return switch_mlp(x, indices)

        batch, length, width = x.shape
        top_k = indices.shape[-1]
        flat_x = x.reshape(batch * length, width)
        flat_indices = indices.reshape(batch * length, top_k)
        flat_x = mx.expand_dims(flat_x, (-2, -3))

        up = switch_mlp.up_proj(flat_x, flat_indices, sorted_indices=False)
        gate = switch_mlp.gate_proj(flat_x, flat_indices, sorted_indices=False)
        output = switch_mlp.down_proj(
            switch_mlp.activation(up, gate),
            flat_indices,
            sorted_indices=False,
        )
        return output.squeeze(-2).reshape(batch, length, top_k, -1)

    def _feed_forward(self, feed_forward, x):
        if hasattr(feed_forward, "switch_mlp"):
            gates = mx.softmax(
                self._linear(feed_forward.gate, x),
                axis=-1,
                precise=True,
            )
            top_k = feed_forward.top_k
            indices = mx.argpartition(gates, kth=-top_k, axis=-1)[..., -top_k:]
            indices = mx.stop_gradient(indices)
            scores = mx.take_along_axis(gates, indices, axis=-1)
            if feed_forward.norm_topk_prob:
                scores = scores / scores.sum(axis=-1, keepdims=True)

            shared_output = self._feed_forward(feed_forward.shared_expert, x)
            shared_output = (
                mx.sigmoid(self._linear(feed_forward.shared_expert_gate, x))
                * shared_output
            )
            output = self._switch_glu(feed_forward.switch_mlp, x, indices)
            output = (output * scores[..., None]).sum(axis=-2)
            return output + shared_output

        if all(
            hasattr(feed_forward, name)
            for name in ("gate_proj", "up_proj", "down_proj")
        ):
            gate, up = self._linears((feed_forward.gate_proj, feed_forward.up_proj), x)
            return self._linear(feed_forward.down_proj, swiglu(gate, up))

        return feed_forward(x)

    @staticmethod
    def _normalize_gated_delta_qk(layer, q, k):
        del layer
        return _qwen4_normalize_gated_delta_qk(q, k)

    def _gated_delta(self, layer, inputs, mask, cache):
        helpers = self._helpers()
        batch, length, _ = inputs.shape
        mixed_qkv, z, b, a = self._linears(
            (layer.in_proj_qkv, layer.in_proj_z, layer.in_proj_b, layer.in_proj_a),
            inputs,
        )
        z = z.reshape(batch, length, -1, layer.head_v_dim)

        if cache is not None and cache[0] is not None:
            conv_state = cache[0]
            if conv_state.shape[0] != batch:
                conv_state = mx.zeros(
                    (batch, layer.conv_kernel_size - 1, layer.conv_dim),
                    dtype=inputs.dtype,
                )
        else:
            conv_state = mx.zeros(
                (batch, layer.conv_kernel_size - 1, layer.conv_dim),
                dtype=inputs.dtype,
            )

        if mask is not None:
            if mask.shape[0] != batch:
                mask = None
            else:
                mixed_qkv = mx.where(mask[..., None], mixed_qkv, 0)
        conv_input = mx.concatenate([conv_state, mixed_qkv], axis=1)
        if cache is not None:
            cache.update_window(
                0,
                conv_input,
                layer.conv_kernel_size - 1,
                lengths=getattr(cache, "lengths", None),
            )

        conv_output = nn.silu(layer.conv1d(conv_input))
        q, k, v = [
            value.reshape(batch, length, heads, width)
            for value, heads, width in zip(
                mx.split(conv_output, [layer.key_dim, 2 * layer.key_dim], -1),
                [layer.num_k_heads, layer.num_k_heads, layer.num_v_heads],
                [layer.head_k_dim, layer.head_k_dim, layer.head_v_dim],
            )
        ]

        q, k = self._normalize_gated_delta_qk(layer, q, k)

        output, _ = gated_delta_update(
            q,
            k,
            v,
            a,
            b,
            layer.A_log,
            layer.dt_bias,
            mask=mask,
            use_kernel=not layer.training,
            cache=cache,
        )

        if cache is not None:
            if hasattr(cache, "advance"):
                cache.advance(length)
                helpers._qwen3_5_advance_lengths_info(cache, length)

        output = layer.norm(output, z)
        return self._linear(layer.out_proj, output.reshape(batch, length, -1))


class Qwen4BatchInvariantForward(Qwen3_5BatchInvariantForward):
    """Qwen4 forward path with batch-invariant dense reductions.

    Ported from mlx_vlm.models.qwen4_exp.language.Qwen4ExpBatchInvariantForward.
    """

    @staticmethod
    def can_quantized_head(linear):
        return supports_optimized_affine_head(linear)

    @staticmethod
    def _normalize_gated_delta_qk(layer, q, k):
        del layer
        return _qwen4_normalize_gated_delta_qk(q, k)

    def _hyper_connection(self, module, hidden_states):
        activate, mix_streams, injection_gate = _qwen4_hyper_pointwise(
            module.hc_count, module.hidden_size
        )
        normed = module.hc_norm(hidden_states)
        mix = activate(self._linear(module.input_mix_weight_down, normed))
        mixed = mix_streams(self._linear(module.input_mix_weight_up, mix), normed)
        if not hasattr(module, "block_inject_weight"):
            return mixed
        injection = injection_gate(self._linear(module.block_inject_weight, normed))
        return mixed, hidden_states, injection

    @staticmethod
    def _inject(branch, hyper_input, injection_weights):
        return _qwen4_inject(branch, hyper_input, injection_weights)

    def _ple(self, module, hidden_states, input_ids, cache, mask):
        embeddings = module.ple_embedding(input_ids, cache)
        keys = module.norm_key(self._linear(module.key_proj, embeddings)).reshape(
            *hidden_states.shape[:-1], module.hc_count, module.hidden_size
        )
        values = self._linear(module.value_proj, embeddings)
        queries = module.norm_query(hidden_states).reshape(
            *hidden_states.shape[:-1], module.hc_count, module.hidden_size
        )
        gate = mx.sum(keys * queries, axis=-1, keepdims=True) / math.sqrt(
            module.hidden_size
        )
        gate = mx.sign(gate) * mx.sqrt(mx.maximum(mx.abs(gate), 1e-6))
        gated_values = (mx.sigmoid(gate) * values[..., None, :]).reshape(
            *hidden_states.shape
        )
        normed = module.norm_conv(gated_values)
        if mask is not None and isinstance(mask, mx.array) and mask.ndim == 2:
            gated_values = mx.where(mask[..., None], gated_values, 0)
            normed = mx.where(mask[..., None], normed, 0)

        return gated_values + module._short_conv(normed, cache)

    def _qsa_attention(self, attention, hidden_states, cache, position_ids, mask):
        padding_info = _qwen3_5_left_padding_info(cache)
        standard_causal = padding_info is None or padding_info[1] == 0
        past_index_len = getattr(cache, "index_offset", getattr(cache, "offset", 0))
        sparse_start = (
            attention.indexer.block_topk + 1
        ) * attention.indexer.compress_ratio
        sparse_active = (
            not isinstance(past_index_len, mx.array)
            and int(past_index_len) + 1 >= sparse_start
        )
        crosses_sparse_start = (
            not isinstance(past_index_len, mx.array)
            and int(past_index_len) + 1
            < sparse_start
            <= int(past_index_len) + hidden_states.shape[1]
        )
        step = 1 if crosses_sparse_start else 2
        if (
            hidden_states.shape[1] > step
            and standard_causal
            and (sparse_active or crosses_sparse_start)
        ):
            return mx.concatenate(
                [
                    self._qsa_attention(
                        attention,
                        hidden_states[:, index : index + step],
                        cache,
                        (
                            None
                            if position_ids is None
                            else position_ids[..., index : index + step]
                        ),
                        None,
                    )
                    for index in range(0, hidden_states.shape[1], step)
                ],
                axis=1,
            )
        projected = self._linear(attention.indexer.index_qk_proj, hidden_states)
        if hidden_states.shape[1] > 2 or (
            isinstance(mask, str) and mask == "left_padded_decode"
        ):
            qsa_mask = attention.indexer.from_projected(projected, cache, position_ids)
            if qsa_mask is not None:
                if mask is None or (isinstance(mask, str) and mask == "causal"):
                    mask = qsa_mask
                elif isinstance(mask, mx.array):
                    if mask.dtype == mx.bool_:
                        mask = mask & qsa_mask
                    else:
                        sparse_bias = mx.where(qsa_mask, 0.0, -mx.inf).astype(
                            mask.dtype
                        )
                        mask = mask + sparse_bias
            return self._attention(
                attention,
                hidden_states,
                mask,
                cache,
                position_ids,
                None,
            )

        selection = attention.indexer.select_from_projected(
            projected, cache, position_ids
        )
        if (
            selection is None
            or selection.key_len // attention.indexer.compress_ratio
            <= attention.indexer.block_topk
        ):
            return self._attention(
                attention,
                hidden_states,
                mask,
                cache,
                position_ids,
                None,
            )

        standard_causal = selection.zero_padding
        sparse_candidate = standard_causal
        qsa_mask = None if sparse_candidate else attention.indexer.build_mask(selection)
        if qsa_mask is not None:
            if standard_causal:
                mask = qsa_mask
            elif isinstance(mask, mx.array):
                if mask.dtype == mx.bool_:
                    mask = mask & qsa_mask
                else:
                    sparse_bias = mx.where(qsa_mask, 0.0, -mx.inf).astype(mask.dtype)
                    mask = mask + sparse_bias

        batch, length, _ = hidden_states.shape
        q_proj, keys, values = self._linears(
            (attention.q_proj, attention.k_proj, attention.v_proj), hidden_states
        )
        queries, keys, values, gate, mask = attention._prepare_projected_qkv(
            q_proj,
            keys,
            values,
            cache,
            position_ids,
            None if sparse_candidate else mask,
        )
        output = dispatch_qsa_attention(
            queries,
            keys,
            values,
            selection.selected_blocks,
            selection.query_ends,
            cache=cache,
            scale=attention.scale,
            block_size=attention.indexer.compress_ratio,
            causal=standard_causal,
            mask=mask,
            mask_factory=lambda: attention.indexer.build_mask(selection),
            allow_sparse_decode=True,
        )
        output = output.transpose(0, 2, 1, 3).reshape(batch, length, -1)
        return self._linear(attention.o_proj, output * mx.sigmoid(gate))

    def _layer(
        self,
        layer,
        hidden,
        input_ids,
        mask,
        cache,
        position_ids,
    ):
        if "ple" in layer:
            hidden = hidden + self._ple(
                layer.ple,
                hidden,
                input_ids,
                cache,
                mask,
            )

        mixed, hyper_input, injection = self._hyper_connection(
            layer.attn_hyper_connection, hidden
        )
        if layer.is_linear:
            branch = self._gated_delta(layer.linear_attn, mixed, mask, cache)
        else:
            branch = self._qsa_attention(
                layer.self_attn,
                mixed,
                cache,
                position_ids,
                mask,
            )
        hidden = self._inject(branch, hyper_input, injection)

        mixed, hyper_input, injection = self._hyper_connection(
            layer.mlp_hyper_connection, hidden
        )
        branch = self._feed_forward(layer.mlp, mixed)
        return self._inject(branch, hyper_input, injection)

    def _model(
        self,
        model,
        inputs,
        cache,
        inputs_embeds,
        position_ids,
    ):
        hidden = model.embed_tokens(inputs) if inputs_embeds is None else inputs_embeds
        hidden = mx.tile(hidden, (1, 1, model.args.hc_count))
        if cache is None:
            cache = [None] * len(model.layers)
        fa_mask = _create_qwen4_exp_attention_mask(hidden, cache[model.fa_idx])
        ssm_mask = _create_qwen3_5_ssm_mask(hidden, cache[model.ssm_idx])
        decode_left_padding = (
            getattr(cache[model.fa_idx], "_qwen3_5_decode_left_padding", None)
            if isinstance(fa_mask, str) and fa_mask == "left_padded_decode"
            else None
        )
        _set_qwen3_5_decode_left_padding(cache, model.layers, decode_left_padding)
        for layer, layer_cache in zip(model.layers, cache):
            layer_mask = ssm_mask if layer.is_linear else fa_mask
            hidden = self._layer(
                layer,
                hidden,
                inputs,
                layer_mask,
                layer_cache,
                position_ids,
            )
            mx.async_eval(hidden)
        return hidden

    def __call__(
        self,
        language_model,
        inputs,
        *,
        cache=None,
        inputs_embeds=None,
        position_ids=None,
        skip_logits=False,
    ):
        hidden = self._model(
            language_model.model,
            inputs,
            cache,
            inputs_embeds,
            position_ids,
        )
        logits_hidden = self._hyper_connection(
            language_model.model.hyper_connection_mixer, hidden
        )
        if skip_logits:
            logits = None
        elif language_model.args.tie_word_embeddings:
            logits = self._embedding_as_linear(
                language_model.model.embed_tokens, logits_hidden
            )
        else:
            logits = self._linear(language_model.lm_head, logits_hidden)
        return _Qwen4VerifyOutput(logits=logits, hidden_states=[hidden])


_QWEN4_BATCH_INVARIANT_FORWARD = Qwen4BatchInvariantForward()
