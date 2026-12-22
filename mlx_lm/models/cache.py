# Copyright © 2023 Apple Inc.

import copy
import os
from collections import deque
from dataclasses import dataclass
from typing import Any, Dict, List, Optional

import mlx.core as mx
import mlx.nn as nn
from mlx.utils import tree_flatten, tree_map, tree_reduce, tree_unflatten

from .base import create_causal_mask


# Eager detach of cache state. Without this, RotatingKVCache (and peers)
# accumulate a graph chain back through every prior decode step in
# self.keys / self.values: each step's SliceUpdate has the previous step's
# SliceUpdate output as an input. mx.eval is supposed to detach evaluated
# nodes during graph traversal, but in practice the cache state survives
# across step boundaries and the chain grows linearly (~43 ArrayDescs per
# decoded token on DSv4-Flash-6bit, one quad per layer per token).
#
# Mechanism: after mx.eval has fired and the per-step graph is materialized,
# call eager_detach_caches() to walk every cache's mx.array attributes and
# clear primitive/inputs/siblings. Metadata-only — no GPU work, no sync.
#
# Must run AFTER mx.eval, never before. Detaching an unscheduled array
# breaks subsequent eval ("Attempting to eval an array without a primitive").
#
# Set MLX_LM_EAGER_DETACH_CACHES=0 to disable (default on).
def _eager_detach_caches_enabled() -> bool:
    val = os.environ.get("MLX_LM_EAGER_DETACH_CACHES", "1")
    return val not in ("0", "", "false", "False")


_EAGER_DETACH_CACHES = _eager_detach_caches_enabled()
_HAS_DETACH = hasattr(mx, "detach")


def _eager_eval_caches_enabled() -> bool:
    """Stronger version of the detach hook: force a synchronous mx.eval on
    cache state per step. Materializes the SliceUpdate chain (status →
    evaluated) which then triggers eval's internal detach. More expensive
    than mx.detach (kicks GPU work + waits for fence) but works even when
    the cache state isn't reached by the regular per-step async_eval —
    e.g. when TP shards the per-step graph across nodes and the local
    cache primitive runs on the other rank.

    Default off. Set MLX_LM_EAGER_EVAL_CACHES=1 to enable.
    """
    val = os.environ.get("MLX_LM_EAGER_EVAL_CACHES", "0")
    return val not in ("0", "", "false", "False")


_EAGER_EVAL_CACHES = _eager_eval_caches_enabled()


# Cache instance attributes that may hold mx.array (or tuples / lists of
# them) and benefit from eager detach. Keeping this as a module-level
# allowlist avoids walking every Python attribute (slow, surprises) and
# avoids detaching attrs that aren't supposed to be detached.
#
# Restricted to keys/values: those are the canonical KV cache attributes on
# RotatingKVCache / KVCache / QuantizedKVCache, and they're the ones whose
# SliceUpdate chain accumulates per step. PoolingCache fields
# (_pool_storage, buf_kv, etc.) are intentionally NOT detached here:
# eager-detaching them between steps caused
#   RuntimeError: [eval] Attempting to eval an array without a primitive
# on the next forward pass — the staging buffers are populated speculatively
# and aren't always in the current async_eval's dependency tree, so the
# detach can clear an unscheduled primitive that a later step still needs.
_CACHE_DETACH_ATTRS = (
    "keys",
    "values",
)


def _flatten_arrays(value: Any, out: list[Any]) -> None:
    """Append every mx.array leaf inside value to out."""
    if value is None:
        return
    if isinstance(value, mx.array):
        out.append(value)
        return
    if isinstance(value, (list, tuple)):
        for v in value:
            _flatten_arrays(v, out)


def _collect_cache_arrays(caches: Any) -> list[Any]:
    """Walk the cache list and return the keys/values mx.array leaves."""
    if caches is None:
        return []
    arrays: list[Any] = []
    stack: list[Any] = list(caches) if isinstance(caches, (list, tuple)) else [caches]
    while stack:
        c = stack.pop()
        if c is None:
            continue
        # CacheList: recurse into its inner caches. CacheList exposes
        # `self.caches` as a tuple. We can't use isinstance(c, CacheList)
        # here because the class is defined later in this module — match
        # by class name + duck-type the attribute instead.
        if type(c).__name__ == "CacheList":
            inner = getattr(c, "caches", None)
            if isinstance(inner, (list, tuple)):
                stack.extend(inner)
                continue
        for name in _CACHE_DETACH_ATTRS:
            if hasattr(c, name):
                _flatten_arrays(getattr(c, name), arrays)
    return arrays


def eager_detach_caches(caches: Any) -> None:
    """Walk a list of cache objects and detach their keys/values arrays.

    Must be called AFTER mx.eval has fired for the current step, otherwise
    eval crashes with "Attempting to eval an array without a primitive"
    on the next step.

    No-op on upstream MLX (no mx.detach binding) or when
    MLX_LM_EAGER_DETACH_CACHES=0.
    """
    if not (_EAGER_DETACH_CACHES and _HAS_DETACH):
        return
    arrays = _collect_cache_arrays(caches)
    if arrays:
        mx.detach(*arrays)


def eager_eval_caches(caches: Any) -> None:
    """Force a synchronous mx.eval on cache state per step.

    Stronger than eager_detach_caches: by materializing the SliceUpdate
    chain (status -> evaluated), eval's internal detach pass clears the
    primitive and inputs on every reachable graph node. Empirically this
    is what breaks the per-step leak when async_eval's traversal doesn't
    reach the cache (e.g. under TP, or when the eval target only depends
    on a subset of cache attributes).

    Cost: one extra GPU fence per decode step. The cache state is already
    written by the previous mx.eval; this call should be effectively free
    (data already on GPU, just waits for fence + walks graph).

    No-op when MLX_LM_EAGER_EVAL_CACHES=0 (default).
    """
    if not _EAGER_EVAL_CACHES:
        return
    arrays = _collect_cache_arrays(caches)
    if arrays:
        mx.eval(*arrays)


def make_prompt_cache(
    model: nn.Module,
    max_kv_size: Optional[int] = None,
) -> List[Any]:
    """
    Construct the model's cache for use in generation.

    This function will defer the cache construction to the model if it has a
    ``make_cache`` method, otherwise it will make a default KV cache.

    Args:
        model (nn.Module): The language model.
        max_kv_size (Optional[int]): If provided and the model does not have a
            ``make_cache`` method, a ``RotatingKVCache`` is used with a maximum
            size of ``max_kv_size``
    """
    if hasattr(model, "make_cache"):
        return model.make_cache()

    num_layers = len(model.layers)
    if max_kv_size is not None:
        return [
            RotatingKVCache(max_size=max_kv_size, keep=4) for _ in range(num_layers)
        ]
    else:
        return [KVCache() for _ in range(num_layers)]


def save_prompt_cache(
    file_name: str, cache: List[Any], metadata: Optional[Dict[str, str]] = None
):
    """
    Save a pre-computed prompt cache to a file.

    Args:
        file_name (str): The ``.safetensors`` file name.
        cache (List[Any]): The model state.
        metadata (Dict[str, str]): Optional metadata to save along with model
            state.
    """
    scalars = [""]  # must be non-empty otherwise tree_flatten drops it

    # Convert scalars to mx.array so they can be serialized
    def map_data(item):
        i, data = item
        if isinstance(data, mx.array):
            return item
        elif isinstance(data, (int, float, bool)):
            scalars.append((i, "scalar"))
            return (i, mx.array(data))
        elif isinstance(data, str):
            scalars.append((i, "string"))
            return (i, mx.array([ord(char) for char in data]))
        elif data is None:
            scalars.append((i, "none"))
            return (i, mx.array([]))
        else:
            raise ValueError(f"Model state is not serializable: {data}")

    cache_data = tree_flatten([c.state for c in cache])
    cache_data = dict(map(map_data, cache_data))
    cache_classes = [type(c).__name__ for c in cache]
    cache_metadata = [metadata or {}, cache_classes, scalars]
    cache_metadata = dict(tree_flatten(cache_metadata))
    mx.save_safetensors(file_name, cache_data, cache_metadata)


def load_prompt_cache(file_name, return_metadata=False):
    """
    Load a prompt cache from a file.

    Args:
        file_name (str): The ``.safetensors`` file name.
        return_metadata (bool): Whether or not to return metadata.
            Default: ``False``.

    Returns:
        List[Any] or Tuple[List[Any], Dict[str, str]]: The prompt cache and
            the metadata if requested.
    """
    arrays, cache_metadata = mx.load(file_name, return_metadata=True)
    cache_metadata = tree_unflatten(list(cache_metadata.items()))
    metadata, classes, scalars = cache_metadata
    for pos, type in scalars[1:]:
        array = arrays[pos]
        if type == "scalar":
            arrays[pos] = array.item()
        elif type == "string":
            arrays[pos] = "".join(chr(i) for i in array.tolist())
        elif type == "none":
            arrays[pos] = None
        else:
            raise ValueError(f"[load_prompt_cache] Unknown type {type}")
    arrays = tree_unflatten(list(arrays.items()))
    cache = [globals()[c].from_state(state) for c, state in zip(classes, arrays)]
    if return_metadata:
        return cache, metadata
    return cache


def can_trim_prompt_cache(cache: List[Any]) -> bool:
    """
    Check if model's cache can be trimmed.
    """
    return all(c.is_trimmable() for c in cache)


def trim_prompt_cache(cache: List[Any], num_tokens: int) -> List[Any]:
    """
    Trim the model's cache by the given number of tokens.

    This function will trim the cache if possible (in-place) and return the
    number of tokens that were trimmed.

    Args:
        cache (List[Any]): The model's cache.
        num_tokens (int): The number of tokens to trim.

    Returns:
        (int): The number of tokens that were trimmed.
    """
    if not can_trim_prompt_cache(cache) or len(cache) == 0:
        return 0
    return [c.trim(num_tokens) for c in cache][0]


def create_attention_mask(
    N: int, offset: int, return_array: bool, window_size: Optional[int]
):
    if window_size is not None:
        return create_causal_mask(N, offset, window_size=window_size)
    elif N == 1:
        return None
    elif return_array:
        return create_causal_mask(N, offset, window_size=window_size)
    else:
        return "causal"


class _BaseCache:
    @property
    def state(self):
        return []

    @state.setter
    def state(self, v):
        if v is not None and v:
            raise ValueError("This cache has no state but a state was set.")

    def is_trimmable(self):
        return False

    def size(self):
        """
        Return the size (i.e. sequence length) of the cache.

        Not every cache is required to implement this, in which case the size
        will always be 0 (though the cache may not be empty).
        """
        return 0

    @property
    def nbytes(self):
        """Return the size of this cache in bytes"""
        raise NotImplementedError("Cache sub-class must implement nbytes")

    def empty(self):
        """
        Return if the cache is empty or not.
        """
        raise NotImplementedError("Cache sub-class must implement this.")

    @classmethod
    def from_state(cls, state):
        # Create an instance of cls without calling __init__
        obj = cls.__new__(cls)
        obj.state = state
        return obj


class ConcatenateKVCache(_BaseCache):
    """ConcatenateKVCache the simplest KV cache implementation.

    Can be used as a mock KV cache or when large blocks are being processed at
    a time in which case KVCache isn't necessarily faster. Consider using the
    KVCache with a larger step size before using this cache.
    """

    def __init__(self):
        self.keys = None
        self.values = None
        self.offset = 0

    def update_and_fetch(self, keys, values):
        if self.keys is None:
            self.keys = keys
            self.values = values
        else:
            self.keys = mx.concatenate([self.keys, keys], axis=-2)
            self.values = mx.concatenate([self.values, values], axis=-2)
        self.offset = self.keys.shape[-2]
        return self.keys_and_values()

    def keys_and_values(self):
        return self.keys, self.values

    @property
    def state(self):
        return self.keys, self.values

    @state.setter
    def state(self, v):
        self.keys, self.values = v
        self.offset = self.keys.shape[-2]

    def is_trimmable(self):
        return True

    def trim(self, n):
        n = min(self.offset, n)
        self.offset -= n
        return n

    def make_mask(self, *args, **kwargs):
        return create_attention_mask(*args, offset=self.offset, **kwargs)

    def empty(self):
        return self.keys is None

    @property
    def nbytes(self):
        if self.keys is None:
            return 0
        return self.keys.nbytes + self.values.nbytes


class QuantizedKVCache(_BaseCache):
    step = 256

    def __init__(self, group_size: int = 64, bits: int = 8):
        self.keys = None
        self.values = None
        self.offset = 0
        self.group_size = group_size
        self.bits = bits

    def update_and_fetch(self, keys, values):
        B, n_kv_heads, num_steps, k_head_dim = keys.shape
        v_head_dim = values.shape[-1]
        # Skip values write entirely when zero-shape — see KVCache for
        # the explanation (degenerate slice_update of zero-element data
        # leaks 3 ArrayDescs per call).
        skip_values = v_head_dim == 0
        prev = self.offset

        if self.keys is None or (prev + num_steps) > self.keys[0].shape[-2]:
            el_per_int = 8 * mx.uint32.size // self.bits
            new_steps = (self.step + num_steps - 1) // self.step * self.step
            shape = (B, n_kv_heads, new_steps)

            def init_quant(dim):
                return (
                    mx.zeros((*shape, dim // el_per_int), dtype=mx.uint32),
                    mx.zeros((*shape, dim // self.group_size), dtype=keys.dtype),
                    mx.zeros((*shape, dim // self.group_size), dtype=keys.dtype),
                )

            def expand_quant(x):
                new_x = mx.zeros((*shape, x.shape[-1]), dtype=x.dtype)
                return mx.concatenate([x, new_x], axis=-2)

            if self.keys is not None:
                if prev % self.step != 0:
                    self.keys, self.values = tree_map(
                        lambda x: x[..., :prev, :], (self.keys, self.values)
                    )

                self.keys, self.values = tree_map(
                    expand_quant, (self.keys, self.values)
                )
            else:
                self.keys, self.values = init_quant(k_head_dim), init_quant(v_head_dim)

        self.offset += num_steps

        keys = mx.quantize(keys, group_size=self.group_size, bits=self.bits)
        if not skip_values:
            values = mx.quantize(values, group_size=self.group_size, bits=self.bits)
        for i in range(len(self.keys)):
            self.keys[i][..., prev : self.offset, :] = keys[i]
            if not skip_values:
                self.values[i][..., prev : self.offset, :] = values[i]

        return self.keys_and_values()

    def keys_and_values(self):
        if self.offset == self.keys[0].shape[2]:
            return self.keys, self.values
        else:
            return tree_map(
                lambda x: x[..., : self.offset, :], (self.keys, self.values)
            )

    @property
    def state(self):
        return self.keys, self.values, self.offset, self.group_size, self.bits

    @state.setter
    def state(self, v):
        self.keys, self.values, self.offset, self.group_size, self.bits = v

    def is_trimmable(self):
        return True

    def trim(self, n):
        n = min(self.offset, n)
        self.offset -= n
        return n

    def make_mask(self, *args, **kwargs):
        return create_attention_mask(*args, offset=self.offset, **kwargs)

    def empty(self):
        return self.keys is None

    @classmethod
    def merge(cls, caches):
        # Dequantize into KVCache objects and delegate to BatchKVCache.merge
        kv_caches = []
        for c in caches:
            kv = KVCache()
            if c.keys is not None:
                kv.keys = mx.dequantize(
                    *c.keys, group_size=c.group_size, bits=c.bits
                )
                kv.values = mx.dequantize(
                    *c.values, group_size=c.group_size, bits=c.bits
                )
                kv.offset = c.offset
            kv_caches.append(kv)
        return BatchKVCache.merge(kv_caches)

    @property
    def nbytes(self):
        return tree_reduce(lambda a, x: a + x.nbytes, (self.keys, self.values), 0)


class KVCache(_BaseCache):
    step = 256

    def __init__(self):
        self.keys = None
        self.values = None
        self.offset = 0

    def update_and_fetch(self, keys, values):
        prev = self.offset
        if self.keys is None or (prev + keys.shape[2]) > self.keys.shape[2]:
            B, n_kv_heads, _, k_head_dim = keys.shape
            v_head_dim = values.shape[3]
            n_steps = (self.step + keys.shape[2] - 1) // self.step
            k_shape = (B, n_kv_heads, n_steps * self.step, k_head_dim)
            v_shape = (B, n_kv_heads, n_steps * self.step, v_head_dim)
            new_k = mx.zeros(k_shape, keys.dtype)
            new_v = mx.zeros(v_shape, values.dtype)
            if self.keys is not None:
                if prev % self.step != 0:
                    self.keys = self.keys[..., :prev, :]
                    self.values = self.values[..., :prev, :]
                self.keys = mx.concatenate([self.keys, new_k], axis=2)
                self.values = mx.concatenate([self.values, new_v], axis=2)
            else:
                self.keys, self.values = new_k, new_v

        self.offset += keys.shape[2]
        self.keys[..., prev : self.offset, :] = keys
        # Skip the SliceUpdate when values are zero-shape (DSv4 passes
        # mx.zeros((B, 1, L, 0)) as a "values" placeholder for layers that
        # don't separate K/V). The degenerate slice_update generates a
        # Full + Broadcast + SliceUpdate triple that's never freed —
        # primitive ArrayDescs build up at 3 per call indefinitely.
        # Verified in mlx-lm@0d9066c: 200 update_and_fetch calls with
        # values.shape[-1]=0 leaks 200 of each; with non-zero values, no
        # leak.
        if values.shape[-1] != 0:
            self.values[..., prev : self.offset, :] = values
        return self.keys_and_values()

    def keys_and_values(self):
        if self.offset < self.keys.shape[2]:
            return self.keys[..., : self.offset, :], self.values[..., : self.offset, :]
        else:
            return self.keys, self.values

    def size(self):
        return self.offset

    @property
    def state(self):
        return self.keys, self.values, self.offset

    @state.setter
    def state(self, v):
        self.keys, self.values, self.offset = v

    def is_trimmable(self):
        return True

    def trim(self, n):
        n = min(self.offset, n)
        self.offset -= n
        return n

    def to_quantized(self, group_size: int = 64, bits: int = 4) -> QuantizedKVCache:
        quant_cache = QuantizedKVCache(group_size=group_size, bits=bits)
        quant_cache.offset = self.offset
        if self.keys is not None:
            quant_cache.keys = mx.quantize(self.keys, group_size=group_size, bits=bits)
            quant_cache.values = mx.quantize(
                self.values, group_size=group_size, bits=bits
            )
        return quant_cache

    def make_mask(self, *args, **kwargs):
        return create_attention_mask(*args, offset=self.offset, **kwargs)

    @classmethod
    def merge(_, caches):
        return BatchKVCache.merge(caches)

    def empty(self):
        return self.keys is None

    @property
    def nbytes(self):
        if self.keys is None:
            return 0
        return self.keys.nbytes + self.values.nbytes


class RotatingKVCache(_BaseCache):
    step = 256

    def __init__(self, max_size, keep=0):
        self.keep = keep
        self.keys = None
        self.values = None
        self.offset = 0
        self.max_size = max_size
        self._idx = 0

    def _trim(self, trim_size, v, append=None):
        to_cat = []
        if trim_size > 0:
            to_cat = [v[..., : self.keep, :], v[..., trim_size + self.keep :, :]]
        else:
            to_cat = [v]
        if append is not None:
            to_cat.append(append)
        return mx.concatenate(to_cat, axis=2)

    def _temporal_order(self, v):
        """
        Rearrange the cache into temporal order, slicing off the end if unused.
        """
        if self._idx == v.shape[2]:
            return v
        elif self._idx < self.offset:
            return mx.concatenate(
                [
                    v[..., : self.keep, :],
                    v[..., self._idx :, :],
                    v[..., self.keep : self._idx, :],
                ],
                axis=2,
            )
        else:
            return v[..., : self._idx, :]

    def _update_concat(self, keys, values):
        if self.keys is None:
            self.keys = keys
            self.values = values
        else:
            # Put the keys/values in temporal order to
            # preserve context
            self.keys = self._temporal_order(self.keys)
            self.values = self._temporal_order(self.values)
            self._idx = self.keys.shape[2]

            # The largest size is self.max_size + S - 1 to ensure
            # every token gets at least self.max_size context
            trim_size = self._idx - self.max_size + 1
            self.keys = self._trim(trim_size, self.keys, keys)
            self.values = self._trim(trim_size, self.values, values)
        self.offset += keys.shape[2]
        self._idx = self.keys.shape[2]
        return self.keys, self.values

    def _update_in_place(self, keys, values):
        # May not have hit the max size yet, so potentially
        # keep growing the cache
        B, n_kv_heads, S, k_head_dim = keys.shape
        prev = self.offset
        # `new_size` must be clamped to >= 0. When this cache is used for the
        # MTP speculative draft, spec rollback (trim of rejected drafts) can
        # leave `offset` (prev) at or beyond `max_size` while the physical
        # buffer is still shorter than max_size — making `max_size - prev`
        # NEGATIVE and `mx.zeros((..., neg, ...))` raise "Negative dimensions
        # not allowed", crashing the DSv4 runner on long generations. Only
        # grow when there is genuine headroom (prev < max_size); otherwise the
        # buffer is already in steady-state rotation and the trim/rotate path
        # below handles placement. (2026-06-07)
        grow_room = self.max_size - prev
        if grow_room > 0 and (
            self.keys is None
            or (prev >= self.keys.shape[2] and self.keys.shape[2] < self.max_size)
        ):
            v_head_dim = values.shape[3]
            new_size = min(self.step, grow_room)
            k_shape = (B, n_kv_heads, new_size, k_head_dim)
            v_shape = (B, n_kv_heads, new_size, v_head_dim)
            new_k = mx.zeros(k_shape, keys.dtype)
            new_v = mx.zeros(v_shape, values.dtype)
            if self.keys is not None:
                self.keys = mx.concatenate([self.keys, new_k], axis=2)
                self.values = mx.concatenate([self.values, new_v], axis=2)
            else:
                self.keys, self.values = new_k, new_v
            self._idx = prev
        elif self.keys is None:
            # Degenerate: no headroom yet no buffer (prev >= max_size on a
            # fresh cache). Allocate a full max_size buffer so the rotate/
            # assign path has somewhere to write.
            v_head_dim = values.shape[3]
            self.keys = mx.zeros(
                (B, n_kv_heads, self.max_size, k_head_dim), keys.dtype
            )
            self.values = mx.zeros(
                (B, n_kv_heads, self.max_size, v_head_dim), values.dtype
            )
            self._idx = min(prev, self.max_size)

        # Trim if needed
        trim_size = self.keys.shape[2] - self.max_size
        if trim_size > 0:
            self.keys = self._trim(trim_size, self.keys)
            self.values = self._trim(trim_size, self.values)
            self._idx = self.max_size

        # Rotate
        if self._idx == self.max_size:
            self._idx = self.keep

        # Assign
        self.keys[..., self._idx : self._idx + S, :] = keys
        # Skip the SliceUpdate when values are zero-shape (DSv4 passes
        # mx.zeros((B, 1, L, 0)) as a "values" placeholder for layers that
        # don't separate K/V). The degenerate slice_update would generate
        # an unfreeable Full + Broadcast + SliceUpdate triple per call —
        # see KVCache.update_and_fetch for the full explanation.
        if values.shape[-1] != 0:
            self.values[..., self._idx : self._idx + S, :] = values
        self.offset += S
        self._idx += S

        return self.keys_and_values()

    def update_and_fetch(self, keys, values):
        if self._spec_stash_armed:
            self._spec_pushed.append((keys, values))
        if keys.shape[2] == 1:
            return self._update_in_place(keys, values)
        # Speculative verify sends L_q=γ+1 tokens (typically 3-7). The
        # _update_concat path reorders the entire rotated buffer via
        # _temporal_order (3-way concat) + _trim (another concat) — at
        # 100K context that's a full buffer alloc+copy per layer per call.
        # For small L_q, sequentially calling _update_in_place per token
        # uses the zero-copy slice-assign fast path instead, saving ~22ms
        # per verify forward across 43 DSv4 layers. Correctness: each
        # single-token update handles rotation/wrap identically to the
        # decode hot path; the final returned K/V reflect all S tokens.
        S = keys.shape[2]
        if S <= 8:
            k_out, v_out = self._update_in_place(
                keys[:, :, 0:1, :], values[:, :, 0:1, :]
            )
            for s in range(1, S):
                k_out, v_out = self._update_in_place(
                    keys[:, :, s : s + 1, :], values[:, :, s : s + 1, :]
                )
            return k_out, v_out
        return self._update_concat(keys, values)

    def keys_and_values(self):
        if self.offset < self.keys.shape[2]:
            return self.keys[..., : self.offset, :], self.values[..., : self.offset, :]
        else:
            return self.keys, self.values

    def size(self):
        return min(self.offset, self.max_size)

    @property
    def state(self):
        return self.keys, self.values, self.offset, self.keep, self.max_size, self._idx

    @state.setter
    def state(self, v):
        self.keys, self.values, self.offset, self.keep, self.max_size, self._idx = v

    def is_trimmable(self):
        return self.offset < self.max_size

    def trim(self, n):
        n = min(self.offset, n)
        self.offset -= n
        self._idx -= n
        return n

    def to_quantized(self, group_size: int = 64, bits: int = 4) -> QuantizedKVCache:
        raise NotImplementedError("RotatingKVCache Quantization NYI")

    def save_spec_state(self):
        """Materialized snapshot of the full ring for speculative rollback.

        ``trim()`` cannot undo rotated writes: the overwritten oldest rows
        are physically destroyed and the rotation counters have advanced.
        NOTE: mx ``__setitem__`` mutates IN PLACE (aliased) — a bare
        reference does NOT preserve pre-write contents — so keys/values are
        copied here (``mx.array``). Small: one local ring per layer.

        exo-stall-diag (2026-07-21): gated by EXO_SPEC_STATE_SPLIT_DIAG=1,
        times the keys-copy and values-copy SEPARATELY, forcing eager
        materialization of each (mx.eval) within its own timed region --
        mx.array() alone is lazy graph construction and would measure
        near-zero regardless of real cost, so each copy is eval()'d before
        its timer stops. Part of the ongoing PP+DSpark snapshot_eval stall
        investigation (exo-cluster-development skill,
        references/pp-dspark-snapshot-eval-stall-2026-07-20.md), which
        isolated the stall to a single, deterministic layer index inside
        this call but not yet to keys vs values specifically. Zero overhead
        when unset -- both the env check and the logging are skipped, and
        the returned tuple stays fully lazy (matching original behavior)
        since the caller already does its own eval() pass.
        """
        import os as _os_ssd

        if _os_ssd.environ.get("EXO_SPEC_STATE_SPLIT_DIAG") == "1":
            import time as _time_ssd
            import sys as _sys_ssd

            _t0 = _time_ssd.perf_counter()
            _k = None if self.keys is None else mx.array(self.keys)
            if _k is not None:
                mx.eval(_k)
            _t1 = _time_ssd.perf_counter()
            _v = None if self.values is None else mx.array(self.values)
            if _v is not None:
                mx.eval(_v)
            _t2 = _time_ssd.perf_counter()
            _dt_k = (_t1 - _t0) * 1000
            _dt_v = (_t2 - _t1) * 1000
            if _dt_k > 100 or _dt_v > 100:
                _kb = 0 if _k is None else int(_k.nbytes)
                _vb = 0 if _v is None else int(_v.nbytes)
                _kshape = None if _k is None else _k.shape
                _vshape = None if _v is None else _v.shape
                _sys_ssd.stderr.write(
                    f"[SPEC_STATE_SPLIT_DIAG] keys_ms={_dt_k:.1f} "
                    f"values_ms={_dt_v:.1f} keys_bytes={_kb} "
                    f"values_bytes={_vb} keys_shape={_kshape} "
                    f"values_shape={_vshape} offset={self.offset} "
                    f"idx={self._idx} max_size={self.max_size}\n"
                )
                _sys_ssd.stderr.flush()
            return (_k, _v, self.offset, self._idx)

        return (
            None if self.keys is None else mx.array(self.keys),
            None if self.values is None else mx.array(self.values),
            self.offset,
            self._idx,
        )

    def restore_spec_state(self, snap):
        self.keys, self.values, self.offset, self._idx = snap

    # ── Cache-level speculative rollback (EXO_DSV4_SPEC_CACHE_ROLLBACK) ──
    # The unified rollback's commit-forward re-runs the WHOLE MODEL on the
    # committed tokens just to regenerate cache rows the verify already
    # computed (measured: −41% decode t/s at prod reject rates). Instead:
    # stash the verify's pushed K/V rows at update time, and on rejection
    # restore the pre-verify snapshot then re-push only the committed rows
    # through _update_in_place — the exact op sequence sequential decode
    # performs, with values bitwise-equal to sequential's (rowseq-proven).
    _spec_stash_armed = False
    _spec_pushed: Optional[list] = None

    def arm_spec_stash(self):
        self._spec_pushed = []
        self._spec_stash_armed = True

    def disarm_spec_stash(self):
        self._spec_stash_armed = False

    def spec_pushed_rows(self):
        if not self._spec_pushed:
            return 0
        return sum(k.shape[2] for k, _ in self._spec_pushed)

    def rollback_spec_write(self, snap, keep):
        """Restore ``snap`` then re-push the first ``keep`` stashed rows.

        Re-pushing row-by-row via _update_in_place reproduces sequential
        decode's cache ops exactly (single-token writes handle growth,
        trim, rotation and wrap identically to the decode hot path).
        """
        self.restore_spec_state(snap)
        pushed = 0
        for k, v in self._spec_pushed or []:
            for s in range(k.shape[2]):
                if pushed == keep:
                    break
                self._update_in_place(k[:, :, s : s + 1, :], v[:, :, s : s + 1, :])
                pushed += 1
        self._spec_pushed = None

    def make_mask(
        self, N: int, window_size: Optional[int] = None, return_array: bool = False
    ):
        if N > 1:
            window_size = window_size or self.max_size
            offset = min(self.max_size - 1, self.offset)
            if offset + N > window_size or return_array:
                return create_causal_mask(N, offset, window_size=window_size)
            else:
                return "causal"
        else:
            if window_size is None:
                return None
            # May need a mask for when window_size < max_size
            if self.offset >= window_size and self.max_size > window_size:
                idx = self._idx
                if idx >= self.max_size:
                    idx = 0
                if self.offset < self.max_size:
                    mask_size = self.offset + 1
                else:
                    mask_size = self.max_size
                mask = mx.arange(mask_size) >= (mask_size - window_size)
                mask = mx.roll(mask, shift=idx + 1)
                return mask

    @classmethod
    def merge(_, caches):
        return BatchRotatingKVCache.merge(caches)

    def empty(self):
        return self.keys is None

    @property
    def nbytes(self):
        if self.keys is None:
            return 0
        return self.keys.nbytes + self.values.nbytes


def _speculative_lengths(lengths, batch_size: int, total: int) -> List[int]:
    if isinstance(lengths, int):
        values = [int(lengths)] * batch_size
    elif isinstance(lengths, mx.array):
        values = [int(value) for value in lengths.reshape(-1).tolist()]
    else:
        values = [int(value) for value in lengths]
    if len(values) != batch_size:
        raise ValueError(
            f"Speculative cache has batch {batch_size}, got "
            f"{len(values)} commit lengths."
        )
    if any(value < 0 or value > total for value in values):
        raise ValueError(f"Speculative commit lengths must be between 0 and {total}.")
    return values


class ArraysCache(_BaseCache):
    def __init__(self, size, left_padding: Optional[List[int]] = None):
        self.cache = [None] * size
        self.left_padding = mx.array(left_padding) if left_padding else None
        self.lengths = None
        self._speculation = None
        self._speculation_generation = 0

    @property
    def batch_size(self):
        for c in self.cache:
            if c is not None:
                return c.shape[0]
        if self.left_padding is not None:
            return self.left_padding.size
        elif self.lengths is not None:
            return self.lengths.size
        else:
            return 1

    def __setitem__(self, idx, value):
        self.cache[idx] = value

    def __getitem__(self, idx):
        return self.cache[idx]

    @property
    def is_speculating(self):
        """Whether this cache is recording a bounded speculative timeline."""
        return getattr(self, "_speculation", None) is not None

    @property
    def history_capacity(self):
        """Maximum post-token states retained per slot in the current window."""
        speculation = getattr(self, "_speculation", None)
        return 0 if speculation is None else speculation["length"]

    def _recorded_length(self, index):
        speculation = getattr(self, "_speculation", None)
        if speculation is None:
            return 0
        record = speculation["records"].get(index)
        if record is None:
            return 0
        if record[0] == "window":
            return record[1].shape[1] - record[2]
        return 1 if record[1] is None else record[1].shape[1] + 1

    def update_recurrent(self, index, length, update):
        """Run a state transition and retain only the requested temporal history."""
        if length < 1:
            raise ValueError("Recurrent updates must contain at least one token.")
        speculation = getattr(self, "_speculation", None)
        if speculation is not None and self.history_capacity:
            if self._recorded_length(index) + length > self.history_capacity:
                raise ValueError("Recurrent update exceeds the cache history capacity.")
            state_steps = length - 1 if length > 1 else None
        else:
            state_steps = None
        result = update(self.cache[index], state_steps)
        output, state = result[:2]
        if speculation is not None and self.history_capacity:
            intermediate = result[2] if len(result) > 2 else None
            if (0 if intermediate is None else intermediate.shape[1]) != length - 1:
                raise ValueError(
                    "Recurrent update did not return the requested history."
                )
            self.record_speculative_states(index, intermediate, state)
        self.cache[index] = state
        return output, state

    def update_window(self, index, source, width, *, lengths=None):
        """Store the trailing causal window and retain its temporal views."""
        width = int(width)
        length = source.shape[1] - width
        if width < 0 or length < 0:
            raise ValueError("Invalid causal cache window width.")
        if getattr(self, "_speculation", None) is not None and self.history_capacity:
            self.record_speculative_window(index, source, width)
        if lengths is None:
            state = mx.contiguous(source[:, length : length + width])
        else:
            positions = mx.clip(lengths, 0, length)[:, None] + mx.arange(width)
            positions = positions.reshape(*positions.shape, *([1] * (source.ndim - 2)))
            state = mx.take_along_axis(source, positions, axis=1)
        self.cache[index] = state
        return state

    def start_speculation(self, length: int) -> int:
        """Start recording state transitions for a speculative block."""
        length = int(length)
        if length < 1:
            raise ValueError("Speculative cache length must be positive.")
        self._speculation_generation = getattr(self, "_speculation_generation", 0) + 1
        self._speculation = {
            "generation": self._speculation_generation,
            "length": length,
            "initial_state": list(self.cache),
            "initial_metadata": (self.left_padding, self.lengths),
            "records": {},
        }
        return self._speculation_generation

    def record_speculative_states(
        self,
        index: int,
        intermediate_states: Optional[mx.array],
        final_state: mx.array,
    ) -> None:
        """Record post-token recurrent states for one cache slot."""
        speculation = getattr(self, "_speculation", None)
        if speculation is None:
            return
        index = int(index)
        length = 1 if intermediate_states is None else intermediate_states.shape[1] + 1
        previous = speculation["records"].get(index)
        if self._recorded_length(index) + length > self.history_capacity:
            raise ValueError("Recurrent update exceeds the cache history capacity.")
        if previous is not None:
            if previous[0] != "states":
                raise ValueError("A cache slot cannot change its temporal state kind.")
            parts = [previous[1], previous[2][:, None], intermediate_states]
            intermediate_states = mx.concatenate(
                [part for part in parts if part is not None], axis=1
            )
        speculation["records"][index] = (
            "states",
            intermediate_states,
            final_state,
        )

    def record_speculative_window(
        self,
        index: int,
        source: mx.array,
        width: int,
    ) -> None:
        """Record fixed-width temporal states as views into ``source``."""
        speculation = getattr(self, "_speculation", None)
        if speculation is None:
            return
        width = int(width)
        if width < 0:
            raise ValueError("Speculative cache window width cannot be negative.")
        index = int(index)
        length = source.shape[1] - width
        if length < 0 or self._recorded_length(index) + length > self.history_capacity:
            raise ValueError("Window update exceeds the cache history capacity.")
        previous = speculation["records"].get(index)
        if previous is not None:
            if previous[0] != "window" or previous[2] != width:
                raise ValueError("A cache slot cannot change its temporal window.")
            source = mx.concatenate([previous[1], source[:, width:]], axis=1)
        speculation["records"][index] = ("window", source, width)

    @staticmethod
    def _select_speculative_states(record, initial, lengths, total):
        _, intermediate, final = record
        if len(set(lengths)) == 1:
            keep = lengths[0]
            if keep == 0:
                return initial
            if keep == total:
                return final
            return intermediate[:, keep - 1]

        from .speculative_cache_kernels import select_temporal_states

        selected = select_temporal_states(intermediate, final, initial, lengths, total)
        if selected is not None:
            return selected

        keep = mx.array(lengths, dtype=mx.int32)
        batch = len(lengths)
        if intermediate is None:
            selected = final
        else:
            indices = mx.clip(keep - 1, 0, intermediate.shape[1] - 1)
            indices = indices.reshape(batch, 1, *([1] * (intermediate.ndim - 2)))
            selected = mx.take_along_axis(intermediate, indices, axis=1).squeeze(1)
            final_rows = (keep == total).reshape(batch, *([1] * (final.ndim - 1)))
            selected = mx.where(final_rows, final, selected)

        if any(length == 0 for length in lengths):
            if initial is None:
                initial = mx.zeros_like(final)
            initial_rows = (keep == 0).reshape(batch, *([1] * (final.ndim - 1)))
            selected = mx.where(initial_rows, initial, selected)
        return selected

    @staticmethod
    def _select_speculative_window(record, lengths):
        _, source, width = record
        if len(set(lengths)) == 1:
            keep = lengths[0]
            return mx.contiguous(source[:, keep : keep + width])
        positions = mx.array(lengths, dtype=mx.int32)[:, None] + mx.arange(width)
        positions = positions.reshape(*positions.shape, *([1] * (source.ndim - 2)))
        return mx.take_along_axis(source, positions, axis=1)

    def _restore_speculative_metadata(self, lengths, initial_metadata):
        left_padding, valid_lengths = initial_metadata
        if len(set(lengths)) == 1:
            keep = lengths[0]
        else:
            keep = mx.array(lengths, dtype=mx.int32)
        self.left_padding = (
            None if left_padding is None else left_padding - keep
        )
        self.lengths = None if valid_lengths is None else valid_lengths - keep

    def validate_speculation(self, lengths, generation: Optional[int] = None):
        speculation = getattr(self, "_speculation", None)
        if speculation is None:
            raise RuntimeError("No speculative cache transaction is active.")
        if generation is not None and generation != speculation["generation"]:
            raise RuntimeError("Attempted to commit a stale cache transaction.")

        total = speculation["length"]
        lengths = _speculative_lengths(lengths, self.batch_size, total)
        records = speculation["records"]
        initial_state = speculation["initial_state"]
        missing = [
            index
            for index, (initial, current) in enumerate(zip(initial_state, self.cache))
            if initial is not current and index not in records
        ]
        if missing:
            raise RuntimeError(
                "Speculative cache state changed without temporal records for "
                f"slots {missing}."
            )
        if any(self._recorded_length(index) != total for index in records):
            raise RuntimeError("Temporal cache history does not cover the full window.")
        return speculation, lengths

    def commit_speculation(self, lengths, generation: Optional[int] = None) -> None:
        """Keep a per-row prefix of the active speculative block."""
        speculation, lengths = self.validate_speculation(lengths, generation)
        total = speculation["length"]

        initial_state = speculation["initial_state"]
        for index, record in speculation["records"].items():
            if record[0] == "states":
                self.cache[index] = self._select_speculative_states(
                    record,
                    initial_state[index],
                    lengths,
                    total,
                )
            else:
                self.cache[index] = self._select_speculative_window(record, lengths)
        self._restore_speculative_metadata(
            lengths,
            speculation["initial_metadata"],
        )
        self._speculation = None

    def abort_speculation(self, generation: Optional[int] = None) -> None:
        """Restore the state that preceded the active speculative block."""
        speculation = getattr(self, "_speculation", None)
        if speculation is None:
            return
        if generation is not None and generation != speculation["generation"]:
            raise RuntimeError("Attempted to abort a stale cache transaction.")
        self.cache = speculation["initial_state"]
        self.left_padding, self.lengths = speculation["initial_metadata"]
        self._speculation = None

    @property
    def state(self):
        return self.cache, self.left_padding, self.lengths

    @state.setter
    def state(self, v):
        self.cache, self.left_padding, self.lengths = v

    def filter(self, batch_indices):
        """
        In-place filter to keep just the given indices in the cache.
        """
        self.cache = [c[batch_indices] if c is not None else None for c in self.cache]
        if self.left_padding is not None:
            self.left_padding = self.left_padding[batch_indices]
        if self.lengths is not None:
            self.lengths = self.lengths[batch_indices]

    def extend(self, other):
        """
        In-place extend this cache with the other cache.
        """

        a_batch = self.batch_size
        b_batch = other.batch_size

        def cat(a, b):
            shape = dtype = None
            if a is not None:
                shape = a.shape
                dtype = a.dtype
            if b is not None:
                shape = b.shape
                dtype = b.dtype

            if shape is None:
                return None

            if a is None:
                a = mx.zeros((a_batch,) + shape[1:], dtype=dtype)
            if b is None:
                b = mx.zeros((b_batch,) + shape[1:], dtype=dtype)

            # Normalize rank before concat. Observed 2026-06-07 with the Qwen
            # MTP batched-spec path: one stream's cache entry can be stored
            # WITHOUT the leading batch dim (e.g. a=(16,128,128)) while the
            # other has it (b=(1,16,128,128)), so concatenate on axis 0 fails
            # with "arrays with dimensions 3 and 4". When the ranks differ by
            # one and the lower-rank array matches the higher-rank's trailing
            # dims, it is simply missing a batch axis of size 1 — add it so the
            # batch concat is well-defined. (Both sides are per-stream here.)
            if a.ndim != b.ndim:
                if a.ndim == b.ndim - 1 and tuple(a.shape) == tuple(b.shape[1:]):
                    a = a[None]
                elif b.ndim == a.ndim - 1 and tuple(b.shape) == tuple(a.shape[1:]):
                    b = b[None]
            return mx.concatenate([a, b])

        self.cache = [cat(c, o) for c, o in zip(self.cache, other.cache)]
        self.left_padding = cat(self.left_padding, other.left_padding)
        self.lengths = cat(self.lengths, other.lengths)

    def extract(self, idx):
        cache = ArraysCache(len(self.cache))
        cache.cache = [c[idx : idx + 1] for c in self.cache]
        return cache

    def prepare(self, lengths=None, **kwargs):
        self.lengths = mx.array(lengths)

    def finalize(self):
        self.lengths = None
        self.left_padding = None

    def advance(self, N):
        if self.lengths is not None:
            self.lengths -= N
        if self.left_padding is not None:
            self.left_padding -= N

    def make_mask(self, N: int):
        pos = mx.arange(N)
        mask = None
        if self.left_padding is not None:
            mask = pos >= self.left_padding[:, None]
        if self.lengths is not None:
            in_length = pos < self.lengths[:, None]
            mask = in_length if mask is None else (mask & in_length)
        return mask

    @classmethod
    def merge(cls, caches):
        n_state = len(caches[0].cache)
        B = len(caches)
        cache = cls(n_state)

        # All caches are empty so return early
        if all(c.empty() for c in caches):
            cache.left_padding = mx.array([0] * B)
            return cache

        for e in range(n_state):
            c_init = next(iter(c[e] for c in caches if c[e] is not None))
            shape = list(c_init.shape)
            shape[0] = B
            cache[e] = mx.zeros(shape, c_init.dtype)
            for i in range(B):
                if caches[i][e] is None:
                    continue
                cache[e][i : i + 1] = caches[i][e]
        return cache

    def empty(self):
        return self.cache[0] is None

    @property
    def nbytes(self):
        return sum(c.nbytes for c in self.cache if c is not None)


class ChunkedKVCache(_BaseCache):
    step = 256

    def __init__(self, chunk_size):
        self.keys = None
        self.values = None
        self.offset = 0
        self.chunk_size = chunk_size
        self.start_position = 0

    def maybe_trim_front(self):
        # Maintain the cache below the chunk size.
        if self.keys is None:
            return
        valid = self.offset - self.start_position
        if valid > self.chunk_size:
            trim = valid - self.chunk_size
            self.start_position += trim
            self.keys = self.keys[..., trim:valid, :]
            self.values = self.values[..., trim:valid, :]

    def update_and_fetch(self, keys, values):
        prev = self.offset - self.start_position
        if self.keys is None or (prev + keys.shape[2]) > self.keys.shape[2]:
            B, n_kv_heads, _, k_head_dim = keys.shape
            v_head_dim = values.shape[3]
            n_steps = (self.step + keys.shape[2] - 1) // self.step
            k_shape = (B, n_kv_heads, n_steps * self.step, k_head_dim)
            v_shape = (B, n_kv_heads, n_steps * self.step, v_head_dim)
            new_k = mx.zeros(k_shape, keys.dtype)
            new_v = mx.zeros(v_shape, values.dtype)
            if self.keys is not None:
                if prev % self.step != 0:
                    self.keys = self.keys[..., :prev, :]
                    self.values = self.values[..., :prev, :]
                self.keys = mx.concatenate([self.keys, new_k], axis=2)
                self.values = mx.concatenate([self.values, new_v], axis=2)
            else:
                self.keys, self.values = new_k, new_v

        self.offset += keys.shape[2]
        end = self.offset - self.start_position
        self.keys[..., prev:end, :] = keys
        self.values[..., prev:end, :] = values
        return self.keys_and_values()

    def keys_and_values(self):
        end = self.offset - self.start_position
        return self.keys[..., :end, :], self.values[..., :end, :]

    @property
    def state(self):
        return self.keys, self.values, self.offset, self.chunk_size, self.start_position

    @state.setter
    def state(self, v):
        self.keys, self.values, self.offset, self.chunk_size, self.start_position = v

    def is_trimmable(self):
        return True

    def trim(self, n):
        n = min(self.offset - self.start_position, n)
        self.offset -= n
        return n

    def empty(self):
        return self.keys is None

    @property
    def nbytes(self):
        if self.keys is None:
            return 0
        return self.keys.nbytes + self.values.nbytes


class CacheList(_BaseCache):
    def __init__(self, *caches):
        self.caches = caches

    def __getitem__(self, idx):
        return self.caches[idx]

    def is_trimmable(self):
        return all(c.is_trimmable() for c in self.caches)

    def trim(self, n):
        for c in self.caches:
            m = c.trim(n)
        return m

    @property
    def state(self):
        return [(c.state, type(c).__name__) for c in self.caches]

    @state.setter
    def state(self, v):
        self.caches = [globals()[c].from_state(s) for s, c in v]

    def filter(self, batch_indices):
        """
        In-place filter to keep just the given indices in the cache.
        """
        for c in self.caches:
            c.filter(batch_indices)

    def extend(self, other):
        """
        In-place extend this cache with the other cache.
        """
        for c, o in zip(self.caches, other.caches):
            c.extend(o)

    @classmethod
    def merge(cls, caches):
        cache = cls()
        cache.caches = tuple(
            caches[0].caches[i].merge([c.caches[i] for c in caches])
            for i in range(len(caches[0].caches))
        )
        return cache

    def extract(self, idx):
        return CacheList(*(c.extract(idx) for c in self.caches))

    def prepare(self, **kwargs):
        for c in self.caches:
            c.prepare(**kwargs)

    def finalize(self):
        for c in self.caches:
            c.finalize()

    def size(self):
        return max(c.size() for c in self.caches)

    def empty(self):
        return self.caches[0].empty()

    @property
    def nbytes(self):
        return sum(c.nbytes for c in self.caches)


# Max query length L at which a PoolingCache/BatchPoolingCache make_mask call
# is treated as a DECODE-time speculative VERIFY (all valid pooled blocks
# causal) rather than a PREFILL chunk (per-query causal over pooled blocks).
# gamma+1 verify is tiny (<=~8); prefill chunks are EXO_PREFILL_STEP_SIZE
# (128/4096). 16 cleanly separates them. See BatchPoolingCache.make_mask.
_POOL_VERIFY_MAX_L = 16



# ── Pool-write donation threshold (2026-07-06, long-ctx decode slope) ──
# The W4 "deferred" pool update returns the PRE-WRITE view of the old pool
# tensor so SDPA's lazy graph has no dependency on the compress kernel.
# That pre-write reference BLOCKS MLX slice-update donation, forcing a full
# O(P*D) pool-buffer copy on every flush — 128MB+32MB per ratio-4 layer at
# 500K ctx, ~every MTP verify cycle (L=3 advances the pool ~every cycle) and
# every 4th decode token. Above this threshold we return the POST-WRITE
# prefix view instead: identical visible values (the written slot is still
# excluded / masked), donation proceeds (true in-place write, zero copy), at
# the cost of re-serializing compress->SDPA (the W4 win, ~+3% at short ctx —
# which is why small pools keep the pre-write path).
import os as _pool_os
_POOL_DEFER_COPY_MAX_BYTES = int(
    _pool_os.environ.get("EXO_DSV4_POOL_DEFER_COPY_MAX_BYTES", str(32 * 1024 * 1024))
)

# ── BatchPoolingCache chunked growth (default ON since 2026-08-23) ──────────
#
# BatchPoolingCache.update_and_fetch_deferred used to grow ``self.pooled`` to
# an EXACT fit on every flush: ``mx.concatenate([pooled, pad])`` reallocates
# and copies the whole O(P*D) pool each time a new pooled column appears. At
# ratio 4 that is every 4 decode tokens, and at 352.6K ctx the r=4 pool is
# ~88,150 x 128 bf16 = ~22.6 MB per layer per flush. Rounding the target width
# up to a _POOL_GROW_STEP boundary makes the realloc amortized (1 in
# _POOL_GROW_STEP flushes) and the steady-state write a donated in-place
# slice-assign. Live A/B (docs/p3-followup-poolgrow-ab-2026-08-23.md):
# +3.46% tok/s @100K, +9.79% @352.6K (usage-based; +6.91% events-based).
#
# Padding is NOT free numerically: pad columns are always masked invalid by
# make_mask's ``pool_idx < pool_lengths`` length mask, but a wider masked
# softmax K differs from a narrower one by ulps. The codebase already
# documents exactly this hazard at BatchPoolingCache.save_meta (the pooled-
# width restore fix). Two gates keep the default flip numerically neutral
# where it matters:
#
#   _POOL_GROW_MIN (512) — do not pad until max_pool exceeds the indexer's
#     index_topk. Below that width, SparseCompressedAttention takes its
#     "compressed" branch (deepseek_v4.py:4614, ``pooled.shape[1] <=
#     index_topk``) and concatenates the FULL pool into SDPA with no top-k, so
#     any pad would be attended (masked) and drift the result. Above it, both
#     the padded and unpadded arms are > index_topk, both take the sparse
#     branch, and the indexer's ``k = min(index_topk, P)`` top-k selects the
#     same 512 real columns in both (pads score finfo.min and can never be
#     selected while min(_pool_lengths) >= k) — so the SDPA that follows runs
#     over exactly k columns of identical values either way.
#
#   _POOL_GROW_MAX_RATIO (4) — never pad a ratio-128 pool. The 20 r=128 layers
#     use CompressedAttention (deepseek_v4.py:4249), which has NO top-k at ANY
#     context: it concatenates the whole pool into SDPA unconditionally. An
#     r=128 pool crosses 512 at ctx ~65.5K, so a width-only gate would still
#     pad those layers at depth (2755 -> 2816 at 352.6K) and drift them. The
#     ratio gate is what makes the flip bit-identical at EVERY context rather
#     than only below 65K. It costs almost nothing: realloc byte-volume scales
#     as 1/ratio^2 (both the pool size and the flush frequency scale as
#     1/ratio), so the r=128 layers are ~0.1% of the copy volume this removes
#     on a bytes model, ~3% on a pure realloc-event model.
#
# Escape hatch: EXO_DSV4_POOL_GROW_STEP=1 restores the bit-identical legacy
# exact-fit growth (the A/B's arm A).
_POOL_GROW_STEP = int(_pool_os.environ.get("EXO_DSV4_POOL_GROW_STEP", "256"))
_POOL_GROW_MIN = int(_pool_os.environ.get("EXO_DSV4_POOL_GROW_MIN", "512"))
_POOL_GROW_MAX_RATIO = int(_pool_os.environ.get("EXO_DSV4_POOL_GROW_MAX_RATIO", "4"))


class PoolingCache(_BaseCache):
    """Cache for pooled (compressed) KV tokens with a remainder buffer.

    Stores two things:
      1. A growing pool of compressed tokens, step-allocated in chunks of
         ``step`` so writes are in-place after the initial allocation.
         ``self.pooled`` is exposed as a property that returns the valid
         prefix view of the underlying storage.
      2. A small remainder buffer of tokens not yet forming a full window.

    Step allocation matters for long-decode workloads: the previous
    implementation reallocated ``self.pooled`` on every flush via
    ``mx.concatenate``, which caused the GPU allocator to hold both the
    old and new tensors in flight during eval and inflated peak working
    set. Step allocation makes ``update_and_fetch`` a slice-assign in
    the steady state, with a single 2× realloc only when the buffer
    fills. Behavior (data + dtype + shape returned to callers) is
    unchanged.
    """

    step: int = 256

    def __init__(self, ratio: int):
        self.ratio = ratio

        self.buf_kv = None
        self.buf_gate = None
        self.remainder = 0

        self._pool_storage = None
        self._pool_offset = 0
        # Chunk-boundary fix (Phase 1, this commit): persists the
        # "overlap compress" carry (last raw sub-position of the previous
        # pooled window, split into kv/gate halves) across separate
        # Compressor.__call__ invocations for compress_ratio==4 layers. See
        # ``_overlap_compress_kv`` in deepseek_v4.py for the full story —
        # without this, every chunk boundary silently reset the carry to
        # zero, which is only valid at the very start of a sequence.
        self._overlap_kv_carry = None
        self._overlap_gate_carry = None
        # W4 deferred-update support. update_and_fetch_deferred stages an
        # offset bump here without making the just-written entry visible.
        # commit_pending() applies the bump and must be called BEFORE any
        # read of self.pooled / self.offset / self.state in the next decode
        # step. Callers (Compressor.__call__) invoke commit_pending at the
        # top of __call__ so all in-call reads see consistent state.
        self._pending_offset_bump = 0

    # ---- overlap-pooling (compress_ratio == 4) cross-call carry ----------
    # Uniform API shared with BatchPoolingCache so Compressor.__call__ has a
    # single code path for both. Single-stream: one carry, always updated,
    # and the carry window is always the last window of the call.

    def fetch_overlap_carry(self, batch_size, ratio, half_dim, dtype):
        """Return (kv_carry, gate_carry) of shape (B, 1, ratio, half_dim).

        At sequence start there is no previous window, so return the
        zero/-inf pair that reproduces the original always-pad behavior.
        """
        if self._overlap_kv_carry is not None:
            return self._overlap_kv_carry, self._overlap_gate_carry
        return (
            mx.zeros((batch_size, 1, ratio, half_dim), dtype=dtype),
            mx.full((batch_size, 1, ratio, half_dim), -mx.inf, dtype=dtype),
        )

    def overlap_carry_index(self, num_windows: int):
        """Index of the window whose tail feeds the NEXT call's carry.

        Single-stream: the last window this call produced.
        """
        return mx.array([max(num_windows - 1, 0)], dtype=mx.int32)

    def store_overlap_carry(self, last_kv_a, last_gate_a) -> None:
        """Persist this call's carry. Single-stream, so unconditional: the
        call only reaches here when at least one window was produced."""
        self._overlap_kv_carry = last_kv_a
        self._overlap_gate_carry = last_gate_a

    def commit_pending(self) -> None:
        """Apply any staged offset bump from update_and_fetch_deferred.

        Idempotent and free when no bump is staged. MUST be called before
        any read of pool state (pooled, offset, state) when running the
        deferred-update path.
        """
        if self._pending_offset_bump > 0:
            self._pool_offset += self._pending_offset_bump
            self._pending_offset_bump = 0

    @property
    def pooled(self):
        if self._pool_storage is None or self._pool_offset == 0:
            return None
        return self._pool_storage[:, : self._pool_offset]

    @pooled.setter
    def pooled(self, v):
        if v is None:
            self._pool_storage = None
            self._pool_offset = 0
            return
        B, P, D = v.shape
        new_size = max(self.step, P)
        self._pool_storage = mx.zeros((B, new_size, D), dtype=v.dtype)
        self._pool_storage[:, :P] = v
        self._pool_offset = P

    @property
    def offset(self):
        return self._pool_offset

    def accumulate_windows(self, kv: mx.array, gate: mx.array, offset):
        B, L, D1 = kv.shape
        _, _, D2 = gate.shape

        if self._spec_stash_armed:
            self._spec_pushed.append((kv, gate, offset))

        if self.buf_kv is None:
            self.buf_kv = mx.zeros((B, self.ratio, D1), dtype=kv.dtype)
            self.buf_gate = mx.zeros((B, self.ratio, D2), dtype=gate.dtype)

        # Prompt mode
        if L > 1:
            total = L + self.remainder
            usable = (total // self.ratio) * self.ratio
            new_remainder = total % self.ratio

            if usable > 0:
                r_kv = mx.concatenate(
                    [
                        self.buf_kv[:, : self.remainder],
                        kv[:, : (usable - self.remainder)],
                    ],
                    axis=1,
                )
                r_gate = mx.concatenate(
                    [
                        self.buf_gate[:, : self.remainder],
                        gate[:, : (usable - self.remainder)],
                    ],
                    axis=1,
                )
                r_base = offset - self.remainder
                self.remainder = 0
            else:
                r_kv = mx.zeros((B, 0, D1), dtype=kv.dtype)
                r_gate = mx.zeros((B, 0, D2), dtype=gate.dtype)
                r_base = 0

            if new_remainder > 0:
                self.buf_kv[:, self.remainder : new_remainder] = kv[:, -new_remainder:]
                self.buf_gate[:, self.remainder : new_remainder] = gate[
                    :, -new_remainder:
                ]
            self.remainder = new_remainder

            return r_kv, r_gate, r_base

        # Decode mode
        else:
            self.buf_kv[:, self.remainder : self.remainder + 1] = kv
            self.buf_gate[:, self.remainder : self.remainder + 1] = gate
            self.remainder = (self.remainder + 1) % self.ratio

            if self.remainder == 0:
                r_kv = self.buf_kv
                r_gate = self.buf_gate
                r_base = offset - self.ratio + 1
            else:
                r_kv = mx.zeros((B, 0, D1), dtype=kv.dtype)
                r_gate = mx.zeros((B, 0, D2), dtype=gate.dtype)
                r_base = 0

            return r_kv, r_gate, r_base

    def update_and_fetch(self, px: mx.array):
        if px.shape[1] == 0:
            if self._pool_storage is None:
                return mx.zeros((px.shape[0], 0, px.shape[-1]), dtype=px.dtype)
            return self._pool_storage[:, : self._pool_offset]

        B, num_new, D = px.shape
        new_offset = self._pool_offset + num_new

        if self._pool_storage is None:
            new_size = max(self.step, num_new)
            self._pool_storage = mx.zeros((B, new_size, D), dtype=px.dtype)
        elif new_offset > self._pool_storage.shape[1]:
            current_size = self._pool_storage.shape[1]
            grow_by = max(self.step, new_offset - current_size)
            new_size = current_size + grow_by
            old = self._pool_storage
            self._pool_storage = mx.zeros((B, new_size, D), dtype=px.dtype)
            self._pool_storage[:, : self._pool_offset] = old[:, : self._pool_offset]

        self._pool_storage[:, self._pool_offset : new_offset] = px
        self._pool_offset = new_offset
        return self._pool_storage[:, : self._pool_offset]

    def update_and_fetch_deferred(self, px: mx.array):
        """Write ``px`` into pool storage NOW; defer the visible-offset bump
        to the next call to ``commit_pending``.

        Returns the PRE-WRITE pool prefix view, so callers (SDPA) consume a
        tensor with no lazy-graph dependency on the compress kernel that
        produced ``px``. The slice-assign at line
        ``self._pool_storage[..., self._pool_offset : new_offset] = px``
        IS queued lazily and depends on the compress kernel, but the
        returned ``visible`` view does NOT touch the just-written slot,
        so SDPA's lazy graph never references it.

        Quality cost: the just-pooled entry becomes attendable one decode
        step late. Pool only updates every ``ratio`` (4 or 128) decode
        steps, so this is at most one stale entry out of N pooled entries
        per layer per step.

        Two structural invariants:
          1. ``self._pool_storage`` MUST be pre-allocated with room for
             one extra entry (the deferred slot), so the slice-assign
             never triggers a resize that races with the pre-write read.
             Resize-on-the-fly would break the no-dependency contract
             because the new storage tensor is a fresh allocation.
          2. ``self._pending_offset_bump`` tracks the staged bump.
             Callers MUST call ``commit_pending()`` before the next
             ``update_and_fetch_deferred`` (which is enforced at the top
             of ``Compressor.__call__``).
        """
        if px.shape[1] == 0:
            # No write to schedule; just return current visible prefix.
            if self._pool_storage is None:
                return mx.zeros((px.shape[0], 0, px.shape[-1]), dtype=px.dtype)
            return self._pool_storage[:, : self._pool_offset]

        B, num_new, D = px.shape
        new_offset = self._pool_offset + num_new

        # Allocate / grow storage SYNCHRONOUSLY (Python int sizing). When the
        # storage grows, we reassign self._pool_storage to a fresh tensor and
        # copy the old visible prefix. The PRE-WRITE view returned to the
        # caller is captured BEFORE this reassignment so it doesn't get
        # invalidated downstream.
        if self._pool_storage is None:
            new_size = max(self.step, num_new + 1)
            self._pool_storage = mx.zeros((B, new_size, D), dtype=px.dtype)
            pre_write = mx.zeros((B, 0, D), dtype=px.dtype)
        elif new_offset > self._pool_storage.shape[1]:
            # Grow. The old storage's prefix is what the caller will read;
            # capture it BEFORE we point self._pool_storage at the new
            # tensor. After the swap, schedule the data copy + the new
            # entry's slice-assign into the fresh tensor.
            current_size = self._pool_storage.shape[1]
            grow_by = max(self.step, new_offset - current_size + 1)
            new_size = current_size + grow_by
            old = self._pool_storage
            pre_write = old[:, : self._pool_offset]
            self._pool_storage = mx.zeros((B, new_size, D), dtype=px.dtype)
            self._pool_storage[:, : self._pool_offset] = old[:, : self._pool_offset]
        else:
            pre_write = None
            storage_bytes = (
                self._pool_storage.size * self._pool_storage.dtype.size
            )
            if storage_bytes <= _POOL_DEFER_COPY_MAX_BYTES:
                pre_write = self._pool_storage[:, : self._pool_offset]

        # Queue the lazy slice-assign. When pre_write was captured (small
        # pool), SDPA reads it and has no dependency on the compress kernel
        # that produced px (W4). For LARGE pools, no pre-write reference is
        # held so the slice-update DONATES the old buffer (in-place write,
        # no O(P*D) copy); the post-write prefix view below excludes the
        # just-written slot, so visibility semantics are identical.
        self._pool_storage[:, self._pool_offset : new_offset] = px
        # Stage the offset bump for next-step commit.
        self._pending_offset_bump += num_new
        if pre_write is None:
            # Donation determinism: enqueue the slice-update NOW so it
            # evaluates after the previous cycle's view consumers (GPU queue
            # order) but before this cycle's attention graph aliases the
            # buffer again. Measured: without this, async-fence pipelining
            # keeps stale views alive at eval time and the write silently
            # degrades to a full O(P*D) copy (~0.85ms/flush at 500K shapes
            # vs ~0 donated).
            mx.async_eval(self._pool_storage)
            return self._pool_storage[:, : self._pool_offset]
        return pre_write

    def make_mask(self, L: int = 1, offset: int = 0):
        """Build a causal validity mask for pooled positions.

        Query at absolute position ``offset + j`` can attend to pooled token
        ``i`` iff ``i < (offset + j) // ratio``.

        Returns ``(N, P)`` bool mask, or ``None`` when every pooled position
        is visible to every query (common during decode).
        """
        if self.pooled is None or L == 1:
            return None

        # Tiny L == decode-time speculative VERIFY: all query tokens sit at the
        # generation frontier, after every pooled block, so all are causal.
        # Only large-L prefill chunks need per-query causal masking. (Mirrors
        # BatchPoolingCache.make_mask; guards against a windowed/stale offset
        # over-restricting the pooled causal cutoff.) See _POOL_VERIFY_MAX_L.
        if L <= _POOL_VERIFY_MAX_L:
            return None

        pool_idx = mx.arange(self.pooled.shape[1])
        query_idx = mx.arange(offset + 1, offset + L + 1)
        return pool_idx < query_idx[:, None] // self.ratio

    @property
    def state(self):
        buf_kv = self.buf_kv[:, : self.remainder] if self.remainder > 0 else None
        buf_gate = self.buf_gate[:, : self.remainder] if self.remainder > 0 else None
        return (
            buf_kv,
            buf_gate,
            self.pooled,
            self._overlap_kv_carry,
            self._overlap_gate_carry,
        )

    @state.setter
    def state(self, v):
        # Backward-compat: older 3-tuple state (pre chunk-boundary fix) has
        # no persisted overlap carry -- treat it as "sequence start" (None),
        # matching the exact prior always-zero behavior for the first window
        # after a restore. New 5-tuple state round-trips the carry exactly.
        if len(v) == 5:
            buf_kv, buf_gate, pooled, kv_carry, gate_carry = v
        else:
            buf_kv, buf_gate, pooled = v
            kv_carry = gate_carry = None
        self.remainder = 0
        self.buf_kv = self.buf_gate = None
        if buf_kv is not None:
            self.accumulate_windows(buf_kv, buf_gate, 0)
        self.pooled = pooled
        self._overlap_kv_carry = kv_carry
        self._overlap_gate_carry = gate_carry

    @property
    def meta_state(self):
        return self.ratio

    @meta_state.setter
    def meta_state(self, v):
        self.ratio = v

    def is_trimmable(self):
        return self.pooled is None

    def trim(self, n):
        n = min(self.remainder, n)
        self.remainder -= n
        return n

    def save_meta(self):
        """Snapshot the full mutable pool state for speculative rollback.

        The speculative verify forward processes [y, draft_0, ...,
        draft_{gamma-1}] in one prompt-mode pass, which mutates this cache
        (flushes pooled windows, advances ``_pool_offset``, rewrites the
        remainder buffer) based on tokens that may be REJECTED. ``trim()``
        can only shrink ``remainder`` — it cannot un-flush a pooled entry
        or restore overwritten buffer contents. So the spec orchestrator
        snapshots here BEFORE verify and, on rejection, calls
        ``restore_meta`` to rewind to the pre-verify state, then re-pools
        only the committed tokens via a commit-forward.

        Returns an opaque tuple. The remainder buffer slices are
        materialized (copied) because ``accumulate_windows`` slice-assigns
        into ``buf_kv``/``buf_gate`` in place during verify, which would
        otherwise corrupt a view-based snapshot.
        """
        buf_kv = None
        buf_gate = None
        if (
            self.buf_kv is not None
            and self.buf_gate is not None
            and self.remainder > 0
        ):
            buf_kv = mx.array(self.buf_kv[:, : self.remainder])
            buf_gate = mx.array(self.buf_gate[:, : self.remainder])
        return (
            self._pool_offset,
            self._pending_offset_bump,
            self.remainder,
            buf_kv,
            buf_gate,
        )

    def restore_meta(self, snap):
        """Rewind to a ``save_meta`` snapshot (speculative rollback).

        ``_pool_offset`` is rewound so any pooled entries flushed from
        rejected drafts during verify become invisible (and their storage
        slots are overwritten by the subsequent commit-forward). The
        remainder buffer contents are restored from the materialized
        snapshot so a future flush can't pack a rejected token into a
        pooled window.
        """
        pool_offset, pending_bump, remainder, buf_kv, buf_gate = snap
        self._pool_offset = pool_offset
        self._pending_offset_bump = pending_bump
        self.remainder = remainder
        if buf_kv is not None:
            if self.buf_kv is None or self.buf_gate is None:
                self.buf_kv = mx.zeros(
                    (buf_kv.shape[0], self.ratio, buf_kv.shape[2]),
                    dtype=buf_kv.dtype,
                )
                self.buf_gate = mx.zeros(
                    (buf_gate.shape[0], self.ratio, buf_gate.shape[2]),
                    dtype=buf_gate.dtype,
                )
            self.buf_kv[:, : buf_kv.shape[1]] = buf_kv
            self.buf_gate[:, : buf_gate.shape[1]] = buf_gate

    # ── Cache-level speculative rollback (EXO_DSV4_SPEC_CACHE_ROLLBACK) ──
    # Replaces the commit-forward model replay on rejection. Flush
    # attribution decides the cheap path:
    #   * flush boundary inside the COMMITTED prefix (or no flush): trim()
    #     is already exact — post-verify remainder/_processed minus the
    #     rejected count equals the sequential state, buf contents beyond
    #     the remainder are dead, and the flushed pooled entry was computed
    #     from committed tokens only.
    #   * flush caused by a REJECTED token: restore_meta(snapshot), then
    #     re-accumulate the committed prefix from the stashed inputs. The
    #     re-push cannot flush (rem0 + keep < ratio by the case condition),
    #     so it is pure buffer arithmetic — no compress, no model forward.
    _spec_stash_armed = False
    _spec_pushed: Optional[list] = None

    def arm_spec_stash(self):
        self._spec_pushed = []
        self._spec_stash_armed = True

    def disarm_spec_stash(self):
        self._spec_stash_armed = False

    def spec_pushed_rows(self):
        if not self._spec_pushed:
            return 0
        return sum(kv.shape[1] for kv, _, _ in self._spec_pushed)

    def _spec_flush_counts(self, rem0, keep):
        pushed = self.spec_pushed_rows()
        flushes_total = (rem0 + pushed) // self.ratio
        flushes_committed = (rem0 + keep) // self.ratio
        return pushed, flushes_total, flushes_committed

    def spec_can_rollback(self, snap, keep, expected_pushed):
        rem0 = snap[2]
        pushed, flushes_total, flushes_committed = self._spec_flush_counts(
            rem0, keep
        )
        if pushed != expected_pushed or keep > pushed:
            return False
        if flushes_committed == flushes_total or flushes_committed == 0:
            return True
        # MIXED attribution (a flush inside the committed prefix AND a
        # later one caused by a rejected row — only possible at
        # gamma+1 > ratio): cache-level partial restore is exact ONLY
        # when every stashed push is a single row (the rowseq per-row
        # decode path) — then each committed flush's pooled entry was
        # computed row-sequentially by the verify and is bitwise equal
        # to sequential decode's, so it can simply be KEPT. A batched
        # prompt-mode push computes pooled entries with different
        # numerics; those verifies keep the commit-forward fallback.
        return all(kv.shape[1] == 1 for kv, _, _ in self._spec_pushed or [])

    def spec_rollback(self, snap, keep):
        rem0 = snap[2]
        pushed, flushes_total, flushes_committed = self._spec_flush_counts(
            rem0, keep
        )
        if flushes_committed == flushes_total:
            self.trim(pushed - keep)
        elif flushes_committed == 0:
            self.restore_meta(snap)
            done = 0
            for kv, gate, offset in self._spec_pushed or []:
                if done == keep:
                    break
                take = min(keep - done, kv.shape[1])
                r_kv, _, _ = self.accumulate_windows(
                    kv[:, :take], gate[:, :take], offset
                )
                assert r_kv.shape[1] == 0, "spec_rollback re-push flushed"
                done += take
        else:
            # MIXED: keep the committed-prefix flushes, drop the
            # rejected-row flushes, rebuild the remainder from the
            # stashed committed tail. No model forward, no compress.
            #
            # Slot layout: under per-row pushes every prior pending bump
            # is committed by the next row's commit_pending before that
            # row's flush writes, so flush i wrote storage slot
            # total0 + (i-1). The first flushes_committed entries are
            # therefore in place and bitwise-sequential; rewinding the
            # visible+pending total to total0 + flushes_committed hides
            # exactly the rejected-row entries (their slots are
            # overwritten by future flushes, as usual for the deferred
            # write path). Distributing the total entirely into
            # _pool_offset is safe: every pool-state reader commits
            # pending first (Compressor.__call__ top), so only the sum
            # is observable.
            pool_offset0, pending0 = snap[0], snap[1]
            self._pool_offset = pool_offset0 + pending0 + flushes_committed
            self._pending_offset_bump = 0
            # New remainder = committed rows past the last committed
            # flush boundary. In the mixed case rem0 < ratio <=
            # flushes_committed * ratio, so these rows are all stashed
            # verify rows (the last new_rem of the keep committed rows).
            new_rem = (rem0 + keep) % self.ratio
            if new_rem > 0:
                rows_kv = []
                rows_gate = []
                done = 0
                for kv, gate, _offset in self._spec_pushed or []:
                    if done == keep:
                        break
                    take = min(keep - done, kv.shape[1])
                    rows_kv.append(kv[:, :take])
                    rows_gate.append(gate[:, :take])
                    done += take
                tail_kv = mx.concatenate(rows_kv, axis=1)[:, -new_rem:]
                tail_gate = mx.concatenate(rows_gate, axis=1)[:, -new_rem:]
                self.buf_kv[:, :new_rem] = tail_kv
                self.buf_gate[:, :new_rem] = tail_gate
            self.remainder = new_rem
        self._spec_pushed = None

    def size(self):
        return 0 if self.pooled is None else self.pooled.shape[1]

    def empty(self):
        return self.pooled is None and self.remainder == 0

    @property
    def nbytes(self):
        total = 0
        if self.buf_kv is not None:
            total += self.buf_kv.nbytes + self.buf_gate.nbytes
        if self.pooled is not None:
            total += self.pooled.nbytes
        return total

    @classmethod
    def merge(cls, caches):
        return BatchPoolingCache.merge(caches)


class BatchPoolingCache(_BaseCache):
    """Batched pooling cache with per-element variable-length tracking."""

    def commit_pending(self) -> None:
        """Apply per-stream pool-length bumps staged by the previous
        ``update_and_fetch_deferred`` call. Mirrors PoolingCache W4 path-1;
        Compressor.__call__ invokes this at the top of every forward.
        """
        if any(self._pending_bumps):
            for i, bump in enumerate(self._pending_bumps):
                self._pool_lengths[i] += bump
            self._pending_bumps = [0] * len(self._pending_bumps)
        if self.pooled is not None:
            self._visible_width = self.pooled.shape[1]

    def update_and_fetch_deferred(self, px: mx.array):
        """Per-stream deferred pool update — the batched twin of
        PoolingCache.update_and_fetch_deferred (W4 path-1).

        HISTORY (the c>=2 B-invariance skew, 2026-07-06): this used to fall
        back to the SYNCHRONOUS path ("c=2 frozen"), so at c>=2 a just-
        pooled entry was attendable IMMEDIATELY while at c=1 it becomes
        attendable NEXT step. Identical content therefore produced different
        pool visibility at B>=2 vs B=1 (measured: P=13 vs P=14 at the r4
        indexer during an L=3 MTP verify) — a structural, non-numeric batch
        divergence in every pooled attention layer, worst in L>1 verify
        chunks. Implementing true deferral restores B-invariance.

        Semantics: write ``px`` into pool storage NOW at each stream's
        current ``_pool_lengths``; stage the per-stream length bumps in
        ``_pending_bumps`` for the next ``commit_pending()``. Return the
        PRE-WRITE tensor (captured before the slice-assigns), so SDPA's lazy
        graph has no dependency on the compress kernel; per-stream masks use
        the pre-bump ``_pool_lengths``, so the new entries are invisible
        until commit — exactly the c=1 behavior.
        """
        B, N, D = px.shape
        if any(self._pending_bumps):
            raise RuntimeError(
                "update_and_fetch_deferred called with uncommitted bumps — "
                "Compressor must commit_pending() first"
            )

        if N == 0:
            if self.pooled is None:
                return mx.zeros((B, 0, D), dtype=px.dtype)
            return self.pooled

        new_counts = [
            (self._processed[i] - self.remainder[i]) // self.ratio
            - self._pool_lengths[i]
            for i in range(B)
        ]
        max_new = max(new_counts)
        if max_new == 0:
            if self.pooled is None:
                return mx.zeros((B, 0, D), dtype=px.dtype)
            return self.pooled

        max_pool = max(self._pool_lengths) + max_new

        # Capture the pre-write visible tensor BEFORE any growth/assign.
        # Slice-assign below rebinds self.pooled to a new array version, so
        # this captured object never gains a dependency on px's producer.
        # LARGE pools (> _POOL_DEFER_COPY_MAX_BYTES): skip the pre-write
        # capture — holding it blocks MLX slice-update donation and forces a
        # full O(P*D) pool copy per flush (the long-ctx decode slope). The
        # post-write tensor is returned instead; visibility is governed by
        # the pre-bump _pool_lengths masks, so semantics are identical.
        if self.pooled is None:
            visible = mx.zeros((B, 0, D), dtype=px.dtype)
            self.pooled = mx.zeros((B, max_pool, D), dtype=px.dtype)
        else:
            if self.pooled.shape[1] < max_pool:
                # Chunked growth (see _POOL_GROW_* at module scope). Gates:
                #   ratio <= _POOL_GROW_MAX_RATIO — r=128 pools feed
                #     CompressedAttention, which never top-ks, so any pad is
                #     attended (masked) and drifts. Never pad them.
                #   min(_pool_lengths) >= _POOL_GROW_MIN — every stream must
                #     already expose at least index_topk VALID columns. Then
                #     both arms are > index_topk (sparse branch in both, no
                #     branch flip) AND k = min(index_topk, P) never has to
                #     reach past the valid columns into a masked/pad column,
                #     so the top-k selects the same real columns in the same
                #     order regardless of width. Using min(_pool_lengths)
                #     rather than max_pool also keeps this true for a ragged
                #     batch, where a short stream could otherwise be forced to
                #     select finfo.min columns whose relative order among an
                #     enlarged tie-set is not a documented MLX guarantee.
                _target = max_pool
                if (
                    _POOL_GROW_STEP > 1
                    and self.ratio <= _POOL_GROW_MAX_RATIO
                    and min(self._pool_lengths) >= _POOL_GROW_MIN
                ):
                    _target = (
                        ((max_pool + _POOL_GROW_STEP - 1) // _POOL_GROW_STEP)
                        * _POOL_GROW_STEP
                    )
                pad = mx.zeros(
                    (B, _target - self.pooled.shape[1], D), dtype=px.dtype
                )
                self.pooled = mx.concatenate([self.pooled, pad], axis=1)
            pool_bytes = self.pooled.size * self.pooled.dtype.size
            visible = (
                None if pool_bytes > _POOL_DEFER_COPY_MAX_BYTES else self.pooled
            )

        for i in range(B):
            nc = new_counts[i]
            if nc > 0:
                pl = self._pool_lengths[i]
                self.pooled[i, pl : pl + nc] = px[i, :nc]
                self._pending_bumps[i] = nc

        if visible is None:
            # Donation determinism — see PoolingCache.update_and_fetch_deferred.
            mx.async_eval(self.pooled)
            visible = self.pooled
        self._visible_width = visible.shape[1]
        return visible

    def __init__(self, ratio: int, left_padding: List[int]):
        self.ratio = ratio

        if not all(p == 0 for p in left_padding):
            raise RuntimeError("BatchPoolingCache does not support left padding")

        batch_size = len(left_padding)

        self.buf_kv = None
        self.buf_gate = None
        self.remainder = [0] * batch_size

        self.pooled = None
        self._pool_lengths = [0] * batch_size
        # Per-stream deferred pool-length bumps (W4 path-1 parity with
        # PoolingCache._pending_offset_bump). Staged by
        # update_and_fetch_deferred, applied by commit_pending.
        self._pending_bumps = [0] * batch_size
        # Width of the pool tensor most recently RETURNED to the model (the
        # visible pool). With a deferred update in flight this is the
        # pre-growth storage width; masks must match it, not storage width.
        self._visible_width = None

        self._lengths = [2**31] * batch_size
        self._processed = [0] * batch_size

        # ---- overlap-pooling (compress_ratio == 4) cross-call carry ------
        # Per-stream twin of PoolingCache._overlap_kv_carry. Stored as a
        # single (B, 1, ratio, half_dim) array (row i belongs ONLY to stream
        # i) plus a per-stream "have we ever stored a carry" flag, because
        # streams in a batch hit their first complete pooled window at
        # different calls. ``None`` until the first window completes anywhere.
        self._overlap_kv_carry = None
        self._overlap_gate_carry = None
        self._overlap_carry_valid = [False] * batch_size
        # Complete pooled windows produced by the most recent
        # accumulate_windows call, PER STREAM. Streams differ because
        # ``usable[i]`` differs; the zero-padded rows of the returned r_kv
        # must never be mistaken for real windows.
        self._overlap_windows_this_call = [0] * batch_size

    def fetch_overlap_carry(self, batch_size, ratio, half_dim, dtype):
        """Return (kv_carry, gate_carry), shape (B, 1, ratio, half_dim).

        Rows for streams that have not yet produced any pooled window get
        the zero/-inf sequence-start pad; rows for streams that have get
        THEIR OWN persisted carry. Never broadcasts one stream's carry onto
        another.
        """
        zeros = mx.zeros((batch_size, 1, ratio, half_dim), dtype=dtype)
        neg_inf = mx.full((batch_size, 1, ratio, half_dim), -mx.inf, dtype=dtype)
        stored_kv = self._overlap_kv_carry
        stored_gate = self._overlap_gate_carry
        if stored_kv is None or stored_gate is None:
            return zeros, neg_inf
        if len(self._overlap_carry_valid) != batch_size:
            # Invariant guard (defense in depth): the per-stream carry lists
            # must always track the current decode batch width. A mismatch
            # means a structural op (extend/filter) resized the batch without
            # also resizing the overlap-carry structures — instead of an
            # opaque MLX reshape error we surface this clearly, and instead of
            # silently dropping a real carry we refuse to proceed.
            raise ValueError(
                "BatchPoolingCache overlap-carry invariant violated: "
                f"_overlap_carry_valid has {len(self._overlap_carry_valid)} "
                f"entries but the current decode batch width is {batch_size}. "
                "extend()/filter() did not resize the overlap-carry structures "
                "to match — this is a bug in the cache structural-op path."
            )
        valid = mx.array(self._overlap_carry_valid).reshape(batch_size, 1, 1, 1)
        kv_carry = mx.where(valid, stored_kv.astype(dtype), zeros)
        gate_carry = mx.where(valid, stored_gate.astype(dtype), neg_inf)
        return kv_carry, gate_carry

    def overlap_carry_index(self, num_windows: int):
        """Per-stream index of the window whose tail feeds the next carry.

        ``num_windows`` is the padded window count of the batched compress
        input; the REAL per-stream count is ``_overlap_windows_this_call``.
        Streams with zero real windows get index 0 (a padded row); their
        gathered value is discarded by ``store_overlap_carry``.
        """
        return mx.array(
            [max(n - 1, 0) for n in self._overlap_windows_this_call],
            dtype=mx.int32,
        )

    def store_overlap_carry(self, last_kv_a, last_gate_a) -> None:
        """Persist the per-stream carry, updating ONLY streams that actually
        produced a complete window this call. A stream that produced none
        keeps the carry from its own previous chunk — overwriting it with
        the zero-padded row would silently corrupt that stream."""
        produced = [n > 0 for n in self._overlap_windows_this_call]
        if not any(produced):
            return
        prev_kv = self._overlap_kv_carry
        prev_gate = self._overlap_gate_carry
        if prev_kv is None or prev_gate is None:
            prev_kv = mx.zeros_like(last_kv_a)
            prev_gate = mx.full(
                last_gate_a.shape, -mx.inf, dtype=last_gate_a.dtype
            )
        keep = mx.array(produced).reshape(len(produced), 1, 1, 1)
        self._overlap_kv_carry = mx.where(
            keep, last_kv_a, prev_kv.astype(last_kv_a.dtype)
        )
        self._overlap_gate_carry = mx.where(
            keep, last_gate_a, prev_gate.astype(last_gate_a.dtype)
        )
        for i, p in enumerate(produced):
            if p:
                self._overlap_carry_valid[i] = True

    @property
    def offset(self):
        return mx.array(self._pool_lengths, dtype=mx.int32)

    def prepare(self, *, lengths=None, right_padding=None, left_padding=None):
        if left_padding is not None:
            raise RuntimeError("BatchPoolingCache does not support left padding")
        if lengths is not None:
            self._lengths = [p + l for p, l in zip(self._processed, lengths)]

    def finalize(self):
        self._lengths = [2**31] * len(self._pool_lengths)

    def accumulate_windows(self, kv: mx.array, gate: mx.array, offset):
        B, L, D1 = kv.shape
        _, _, D2 = gate.shape
        ratio = self.ratio

        if self._spec_stash_armed:
            self._spec_pushed.append((kv, gate, offset))

        if self.buf_kv is None:
            self.buf_kv = mx.zeros((B, ratio, D1), dtype=kv.dtype)
            self.buf_gate = mx.zeros((B, ratio, D2), dtype=gate.dtype)

        valid_lengths = [min(l - p, L) for l, p in zip(self._lengths, self._processed)]
        if max(valid_lengths) != L:
            raise RuntimeError()
        for i in range(B):
            self._processed[i] += valid_lengths[i]

        totals = [vl + r for vl, r in zip(valid_lengths, self.remainder)]
        usable = [(t // ratio) * ratio for t in totals]
        max_usable = max(usable)
        new_remainder = [t % ratio for t in totals]

        # No sequence produced a full window yet
        if max_usable == 0:
            self._overlap_windows_this_call = [0] * B
            for i in range(B):
                r = self.remainder[i]
                vl = valid_lengths[i]
                self.buf_kv[i, r : r + vl] = kv[i, :vl]
                self.buf_gate[i, r : r + vl] = gate[i, :vl]
            self.remainder = new_remainder

            r_kv = mx.zeros((B, 0, D1), dtype=kv.dtype)
            r_gate = mx.zeros((B, 0, D2), dtype=gate.dtype)
            r_base = 0
            return r_kv, r_gate, r_base

        # At least one sequence completed a window
        # Per-stream complete-window counts for this call (overlap carry).
        self._overlap_windows_this_call = [u // ratio for u in usable]
        r_kv = mx.zeros((B, max_usable, D1), dtype=kv.dtype)
        r_gate = mx.zeros((B, max_usable, D2), dtype=gate.dtype)
        r_base = [0] * B

        new_buf_kv = mx.zeros_like(self.buf_kv)
        new_buf_gate = mx.zeros_like(self.buf_gate)

        for i in range(B):
            r = self.remainder[i]
            vl = valid_lengths[i]
            u = usable[i]
            nr = new_remainder[i]

            if u > 0:
                # Tokens from the buffer (the leftover from last call)
                if r > 0:
                    r_kv[i, :r] = self.buf_kv[i, :r]
                    r_gate[i, :r] = self.buf_gate[i, :r]

                # Tokens from the new input that complete full windows
                consume = u - r
                r_kv[i, r : r + consume] = kv[i, :consume]
                r_gate[i, r : r + consume] = gate[i, :consume]

                r_base[i] = (
                    offset[i] - r if isinstance(offset, mx.array) else offset - r
                )

            # Fill new remainder buffer from the tail of the input
            if nr > 0:
                if u > 0:
                    # Old remainder was consumed into usable output;
                    # new remainder is purely from the tail of new input.
                    new_buf_kv[i, :nr] = kv[i, vl - nr : vl]
                    new_buf_gate[i, :nr] = gate[i, vl - nr : vl]
                else:
                    # No full window produced: carry over old buffer and
                    # append any new valid tokens.
                    if r > 0:
                        new_buf_kv[i, :r] = self.buf_kv[i, :r]
                        new_buf_gate[i, :r] = self.buf_gate[i, :r]
                    if vl > 0:
                        new_buf_kv[i, r : r + vl] = kv[i, :vl]
                        new_buf_gate[i, r : r + vl] = gate[i, :vl]

        self.buf_kv = new_buf_kv
        self.buf_gate = new_buf_gate
        self.remainder = new_remainder

        r_base = mx.array(r_base)
        return r_kv, r_gate, r_base

    def update_and_fetch(self, px: mx.array):
        B, N, D = px.shape

        if N == 0:
            if self.pooled is None:
                return mx.zeros((B, 0, D), dtype=px.dtype)
            return self.pooled

        # Derive how many new pooled tokens each sequence actually produced.
        new_counts = [
            (self._processed[i] - self.remainder[i]) // self.ratio
            - self._pool_lengths[i]
            for i in range(B)
        ]
        max_new = max(new_counts)
        if max_new == 0:
            if self.pooled is None:
                return mx.zeros((B, 0, D), dtype=px.dtype)
            return self.pooled

        max_pool = max(self._pool_lengths) + max_new

        if self.pooled is None:
            self.pooled = mx.zeros((B, max_pool, D), dtype=px.dtype)
        elif self.pooled.shape[1] < max_pool:
            pad = mx.zeros((B, max_pool - self.pooled.shape[1], D), dtype=px.dtype)
            self.pooled = mx.concatenate([self.pooled, pad], axis=1)

        for i in range(B):
            nc = new_counts[i]
            if nc > 0:
                pl = self._pool_lengths[i]
                self.pooled[i, pl : pl + nc] = px[i, :nc]
                self._pool_lengths[i] = pl + nc

        self._visible_width = self.pooled.shape[1]
        return self.pooled

    def make_mask(self, L: int = 1, offset=0):
        if self.pooled is None:
            return None

        B, P, _ = self.pooled.shape
        # Mask width must match the pool tensor the model actually consumes.
        # With a deferred update staged, storage has grown past the visible
        # width returned by update_and_fetch_deferred; masks over storage
        # width would broadcast-mismatch (and expose the deferred slot).
        if self._visible_width is not None:
            P = min(P, self._visible_width)
        pool_lengths = mx.array(self._pool_lengths)

        # Length based mask
        pool_idx = mx.arange(P)[None, None, :]
        valid = pool_idx < pool_lengths[:, None, None]

        # Decode so no need for causal masking
        if L == 1:
            if all(pl == P for pl in self._pool_lengths):
                return None
            return valid

        # L>1. Two callers reach here:
        #   (a) PREFILL chunk: the L query tokens (L == prefill_step_size, e.g.
        #       128/4096) span absolute positions [offset, offset+L) within the
        #       growing context; `offset` is the large correct chunk start, so
        #       pooled blocks must be causal-masked per query position.
        #   (b) SPECULATIVE VERIFY at decode: L == gamma+1 (tiny, <= ~8) query
        #       tokens all sit at the GENERATION FRONTIER, strictly AFTER every
        #       pooled block, so ALL `valid` pooled blocks are causal (same as
        #       the L==1 decode case). CRUCIALLY the per-stream local sliding-
        #       window cache passes its WINDOWED offset (e.g. 131) here, not the
        #       absolute token position — feeding that into the causal cutoff
        #       (query_pos//ratio) wrongly leaves only ~1 pooled block visible
        #       → the long-range needle is masked out → c>=2 spec needle miss.
        # The verify's tiny L is the reliable discriminator (prefill chunks are
        # >> gamma+1). For the verify, every valid pooled block precedes the
        # frontier queries — identical to the L==1 decode case, so mirror it
        # exactly (None when fully valid, else the length-only mask) to keep
        # the verify's SDPA numerics bit-identical to the working decode path.
        if L <= _POOL_VERIFY_MAX_L:
            if all(pl == P for pl in self._pool_lengths):
                return None
            return valid

        if isinstance(offset, mx.array):
            query_pos = offset[:, None] + mx.arange(1, L + 1)
        else:
            query_pos = offset + mx.arange(offset + 1, offset + L + 1)[None]

        causal = pool_idx < (query_pos[..., None] // self.ratio)
        mask = causal & valid
        return mask

    @property
    def state(self):
        return (
            self.buf_kv,
            self.buf_gate,
            self.pooled,
            self._overlap_kv_carry,
            self._overlap_gate_carry,
        )

    @state.setter
    def state(self, v):
        # Backward-compat with the pre-carry 3-tuple state, mirroring
        # PoolingCache.state: no persisted carry means "sequence start".
        if len(v) == 5:
            (
                self.buf_kv,
                self.buf_gate,
                self.pooled,
                self._overlap_kv_carry,
                self._overlap_gate_carry,
            ) = v
        else:
            self.buf_kv, self.buf_gate, self.pooled = v
            self._overlap_kv_carry = None
            self._overlap_gate_carry = None
            self._overlap_carry_valid = [False] * len(self._pool_lengths)

    @property
    def meta_state(self):
        self.commit_pending()  # see filter(); keeps the tuple shape stable
        return (
            self.ratio,
            self.remainder,
            self._pool_lengths,
            self._processed,
            self._overlap_carry_valid,
            self._overlap_windows_this_call,
        )

    @meta_state.setter
    def meta_state(self, v):
        if len(v) == 6:
            (
                self.ratio,
                self.remainder,
                self._pool_lengths,
                self._processed,
                self._overlap_carry_valid,
                self._overlap_windows_this_call,
            ) = v
        else:
            self.ratio, self.remainder, self._pool_lengths, self._processed = v
            self._overlap_carry_valid = [False] * len(self._pool_lengths)
            self._overlap_windows_this_call = [0] * len(self._pool_lengths)
        self._pending_bumps = [0] * len(self._pool_lengths)

    def is_trimmable(self):
        return self.pooled is None

    def trim(self, n):
        n = min(min(self.remainder), n)
        for i in range(len(self.remainder)):
            self.remainder[i] -= n
            self._processed[i] -= n
        return n

    # Cache-level speculative rollback — see PoolingCache for the flush-
    # attribution rationale. B=1 only (the dsv4_mtp single-stream path);
    # per-stream flush boundaries diverge at B>1, so refuse and let the
    # orchestrator fall back to the commit-forward.
    #
    # Deferred-bump note for the trim path: when the committed prefix's
    # flush was followed by another verify row, that row's commit_pending
    # already applied the staged bump, while token-by-token sequential
    # decode would still hold it pending at the commit point. The SPLIT
    # differs but the (length + pending) TOTAL matches, and commit_pending
    # runs at the top of every Compressor call before any read of pool
    # state — so the two states are indistinguishable from the next
    # forward onward.
    _spec_stash_armed = False
    _spec_pushed: Optional[list] = None

    def arm_spec_stash(self):
        self._spec_pushed = []
        self._spec_stash_armed = True

    def disarm_spec_stash(self):
        self._spec_stash_armed = False

    def spec_pushed_rows(self):
        if not self._spec_pushed:
            return 0
        return sum(kv.shape[1] for kv, _, _ in self._spec_pushed)

    def _spec_flush_counts(self, rem0, keep):
        pushed = self.spec_pushed_rows()
        flushes_total = (rem0 + pushed) // self.ratio
        flushes_committed = (rem0 + keep) // self.ratio
        return pushed, flushes_total, flushes_committed

    def _spec_stream_flushes(self, snap, keep):
        """Per-stream (flushes_total, flushes_committed) given the uniform
        committed count ``keep`` (batch-uniform under min-acceptance)."""
        pushed = self.spec_pushed_rows()
        out = []
        for rem0 in snap[1]:
            out.append(
                (
                    (rem0 + pushed) // self.ratio,
                    (rem0 + keep) // self.ratio,
                )
            )
        return pushed, out

    def spec_can_rollback(self, snap, keep, expected_pushed):
        pushed, per_stream = self._spec_stream_flushes(snap, keep)
        if pushed != expected_pushed or keep > pushed:
            return False
        # Cache-level undo needs a batch-uniform branch: either EVERY
        # stream keeps its flushes (trim is exact per stream — remainder/
        # _processed decrement uniformly), or NO stream's committed prefix
        # flushed (restore + re-accumulate cannot re-flush for any stream).
        if all(ft == fc for ft, fc in per_stream) or all(
            fc == 0 for _, fc in per_stream
        ):
            return True
        # MIXED attribution (committed-prefix flush AND rejected-row
        # flush, gamma+1 > ratio): partial restore is exact when B == 1
        # and every stashed push is a single row (rowseq per-row decode
        # path) — the committed flushes' pooled entries were computed
        # row-sequentially by the verify (bitwise = sequential decode)
        # and are simply KEPT. B > 1 or batched pushes -> commit-forward.
        return len(snap[0]) == 1 and all(
            kv.shape[1] == 1 for kv, _, _ in self._spec_pushed or []
        )

    def spec_rollback(self, snap, keep):
        pushed, per_stream = self._spec_stream_flushes(snap, keep)
        trim_branch = all(ft == fc for ft, fc in per_stream)
        restore_branch = not trim_branch and all(
            fc == 0 for _, fc in per_stream
        )
        if os.environ.get("EXO_DSV4_SPEC_RB_LOG") == "1":
            import sys as _srb_sys

            _branch = (
                "trim" if trim_branch
                else ("restore" if restore_branch else "mixed")
            )
            _srb_sys.stderr.write(
                f"[SPEC-RB] pool id={id(self) % 100000} ratio={self.ratio} "
                f"rem0={snap[1]} rem_now={self.remainder} keep={keep} "
                f"pushed={pushed} fl={per_stream} "
                f"branch={_branch}\n"
            )
        if trim_branch:
            self.trim(pushed - keep)
        elif restore_branch:
            self.restore_meta(snap)
            done = 0
            for kv, gate, offset in self._spec_pushed or []:
                if done == keep:
                    break
                take = min(keep - done, kv.shape[1])
                r_kv, _, _ = self.accumulate_windows(
                    kv[:, :take], gate[:, :take], offset
                )
                assert r_kv.shape[1] == 0, "spec_rollback re-push flushed"
                done += take
        else:
            # MIXED, B == 1 (gated by spec_can_rollback): keep the
            # committed-prefix flushes, drop the rejected-row flushes,
            # rebuild the remainder from the stashed committed tail. No
            # model forward, no compress.
            #
            # Slot layout: update_and_fetch_deferred refuses to run with
            # an uncommitted bump, so every flush wrote at the committed
            # _pool_lengths of its moment — flush i sits at storage slot
            # total0 + (i-1). The first flushes_committed entries are in
            # place and bitwise-sequential; rewinding the length+pending
            # TOTAL to total0 + flushes_committed hides exactly the
            # rejected-row entries. Only the total is observable:
            # commit_pending runs at the top of every Compressor call
            # before any read of pool state.
            fc = per_stream[0][1]
            rem0 = snap[1][0]
            total0 = snap[0][0] + snap[5][0]
            new_width = total0 + fc
            self._pool_lengths = [new_width]
            self._pending_bumps = [0]
            # trim() keeps _processed - remainder invariant the same way:
            # sequential decode after `keep` committed rows sits at
            # processed0 + keep.
            self._processed = [snap[2][0] + keep]
            # In the mixed case rem0 < ratio <= fc * ratio, so the new
            # remainder rows are all stashed verify rows (the last
            # new_rem of the keep committed rows).
            new_rem = (rem0 + keep) % self.ratio
            self.remainder = [new_rem]
            if new_rem > 0:
                rows_kv = []
                rows_gate = []
                done = 0
                for kv, gate, _offset in self._spec_pushed or []:
                    if done == keep:
                        break
                    take = min(keep - done, kv.shape[1])
                    rows_kv.append(kv[:, :take])
                    rows_gate.append(gate[:, :take])
                    done += take
                tail_kv = mx.concatenate(rows_kv, axis=1)[:, -new_rem:]
                tail_gate = mx.concatenate(rows_gate, axis=1)[:, -new_rem:]
                self.buf_kv[:, :new_rem] = tail_kv
                self.buf_gate[:, :new_rem] = tail_gate
            # Width discipline (see save_meta): slice off the rejected
            # flushes' deferred-write pad so subsequent forwards attend
            # over the SAME K-width sequential decode would; sequential's
            # storage after fc flushes is exactly new_width columns and
            # its _visible_width equals it (flush rows return the padded
            # storage; non-flush rows commit_pending to storage width).
            if self.pooled is not None and self.pooled.shape[1] > new_width:
                self.pooled = self.pooled[:, :new_width]
            self._visible_width = new_width
        self._spec_pushed = None

    def save_meta(self):
        """Snapshot mutable pooling state for speculative rollback.

        The c>=2 spec verify pushes gamma+1 draft tokens per stream through
        accumulate_windows + update_and_fetch, which mutate buf_kv/buf_gate/
        remainder/_processed and (on a window flush) pooled/_pool_lengths.
        Rejected drafts must NOT leave their compressed summaries baked into
        the long-range pool, or the sparse indexer retrieves contaminated
        blocks → coherent-but-wrong output (e.g. needle miss at 100K) even
        after the local rotating cache is rolled back per-stream.

        buf_kv/buf_gate are materialized (copied) because accumulate_windows
        slice-assigns into them in place. pooled is NOT copied: restore_meta
        only rewinds _pool_lengths, and the next real flush overwrites the
        rejected pooled slots via the slice-assign at update_and_fetch.
        """
        buf_kv = None if self.buf_kv is None else mx.array(self.buf_kv)
        buf_gate = None if self.buf_gate is None else mx.array(self.buf_gate)
        return (
            list(self._pool_lengths),
            list(self.remainder),
            list(self._processed),
            buf_kv,
            buf_gate,
            list(self._pending_bumps),
            # Pooled STORAGE width + last visible width (2026-07-10): the
            # verify's deferred write pads ``pooled`` by a column before the
            # rollback decision; leaving the padded tensor in place after
            # restore makes the commit-forward attend over a WIDER K (extra
            # masked row) than sequential decode ever sees — masked softmax
            # over different K-lengths differs by ulps, which is exactly the
            # reject-cycle drift ldiff_cycles.py pinned to
            # _visible_width 13 vs 12. Restore slices the pad back off.
            0 if self.pooled is None else self.pooled.shape[1],
            self._visible_width,
        )

    def restore_meta(self, snap):
        """Rewind to a save_meta snapshot (speculative rollback).

        Restores per-stream _pool_lengths/remainder/_processed and the
        materialized buf_kv/buf_gate. pooled storage is left as-is — its
        valid region is bounded by _pool_lengths (now rewound), so any
        rejected-draft pooled entries beyond the rewound lengths become
        invisible and are overwritten by the next genuine window flush.
        """
        # 8-tuple (with pooled/visible widths) since the width-restore fix;
        # 6-tuple (with pending bumps) since the deferred-update fix;
        # tolerate older tuples from snapshots taken before each.
        pooled_width = None
        visible_width = None
        if len(snap) == 8:
            (
                pool_lengths,
                remainder,
                processed,
                buf_kv,
                buf_gate,
                pending,
                pooled_width,
                visible_width,
            ) = snap
        elif len(snap) == 6:
            pool_lengths, remainder, processed, buf_kv, buf_gate, pending = snap
        else:
            pool_lengths, remainder, processed, buf_kv, buf_gate = snap
            pending = [0] * len(pool_lengths)
        self._pool_lengths = list(pool_lengths)
        self.remainder = list(remainder)
        self._processed = list(processed)
        self._pending_bumps = list(pending)
        if buf_kv is not None and self.buf_kv is not None:
            self.buf_kv = buf_kv
            self.buf_gate = buf_gate
        if pooled_width is not None:
            # Undo any deferred-write pad added during the rolled-back span
            # so subsequent forwards attend over the SAME K-width sequential
            # decode would (see save_meta). Content beyond _pool_lengths is
            # dead either way; the WIDTH is what must match.
            if pooled_width == 0:
                self.pooled = None
            elif self.pooled is not None and self.pooled.shape[1] > pooled_width:
                self.pooled = self.pooled[:, :pooled_width]
            self._visible_width = visible_width

    def size(self):
        return 0 if self.pooled is None else self.pooled.shape[1]

    def empty(self):
        return self.pooled is None and all(r == 0 for r in self.remainder)

    @property
    def nbytes(self):
        total = 0
        if self.buf_kv is not None:
            total += self.buf_kv.nbytes + self.buf_gate.nbytes
        if self.pooled is not None:
            total += self.pooled.nbytes
        return total

    def filter(self, batch_indices):
        # Structural ops run between forwards, when deferred bumps may still
        # be staged; commit them so per-stream bookkeeping can't be lost or
        # misindexed (one-entry-early visibility only at this transition).
        self.commit_pending()
        if isinstance(batch_indices, mx.array):
            idx_list = batch_indices.tolist()
        else:
            idx_list = list(batch_indices)
        # Committed above -> all bumps zero; resize to the filtered batch.
        self._pending_bumps = [0] * len(idx_list)

        if self.buf_kv is not None:
            self.buf_kv = self.buf_kv[batch_indices]
            self.buf_gate = self.buf_gate[batch_indices]
        if self.pooled is not None:
            self.pooled = self.pooled[batch_indices]

        self.remainder = [self.remainder[i] for i in idx_list]
        self._pool_lengths = [self._pool_lengths[i] for i in idx_list]
        self._lengths = [self._lengths[i] for i in idx_list]
        self._processed = [self._processed[i] for i in idx_list]

        # The four overlap-carry structures must be reindexed to the SAME
        # surviving stream set, so row i still corresponds to stream i (and
        # the lists keep length == len(idx_list)). Not doing this here was
        # the root cause of the mid-decode crash in fetch_overlap_carry when
        # a stream exited the batch while an overlap carry was persisted: the
        # stale, longer lists were reshaped to the narrower decode width.
        self._overlap_carry_valid = [
            self._overlap_carry_valid[i] for i in idx_list
        ]
        self._overlap_windows_this_call = [
            self._overlap_windows_this_call[i] for i in idx_list
        ]
        if self._overlap_kv_carry is not None:
            self._overlap_kv_carry = self._overlap_kv_carry[batch_indices]
        if self._overlap_gate_carry is not None:
            self._overlap_gate_carry = self._overlap_gate_carry[batch_indices]

    def extend(self, other):
        self.commit_pending()  # see filter()
        if hasattr(other, "commit_pending"):
            other.commit_pending()
        # Committed -> zeros; size grows to the combined batch. Missing this
        # was an IndexError at the first post-admission deferred update
        # (2026-07-06, MTP-on c=2 battery pair 1).
        self._pending_bumps = [0] * (len(self.remainder) + len(other.remainder))
        # Merge the remainder buffers
        if self.buf_kv is None and other.buf_kv is None:
            pass
        elif self.buf_kv is not None and other.buf_kv is not None:
            self.buf_kv = mx.concatenate([self.buf_kv, other.buf_kv], axis=0)
            self.buf_gate = mx.concatenate([self.buf_gate, other.buf_gate], axis=0)
        elif self.buf_kv is None:
            B = len(self.remainder)
            D1 = other.buf_kv.shape[2]
            D2 = other.buf_gate.shape[2]
            self.buf_kv = mx.concatenate(
                [mx.zeros((B, self.ratio, D1), dtype=other.buf_kv.dtype), other.buf_kv],
                axis=0,
            )
            self.buf_gate = mx.concatenate(
                [
                    mx.zeros((B, self.ratio, D2), dtype=other.buf_gate.dtype),
                    other.buf_gate,
                ],
                axis=0,
            )
        else:
            B2 = len(other.remainder)
            D1 = self.buf_kv.shape[2]
            D2 = self.buf_gate.shape[2]
            self.buf_kv = mx.concatenate(
                [self.buf_kv, mx.zeros((B2, self.ratio, D1), dtype=self.buf_kv.dtype)],
                axis=0,
            )
            self.buf_gate = mx.concatenate(
                [
                    self.buf_gate,
                    mx.zeros((B2, self.ratio, D2), dtype=self.buf_gate.dtype),
                ],
                axis=0,
            )

        # Merge the pooled buffers
        if self.pooled is None and other.pooled is None:
            pass
        else:
            B1 = len(self.remainder)
            B2 = len(other.remainder)
            P1 = 0 if self.pooled is None else self.pooled.shape[1]
            P2 = 0 if other.pooled is None else other.pooled.shape[1]
            max_P = max(P1, P2)

            if max_P > 0:
                if self.pooled is not None:
                    D = self.pooled.shape[2]
                else:
                    D = other.pooled.shape[2]
                dt = (self.pooled if self.pooled is not None else other.pooled).dtype

                def pad_pool(pooled, B, P):
                    if pooled is None:
                        return mx.zeros((B, max_P, D), dtype=dt)
                    if P < max_P:
                        pad = mx.zeros((pooled.shape[0], max_P - P, D), dtype=dt)
                        return mx.concatenate([pooled, pad], axis=1)
                    return pooled

                self.pooled = mx.concatenate(
                    [pad_pool(self.pooled, B1, P1), pad_pool(other.pooled, B2, P2)],
                    axis=0,
                )

        self.remainder = self.remainder + other.remainder
        self._pool_lengths = self._pool_lengths + other._pool_lengths
        self._lengths = self._lengths + other._lengths
        self._processed = self._processed + other._processed

        # ---- overlap-carry structs: a newly admitted stream has no carry
        # yet, so grow the valid/window-width lists with defaults and extend
        # the (B, 1, ratio, half_dim) carry tensors with zero/-inf
        # placeholder rows for the new streams (fetch_overlap_carry masks
        # them out via _overlap_carry_valid). Rows of streams already in
        # flight are preserved unchanged. If self never stored a carry, the
        # tensor stays None — fetch_overlap_carry already returns the
        # placeholder for that case, and store_overlap_carry reinitializes
        # it at the full grown width on the first produced window.
        num_new = len(other.remainder)
        self._overlap_carry_valid = (
            self._overlap_carry_valid + [False] * num_new
        )
        self._overlap_windows_this_call = (
            self._overlap_windows_this_call + [0] * num_new
        )
        if self._overlap_kv_carry is not None:
            ratio = self._overlap_kv_carry.shape[2]
            half_dim = self._overlap_kv_carry.shape[3]
            dtype = self._overlap_kv_carry.dtype
            kv_pad = mx.zeros((num_new, 1, ratio, half_dim), dtype=dtype)
            gate_pad = mx.full((num_new, 1, ratio, half_dim), -mx.inf, dtype=dtype)
            self._overlap_kv_carry = mx.concatenate(
                [self._overlap_kv_carry, kv_pad], axis=0
            )
            self._overlap_gate_carry = mx.concatenate(
                [self._overlap_gate_carry, gate_pad], axis=0
            )

    def extract(self, idx):
        self.commit_pending()  # see filter()
        cache = PoolingCache(self.ratio)
        pl = self._pool_lengths[idx]
        r = self.remainder[idx]

        if self.pooled is not None and pl > 0:
            cache.pooled = mx.contiguous(self.pooled[idx : idx + 1, :pl])

        if self.buf_kv is not None and r > 0:
            cache.buf_kv = mx.contiguous(self.buf_kv[idx : idx + 1])
            cache.buf_gate = mx.contiguous(self.buf_gate[idx : idx + 1])
            cache.remainder = r

        return cache

    @classmethod
    def merge(cls, caches):
        """Merge a list of PoolingCache instances into a BatchPoolingCache."""
        B = len(caches)
        if not all(c.ratio == caches[0].ratio for c in caches):
            raise ValueError(
                "BatchPoolingCache can only merge caches with the same ratio"
            )
        ratio = caches[0].ratio
        for c in caches:
            if hasattr(c, "commit_pending"):
                c.commit_pending()  # see filter()
        batch_cache = cls(ratio, [0] * B)

        # Check if all caches are empty
        if all(c.empty() for c in caches):
            return batch_cache

        # Merge pooled buffers
        pool_sizes = [c.size() for c in caches]
        max_pool = max(pool_sizes)
        if max_pool > 0:
            D = next(c.pooled.shape[2] for c in caches if c.pooled is not None)
            dt = next(c.pooled.dtype for c in caches if c.pooled is not None)
            pooled = mx.zeros((B, max_pool, D), dtype=dt)
            for i, c in enumerate(caches):
                if c.pooled is not None:
                    ps = c.pooled.shape[1]
                    pooled[i, :ps] = c.pooled[0]
            batch_cache.pooled = pooled

        batch_cache._pool_lengths = pool_sizes
        batch_cache.remainder = [c.remainder for c in caches]
        batch_cache._processed = [
            c.remainder + ps * ratio for c, ps in zip(caches, pool_sizes)
        ]

        # Merge remainder buffers
        has_buf = any(c.buf_kv is not None for c in caches)
        if has_buf:
            D1 = next(c.buf_kv.shape[2] for c in caches if c.buf_kv is not None)
            D2 = next(c.buf_gate.shape[2] for c in caches if c.buf_gate is not None)
            dt = next(c.buf_kv.dtype for c in caches if c.buf_kv is not None)
            buf_kv = mx.zeros((B, ratio, D1), dtype=dt)
            buf_gate = mx.zeros((B, ratio, D2), dtype=dt)
            for i, c in enumerate(caches):
                if c.buf_kv is not None and c.remainder > 0:
                    buf_kv[i, : c.remainder] = c.buf_kv[0, : c.remainder]
                    buf_gate[i, : c.remainder] = c.buf_gate[0, : c.remainder]
            batch_cache.buf_kv = buf_kv
            batch_cache.buf_gate = buf_gate

        return batch_cache


def dynamic_roll(x, shifts, axis):
    n = x.shape[axis]
    expand_shifts = (...,) + (None,) * (x.ndim - axis)
    expand_indices = expand_shifts[:-1]
    idx = (mx.arange(n)[expand_indices] - shifts[expand_shifts]) % n
    rolled = mx.take_along_axis(x, idx, axis=axis)
    return rolled


class BatchKVCache(_BaseCache):
    step = 256

    def __init__(self, left_padding: List[int]):
        """
        The BatchKV cache expects inputs to be left-padded.

        E.g. the following prompts:

            [1, 3, 5]
            [7]
            [2, 6, 8, 9]

        Should be padded like so:

            [0, 1, 3, 5]
            [0, 0, 0, 7]
            [2, 6, 8, 9]

        And ``left_padding`` specifies the amount of padding for each.
        In this case, ``left_padding = [1, 3, 0]``.
        """
        self.keys = None
        self.values = None
        self.left_padding = mx.array(left_padding)
        self.offset = mx.array([-l for l in left_padding])
        self._idx = 0

        self._right_padding = None

    def update_and_fetch(self, keys, values):
        prev = self._idx
        if self.keys is None or (prev + keys.shape[2]) > self.keys.shape[2]:
            B, n_kv_heads, _, k_head_dim = keys.shape
            v_head_dim = values.shape[3]
            n_steps = (self.step + keys.shape[2] - 1) // self.step
            k_shape = (B, n_kv_heads, n_steps * self.step, k_head_dim)
            v_shape = (B, n_kv_heads, n_steps * self.step, v_head_dim)
            new_k = mx.zeros(k_shape, keys.dtype)
            new_v = mx.zeros(v_shape, values.dtype)
            if self.keys is not None:
                if prev % self.step != 0:
                    self.keys = self.keys[..., :prev, :]
                    self.values = self.values[..., :prev, :]
                self.keys = mx.concatenate([self.keys, new_k], axis=2)
                self.values = mx.concatenate([self.values, new_v], axis=2)
            else:
                self.keys, self.values = new_k, new_v

        self.offset = self.offset + keys.shape[2]
        self._idx += keys.shape[2]
        self.keys[..., prev : self._idx, :] = keys
        self.values[..., prev : self._idx, :] = values
        return self.keys_and_values()

    def keys_and_values(self):
        return self.keys[..., : self._idx, :], self.values[..., : self._idx, :]

    def prepare(self, *, left_padding=None, lengths=None, right_padding=None):
        if left_padding is not None:
            if self.keys is not None:
                raise ValueError(
                    "Left padding can only be added to an empty BatchKVCache"
                )
            left_padding = mx.array(left_padding)
            self.left_padding += left_padding
            self.offset = self.offset - left_padding

        if right_padding is not None and max(right_padding) > 0:
            self._right_padding = mx.array(right_padding)

    def finalize(self):
        if self._right_padding is not None:
            padding = self._right_padding
            self.keys = dynamic_roll(self.keys, padding[:, None], axis=2)
            self.values = dynamic_roll(self.values, padding[:, None], axis=2)
            self.offset = self.offset - padding
            self.left_padding += padding
            self._right_padding = None

    @property
    def state(self):
        return self.keys, self.values, self.offset, self.left_padding, self._idx

    @state.setter
    def state(self, v):
        self.keys, self.values, self.offset, self.left_padding, self._idx = v

    def is_trimmable(self):
        return True

    def trim(self, n):
        n = min(self._idx, n)
        self._idx -= n
        self.offset = self.offset - n
        return n

    def make_mask(self, N: int, return_array: bool = False, **kwargs):
        return create_causal_mask(
            N, offset=self._idx, left_padding=self.left_padding, **kwargs
        )

    def filter(self, batch_indices):
        """
        In-place filter to keep just the given indices in the cache.
        """
        if self.keys is not None:
            self.keys = self.keys[batch_indices]
            self.values = self.values[batch_indices]
        self.offset = self.offset[batch_indices]
        self.left_padding = self.left_padding[batch_indices]

        # Shift left to reduce padding
        min_left_pad = min(self.left_padding.tolist())
        if min_left_pad > 0:
            if self.keys is not None:
                self.keys = self.keys[..., min_left_pad:, :]
                self.values = self.values[..., min_left_pad:, :]
            self._idx -= min_left_pad
            self.left_padding -= min_left_pad

    def extend(self, other):
        """
        In-place extend this cache with the other cache.
        """
        if self.keys is None and other.keys is None:
            self.left_padding = mx.concatenate([self.left_padding, other.left_padding])
            self.offset = mx.concatenate([self.offset, other.offset])
            return

        max_idx = max(self._idx, other._idx)
        L1 = L2 = 0
        if self.keys is not None:
            B, H, L1, D = self.keys.shape
            M = self.values.shape[3]
        if other.keys is not None:
            B, H, L2, D = other.keys.shape
            M = other.values.shape[3]
        max_size = max(L1, L2)
        dtype = (self.keys if self.keys is not None else other.keys).dtype

        # Pad the keys and values so they are right-justified
        # with the index and the same size
        def pad(c):
            k, v = c.keys, c.values
            if k is None:
                Bc = c.offset.shape[0]
                k = mx.zeros((Bc, H, 0, D), dtype=dtype)
                v = mx.zeros((Bc, H, 0, M), dtype=dtype)
            left = max_idx - c._idx
            right = max_size - k.shape[2] - left
            if right < 0:
                k = k[..., :right, :]
                v = v[..., :right, :]
                right = 0
            if left != 0 or right != 0:
                pad = [(0, 0), (0, 0), (left, right), (0, 0)]
                k = mx.pad(k, pad)
                v = mx.pad(v, pad)
            left_padding = c.left_padding + left
            return k, v, c.offset, left_padding

        self.keys, self.values, self.offset, self.left_padding = map(
            mx.concatenate, zip(*(pad(self), pad(other)))
        )
        self._idx = max_idx

    def extract(self, idx):
        # BatchKVCache (non-rotating) extract: return a plain KVCache.
        # The OPT-12 RotatingKVCache return belongs on BatchRotatingKVCache
        # (which has max_size); BatchKVCache has no max_size, so
        # RotatingKVCache(self.max_size) here crashes with AttributeError.
        # Qwen3.6's vanilla decode path uses BatchKVCache (not the rotating
        # variant) and hit this crash at warmup. Keep the plain-KVCache
        # return — correct for the non-rotating batched cache.
        cache = KVCache()
        mx.eval(self.left_padding)
        padding = self.left_padding.tolist()[idx]
        cache.keys = mx.contiguous(self.keys[idx : idx + 1, :, padding : self._idx])
        cache.values = mx.contiguous(self.values[idx : idx + 1, :, padding : self._idx])
        cache.offset = cache.keys.shape[2]
        return cache
        return cache

    @classmethod
    def merge(cls, caches):
        lengths = [c.size() for c in caches]
        max_length = max(lengths)

        # No cache has content so make an empty one
        if max_length == 0:
            return BatchKVCache([0] * len(caches))

        padding = [max_length - l for l in lengths]
        B = len(caches)
        H = max(c.keys.shape[1] for c in caches if c.keys is not None)
        Dk = max(c.keys.shape[3] for c in caches if c.keys is not None)
        Dv = max(c.values.shape[3] for c in caches if c.values is not None)
        dt = next(iter(c.keys.dtype for c in caches if c.keys is not None))

        keys = mx.zeros((B, H, max_length, Dk), dtype=dt)
        values = mx.zeros((B, H, max_length, Dv), dtype=dt)
        for i, (p, c) in enumerate(zip(padding, caches)):
            if c.keys is None:
                continue
            keys[i : i + 1, :, p : p + c.offset] = c.keys[..., : c.offset, :]
            values[i : i + 1, :, p : p + c.offset] = c.values[..., : c.offset, :]

        cache = cls(padding)
        cache.keys = keys
        cache.values = values
        # OPT-12 fix (2026-06-24): set per-stream absolute offsets, not
        # max_length. The original `cache.offset += keys.shape[2]` set
        # offset = max_length (=128 for ring buffer), but the real
        # per-stream offsets are the original c.offset values (e.g., 97957).
        # Using max_length as offset gives wrong RoPE positions at decode
        # → garbage output. Fix: set offset to the original per-stream
        # absolute offsets.
        cache.offset = mx.array([c.offset for c in caches])
        cache._idx = keys.shape[2]

        return cache

    def size(self):
        return self._idx

    def empty(self):
        return self.keys is None

    @property
    def nbytes(self):
        if self.keys is None:
            return 0
        return self.keys.nbytes + self.values.nbytes


class BatchRotatingKVCache(_BaseCache):
    step = 256

    def __init__(self, max_size, left_padding: List[int]):
        self.keys = None
        self.values = None

        self.left_padding = mx.array(left_padding)
        self.offset = mx.array([-l for l in left_padding])

        self.max_size = max_size
        self._idx = 0
        self._offset = 0
        self.rotated = False

        # Lengths for right_padded inputs to make sure that padding tokens do
        # not evict valid tokens.
        self._lengths = None

    def _trim(self, trim_size, v, append=None):
        if trim_size > 0:
            v = v[..., trim_size:, :]
        if append is not None:
            return mx.concatenate([v, append], axis=2)
        return v

    def _temporal_order(self):
        """
        Rearrange the cache into temporal order.
        """
        if self.rotated:
            self.keys = mx.roll(self.keys, -self._idx, axis=2)
            self.values = mx.roll(self.values, -self._idx, axis=2)
            self._idx = self.keys.shape[2]
            self.rotated = False

    def _update_concat(self, keys, values):
        if self.keys is None:
            self.keys = keys
            self.values = values
        else:
            # Put the keys/values in temporal order to
            # preserve context
            self._temporal_order()

            # Slice off the end if needed
            if self.keys.shape[2] > self._idx:
                self.keys = self.keys[..., : self._idx, :]
                self.values = self.values[..., : self._idx, :]

            # Roll right sequences that are padded to make sure that we don't
            # trim valid cache entries
            if self._lengths is not None:
                roll = mx.maximum(0, self.offset - self._lengths)
                self.keys = dynamic_roll(self.keys, roll[:, None], axis=2)
                self.values = dynamic_roll(self.values, roll[:, None], axis=2)
                self.left_padding += roll
                self.offset = self.offset - roll

            # The largest size is self.max_size + S - 1 to ensure
            # every token gets at least self.max_size context
            trim_size = self._idx - self.max_size + 1
            if trim_size > 0:
                self.left_padding -= trim_size
            self.keys = self._trim(trim_size, self.keys, keys)
            self.values = self._trim(trim_size, self.values, values)
        self.offset = self.offset + keys.shape[2]
        self._offset += keys.shape[2]
        self._idx = self.keys.shape[2]

        # Make sure left_padding and offset are evaluated
        self.keys = mx.depends(self.keys, (self.left_padding, self.offset))

        return self.keys, self.values

    def _update_in_place(self, keys, values):
        if self._lengths is not None:
            raise RuntimeError(
                "finalize() should be called before deocoding with BatchRotatingKVCache"
            )

        # May not have hit the max size yet, so potentially
        # keep growing the cache
        B, n_kv_heads, S, k_head_dim = keys.shape
        prev = self._offset
        if self.keys is None or (
            prev >= self.keys.shape[2] and self.keys.shape[2] < self.max_size
        ):
            v_head_dim = values.shape[3]
            new_size = min(self.step, self.max_size - prev)
            k_shape = (B, n_kv_heads, new_size, k_head_dim)
            v_shape = (B, n_kv_heads, new_size, v_head_dim)
            new_k = mx.zeros(k_shape, keys.dtype)
            new_v = mx.zeros(v_shape, values.dtype)
            if self.keys is not None:
                self.keys = mx.concatenate([self.keys, new_k], axis=2)
                self.values = mx.concatenate([self.values, new_v], axis=2)
            else:
                self.keys, self.values = new_k, new_v
            self._idx = prev

        # Trim if needed
        trim_size = self.keys.shape[2] - self.max_size
        if trim_size > 0:
            self.keys = self._trim(trim_size, self.keys)
            self.values = self._trim(trim_size, self.values)
            self._idx = self.max_size
            self.left_padding -= trim_size

        # Rotate
        if self._idx == self.max_size:
            self.rotated = True
            self._idx = 0
        if self.rotated:
            self.left_padding -= S

        # Assign
        self.keys[..., self._idx : self._idx + S, :] = keys
        self.values[..., self._idx : self._idx + S, :] = values
        self._offset += S
        self.offset = self.offset + S
        self._idx += S

        # Make sure left_padding and offset are evaluated
        self.keys = mx.depends(self.keys, (self.left_padding, self.offset))

        return self.keys_and_values()

    def update_and_fetch(self, keys, values):
        if self._spec_stash_armed:
            self._spec_pushed.append((keys, values))
        if keys.shape[2] == 1:
            return self._update_in_place(keys, values)
        return self._update_concat(keys, values)

    def keys_and_values(self):
        if self._offset < self.keys.shape[2]:
            return (
                self.keys[..., : self._offset, :],
                self.values[..., : self._offset, :],
            )
        else:
            return self.keys, self.values

    # Cache-level speculative rollback — see RotatingKVCache for rationale.
    # The batch ring's per-row re-push goes through ITS _update_in_place
    # (per-stream offset/left_padding arrays), matching the batched decode
    # hot path bitwise.
    _spec_stash_armed = False
    _spec_pushed: Optional[list] = None

    def arm_spec_stash(self):
        self._spec_pushed = []
        self._spec_stash_armed = True

    def disarm_spec_stash(self):
        self._spec_stash_armed = False

    def spec_pushed_rows(self):
        if not self._spec_pushed:
            return 0
        return sum(k.shape[2] for k, _ in self._spec_pushed)

    def rollback_spec_write(self, snap, keep):
        self.restore_spec_state(snap)
        pushed = 0
        for k, v in self._spec_pushed or []:
            for s in range(k.shape[2]):
                if pushed == keep:
                    break
                self._update_in_place(k[:, :, s : s + 1, :], v[:, :, s : s + 1, :])
                pushed += 1
        self._spec_pushed = None

    def prepare(self, *, left_padding=None, lengths=None, right_padding=None):
        if left_padding is not None:
            if self.keys is not None:
                raise ValueError(
                    "Left padding can only be added to an empty BatchRotatingKVCache"
                )
            left_padding = mx.array(left_padding)
            self.left_padding += left_padding
            self.offset = self.offset - left_padding

        if right_padding is not None and max(right_padding) > 0:
            self._lengths = mx.array(lengths) + self.offset

    def finalize(self):
        if self._lengths is not None:
            roll = mx.maximum(0, self.offset - self._lengths)
            self.keys = dynamic_roll(self.keys, roll[:, None], axis=2)
            self.values = dynamic_roll(self.values, roll[:, None], axis=2)
            self.left_padding += roll
            self.offset = self.offset - roll
            self._lengths = None

    @property
    def state(self):
        return (
            self.keys,
            self.values,
            self.offset,
            self.left_padding,
            self.max_size,
            self._offset,
            self._idx,
            self.rotated,
        )

    @state.setter
    def state(self, v):
        (
            self.keys,
            self.values,
            self.offset,
            self.left_padding,
            self.max_size,
            self._offset,
            self._idx,
            self.rotated,
        ) = v

    def is_trimmable(self):
        return self._offset < self.max_size

    def trim(self, n):
        n = min(self._offset, n)
        self._offset -= n
        self._idx -= n
        self.offset = self.offset - n
        return n

    def to_quantized(self, group_size: int = 64, bits: int = 4) -> QuantizedKVCache:
        raise NotImplementedError("BatchRotatingKVCache Quantization NYI")

    def save_spec_state(self):
        """Materialized snapshot of the full ring for speculative rollback.

        See RotatingKVCache.save_spec_state (mx ``__setitem__`` is aliased —
        keys/values must be COPIED). The batch ring additionally carries
        per-stream ``offset``/``left_padding`` arrays (rebound by their
        ``+=``/``-=`` updates, so references suffice) and the ``rotated``
        flag. ``trim()`` alone is NOT rollback-safe on a rotated ring: it
        neither restores the overwritten oldest rows nor re-increments
        ``left_padding``, and ``_idx`` can wrap-underflow.
        """
        return (
            None if self.keys is None else mx.array(self.keys),
            None if self.values is None else mx.array(self.values),
            # offset/left_padding are mx arrays mutated via +=/-=, which mx
            # applies IN PLACE (aliased) — copy them too.
            mx.array(self.offset),
            mx.array(self.left_padding),
            self._offset,
            self._idx,
            self.rotated,
        )

    def restore_spec_state(self, snap):
        (
            self.keys,
            self.values,
            self.offset,
            self.left_padding,
            self._offset,
            self._idx,
            self.rotated,
        ) = snap

    def make_mask(
        self, N: int, window_size: Optional[int] = None, return_array: bool = False
    ):
        left_padding = self.left_padding
        window_size = window_size or self.max_size
        offset = min(self.max_size - 1, self._offset)
        rinds = mx.arange(offset + N)
        linds = mx.arange(offset, offset + N) if offset else rinds
        linds = linds[:, None]
        rinds = rinds[None]
        mask = linds >= rinds
        mask &= linds < rinds + window_size
        if (trim_size := self._idx - self.max_size + int(N > 1)) > 0:
            left_padding = left_padding - trim_size

        rotated = N == 1 and (self.rotated or self._idx >= self.max_size)
        if rotated:
            left_padding = left_padding - 1

        mask = mask & (rinds >= mx.expand_dims(left_padding, (1, 2, 3)))

        if rotated:
            idx = self._idx
            if idx >= self.max_size:
                idx = 0
            mask = mx.roll(mask, shift=idx + 1, axis=-1)

        return mask

    def filter(self, batch_indices):
        """
        In-place filter to keep just the given indices in the cache.
        """
        if self.keys is not None:
            self.keys = self.keys[batch_indices]
            self.values = self.values[batch_indices]
        self.offset = self.offset[batch_indices]
        self.left_padding = self.left_padding[batch_indices]

    def extend(self, other):
        """
        In-place extend this cache with the other cache.
        """
        if self.keys is None and other.keys is None:
            self.left_padding = mx.concatenate([self.left_padding, other.left_padding])
            self.offset = mx.concatenate([self.offset, other.offset])
            return

        if (self.rotated != other.rotated) or self._idx != other._idx:
            self._temporal_order()
            other._temporal_order()

        max_idx = max(self._idx, other._idx)
        L1 = L2 = 0
        if self.keys is not None:
            B, H, L1, D = self.keys.shape
            M = self.values.shape[3]
        if other.keys is not None:
            B, H, L2, D = other.keys.shape
            M = other.values.shape[3]
        max_size = max(L1, L2)
        dtype = (self.keys if self.keys is not None else other.keys).dtype

        def pad(c):
            left = max_idx - c._idx
            k, v = c.keys, c.values
            if k is None:
                Bc = c.offset.shape[0]
                k = mx.zeros((Bc, H, 0, D), dtype=dtype)
                v = mx.zeros((Bc, H, 0, M), dtype=dtype)
            right = max_size - k.shape[2] - left
            if right < 0:
                k = k[..., :right, :]
                v = v[..., :right, :]
                right = 0
            if left != 0 or right != 0:
                pad = [(0, 0), (0, 0), (left, right), (0, 0)]
                k = mx.pad(k, pad)
                v = mx.pad(v, pad)
            left_padding = c.left_padding + left
            return k, v, c.offset, left_padding

        self.keys, self.values, self.offset, self.left_padding = map(
            mx.concatenate, zip(*(pad(self), pad(other)))
        )
        self._idx = max_idx
        self._offset = max(self._offset, other._offset)

    def extract(self, idx):
        mx.eval(self.left_padding, self.offset)
        cache = RotatingKVCache(self.max_size)
        padding = max(0, self.left_padding.tolist()[idx])
        offset = self.offset.tolist()[idx]
        cache.keys = self.keys[idx : idx + 1]
        cache.values = self.values[idx : idx + 1]
        cache._idx = self._idx
        if self.rotated:
            cache.keys = mx.roll(cache.keys, -self._idx, axis=2)
            cache.values = mx.roll(cache.values, -self._idx, axis=2)
            cache._idx = self.max_size
        cache.keys = mx.contiguous(cache.keys[:, :, padding : cache._idx])
        cache.values = mx.contiguous(cache.values[:, :, padding : cache._idx])
        cache.offset = offset
        cache._idx = cache.keys.shape[2]
        return cache

    @classmethod
    def merge(cls, caches):
        if not all(c.max_size == caches[0].max_size for c in caches):
            raise ValueError(
                "BatchRotatingKVCache can only merge caches with the same maximum size"
            )

        offsets = [c.offset for c in caches]
        lengths = [c.size() for c in caches]
        max_length = max(lengths)

        # No cache has content so make an empty one
        if max_length == 0:
            return cls(caches[0].max_size, [0] * len(caches))

        padding = [max_length - l for l in lengths]
        B = len(caches)
        H = max(c.keys.shape[1] for c in caches if c.keys is not None)
        Dk = max(c.keys.shape[3] for c in caches if c.keys is not None)
        Dv = max(c.values.shape[3] for c in caches if c.values is not None)
        dt = next(iter(c.keys.dtype for c in caches if c.keys is not None))

        keys = mx.zeros((B, H, max_length, Dk), dtype=dt)
        values = mx.zeros((B, H, max_length, Dv), dtype=dt)
        for i, (p, l, c) in enumerate(zip(padding, lengths, caches)):
            if c.keys is None or l == 0:
                # Empty stream: destination slice [p : p + 0] is zero-width and
                # the pre-zeroed buffer already holds the correct padding. Must
                # skip explicitly — the RHS [..., -l:, :] degenerates to
                # [..., 0:, :] when l == 0 (Python -0 == 0), grabbing the ENTIRE
                # rotating buffer and triggering a broadcast error against the
                # zero-width destination.
                continue
            # Defense-in-depth: a cache may report size() (logical length) >
            # the rows physically present in its buffer (e.g. a malformed
            # extract returning fewer rows than offset implies). Copying the
            # logical `l` then broadcasts a short RHS into a long slot and
            # crashes the whole runner ("[broadcast_shapes] ... cannot be
            # broadcast"). Bound the copy to the rows actually available and
            # keep them right-aligned (most-recent at the tail). For a well-
            # formed cache (phys_rows >= l) this is byte-identical to the
            # plain `[..., -l:, :]` copy. (2026-06-15)
            tk = c._temporal_order(c.keys)
            tv = c._temporal_order(c.values)
            l_eff = min(l, tk.shape[2])
            if l_eff <= 0:
                continue
            end = p + l
            keys[i : i + 1, :, end - l_eff : end] = tk[..., -l_eff:, :]
            values[i : i + 1, :, end - l_eff : end] = tv[..., -l_eff:, :]

        cache = cls(caches[0].max_size, padding)
        cache.keys = keys
        cache.values = values
        cache.offset = mx.array(offsets)
        cache._idx = keys.shape[2]
        cache._offset = keys.shape[2]

        return cache

    def size(self):
        return min(self._offset, self.max_size)

    def empty(self):
        return self.keys is None

    @property
    def nbytes(self):
        if self.keys is None:
            return 0
        return self.keys.nbytes + self.values.nbytes


class PerStreamBatchRotatingKVCache(BatchRotatingKVCache):
    """:class:`BatchRotatingKVCache` with per-stream physical writes
    and per-stream attention masking.

    Built for speculative-decode at BS>1 where streams accept differing
    numbers of draft tokens per cycle. The base class's L=1 vs L>1
    dispatch creates inconsistency: ``_update_in_place`` returns up to
    ``self._offset`` while ``_update_concat`` rotates and returns up
    to ``max_size + S - 1``. Overriding only one leaves the other
    path uniform-write and shape-mismatched against per-stream masks.

    Solution: override ``update_and_fetch`` directly to route both
    paths through one unified per-stream physical-write logic. Each
    batch entry b writes its new KV at physical position
    ``self.offset[b]`` (its own per-stream offset). Different streams
    write to different physical positions in the same (B, n_heads,
    max, head_dim) tensor on the same call. Each stream's content
    stays contiguous in axis-2 from 0 to ``self.offset[b]`` because
    subsequent per-stream writes naturally overwrite cycle-N's
    rejected-draft positions at cycle-N+1.

    ``make_mask`` returns shape ``(B, 1, N, self._offset + N)``
    matching ``update_and_fetch``'s returned key tensor. The
    ``window_size`` parameter still gates attention via mask boolean
    values (no shape change). Per-stream right-padding from
    ``self._offset - self.offset[b]`` masks each stream's tail.

    ``trim_per_stream(n_per_stream)`` rolls back ``self.offset`` per
    stream without touching the physical buffer max.

    Limitations:

    * Buffer grows linearly (no rotation). For typical generation
      lengths (≤thousands of tokens), buffer stays under hundreds of
      MB. Real rotation support is a multi-day refactor and not
      strictly needed at user-typical lengths.
    * ``finalize()`` / ``_lengths`` flow used during prompt processing
      isn't re-implemented; convert to this class only AFTER prefill.
    """

    # Extra physical ring slots beyond max_size. Must be >= the largest
    # speculative verify length S (gamma+1). 8 covers gamma up to 7. The
    # wide ring lets an L>1 verify's query rows each see a full max_size
    # window without a new token clobbering a still-needed committed key.
    _RING_SLACK: int = 8

    def _bootstrap_per_stream_ring(self) -> None:
        """Convert inherited base-``BatchRotatingKVCache`` ring state into
        this class's linear-compacted per-stream model.

        Called once, immediately after the class-pointer swap (see
        ``_upgrade_cache_to_per_stream``). The base class stores at most
        ``max_size`` keys in a physical ring; after a long prefill that ring
        is FULL and its logical ``offset`` (e.g. 52569) is far larger than
        the physical buffer width (``max_size``, e.g. 128).

        The per-stream code treats the buffer as linear: stream b writes at
        physical index ``offset[b]`` and reads ``[0, offset[b])``. If we keep
        the inherited absolute ``offset`` (52569) against a 128-wide buffer,
        the first write scatters at index 52569 — far outside the real data
        — and the mask uses the wrong slot↔position mapping, scrambling all
        prefilled context (the c>=2 100K BOS-spam bug).

        Conversion (caller has already run ``_temporal_order`` so the buffer
        is un-rotated, oldest-first):

          * ``valid = min(_offset, max_size)`` — number of real tokens the
            ring actually holds (the sliding window).
          * Slice the buffer down to exactly those ``valid`` tokens.
          * Rebase every stream's logical ``offset`` to ``valid`` (all
            streams are uniform at swap time — no divergence has happened
            yet) and zero ``left_padding``. Mask positions are relative, so
            rebasing preserves correct windowed attention.

        After this, the linear-write + per-stream-mask + ``trim_per_stream``
        compaction model is internally consistent and bounded (compaction
        keeps the buffer near ``2*max_size`` thereafter).
        """
        max_size = self.max_size
        ring_width = max_size + self._RING_SLACK
        # Per-stream LOGICAL absolute positions (true token counts, e.g.
        # 138696 after a long prefill), NOT the ring write cursor
        # self._offset (which caps at ~max_size). Reading self._offset here
        # was the c>=2 high-context MTP degeneration root cause (position
        # mismatch vs the unrebased BatchPoolingCache). Streams are NOT
        # uniform at swap time when the swap follows a decode-time join
        # (veteran at 264, newcomer at 74): collapsing to offset[0] stamped
        # the veteran's position onto the newcomer — the 2026-07-02 c>=2
        # join corruption. Keep the full per-stream vector.
        if hasattr(self.offset, "shape"):
            offs = [int(o) for o in self.offset.tolist()]
        else:
            offs = [int(self.offset)]
        B = len(offs)
        if self.keys is not None:
            B = self.keys.shape[0]
            if len(offs) != B:
                offs = (offs * B)[:B]
            Hk = self.keys.shape[1]
            width = self.keys.shape[2]
            Dk = self.keys.shape[3]
            Dv = self.values.shape[3]
            # Real (written) rows of the base buffer are [0:real_w) in
            # temporal order (caller ran _temporal_order when rotated, which
            # sets _idx = width). The buffer can be WIDER than the written
            # region: _update_in_place grows it in `step`-sized zero chunks,
            # so at low context rows [_idx:width) are zeros. Slicing the
            # newest tokens from the END of the full buffer read that zero
            # tail and wiped the entire prompt KV (the 2026-07-02 low-context
            # c>=2 corruption: every rendezvous-batched pair went to
            # deterministic gibberish at token 3).
            real_w = int(self._idx) if 0 < int(self._idx) <= width else width
            # Base-class invariant: stream b's newest row is real_w-1 holding
            # logical position offs[b]-1, i.e. rows [real_w-v : real_w) hold
            # positions [offs[b]-v : offs[b]) — never left-padding rows,
            # since v <= offs[b].
            ring_k = mx.zeros((B, Hk, ring_width, Dk), dtype=self.keys.dtype)
            ring_v = mx.zeros((B, Hk, ring_width, Dv), dtype=self.values.dtype)
            for b in range(B):
                valid_b = min(offs[b], max_size, real_w)
                if valid_b <= 0:
                    continue
                src_k = self.keys[b : b + 1, :, real_w - valid_b : real_w, :]
                src_v = self.values[b : b + 1, :, real_w - valid_b : real_w, :]
                # Temporal token j (0..valid_b-1) → logical pos
                # (offs[b]-valid_b+j) → physical slot (pos % ring_width).
                positions = mx.arange(offs[b] - valid_b, offs[b], dtype=mx.int32)
                slots = positions % ring_width
                idx_k = mx.broadcast_to(
                    slots[None, None, :, None], (1, Hk, valid_b, Dk)
                )
                idx_v = mx.broadcast_to(
                    slots[None, None, :, None], (1, Hk, valid_b, Dv)
                )
                ring_k[b : b + 1] = mx.put_along_axis(
                    ring_k[b : b + 1], idx_k, src_k, axis=2
                )
                ring_v[b : b + 1] = mx.put_along_axis(
                    ring_v[b : b + 1], idx_v, src_v, axis=2
                )
            self.keys = ring_k
            self.values = ring_v
        # Keep absolute per-stream offsets — RoPE (LocalAttention reads
        # cache.offset) needs the true position, NOT a rebased small value.
        # left_padding is zeroed because the per-stream modular ring layout
        # has no padding: each stream's rows live at its own pos % ring_width.
        self.offset = mx.array(offs, dtype=mx.int32)
        self.left_padding = mx.zeros((B,), dtype=mx.int32)
        abs_max = max(offs) if offs else 0
        self._idx = abs_max % ring_width  # ring write head
        self._offset = abs_max
        self._per_stream_max = abs_max
        self._offsets_py = list(offs)
        self.rotated = abs_max >= max_size

    def update_and_fetch(self, keys: mx.array, values: mx.array):
        """Unified per-stream physical write. Same code handles L=1
        decode and L>1 verify — replaces base class's
        ``_update_in_place`` / ``_update_concat`` dispatch.

        Hot path: avoids any ``.item()`` sync when streams haven't
        diverged. Uses a cached Python-int ``_per_stream_max`` that's
        updated lazily — only ``trim_per_stream`` (called once per
        spec cycle) syncs to recompute max(offset).
        """
        if self._lengths is not None:
            raise RuntimeError(
                "finalize() should be called before decoding with "
                "PerStreamBatchRotatingKVCache"
            )

        B, n_kv_heads, S, k_head_dim = keys.shape
        v_head_dim = values.shape[3]
        max_size = self.max_size

        # Lazy re-init when batch size changes (e.g. when an MTP
        # predictor cache constructed for B=1 sees its first B=2
        # write at c=2 entry). The fresh buffer is a full max_size ring.
        if self.left_padding is None or self.left_padding.shape[0] != B:
            self.left_padding = mx.zeros((B,), dtype=mx.int32)
            self.offset = mx.zeros((B,), dtype=mx.int32)
            self.keys = None
            self.values = None
            self._idx = 0
            self._offset = 0
            self._per_stream_max = 0  # cached max(self.offset) as Python int
            self._offsets_py = [0] * B  # parallel Python-int per-stream offsets

        if not hasattr(self, "_per_stream_max"):
            self._per_stream_max = int(self._offset)
        if not hasattr(self, "_offsets_py"):
            self._offsets_py = [self._per_stream_max] * B

        # WIDE RING buffer. Physical width = max_size + RING_SLACK (a small
        # fixed slack >= the largest verify S, default 8). All writes — both
        # L==1 decode and L>1 verify — are MODULAR over the WIDE ring at
        # ``pos % ring_width``. Attention window stays max_size (enforced by
        # make_mask), but the buffer physically retains the last
        # ``max_size + RING_SLACK`` positions so an L=S>1 verify's multiple
        # query rows each see their FULL max_size window without any new
        # token overwriting a committed key still needed by an earlier row
        # (the old max_size-only ring clobbered them → c>=2 needle miss once
        # the ring had rotated). Committed verify tokens persist in the wide
        # ring for future decodes — no appendix, no dual-write, no carry-
        # forward gap.
        ring_width = max_size + self._RING_SLACK
        cur_buf = 0 if self.keys is None else self.keys.shape[2]
        if self.keys is None:
            self.keys = mx.zeros((B, n_kv_heads, ring_width, k_head_dim), keys.dtype)
            self.values = mx.zeros((B, n_kv_heads, ring_width, v_head_dim), values.dtype)
        elif cur_buf != ring_width:
            # Re-shape to the canonical wide-ring width (e.g. after a swap-in
            # bootstrap left a max_size-only buffer).
            if cur_buf < ring_width:
                grow_by = ring_width - cur_buf
                new_k = mx.zeros((B, n_kv_heads, grow_by, k_head_dim), keys.dtype)
                new_v = mx.zeros((B, n_kv_heads, grow_by, v_head_dim), values.dtype)
                self.keys = mx.concatenate([self.keys, new_k], axis=2)
                self.values = mx.concatenate([self.values, new_v], axis=2)
            else:
                self.keys = self.keys[..., :ring_width, :]
                self.values = self.values[..., :ring_width, :]

        offsets_arr = self.offset  # (B,) mx.int32, per-stream logical write base
        pos_offset_axis = mx.arange(S, dtype=offsets_arr.dtype)[None, None, :, None]
        ring_phys = (offsets_arr[:, None, None, None] + pos_offset_axis) % ring_width
        rk_idx = mx.broadcast_to(ring_phys, (B, n_kv_heads, S, k_head_dim))
        rv_idx = mx.broadcast_to(ring_phys, (B, n_kv_heads, S, v_head_dim))
        self.keys = mx.put_along_axis(self.keys, rk_idx, keys, axis=2)
        self.values = mx.put_along_axis(self.values, rv_idx, values, axis=2)

        # All streams advance uniformly by S on a write.
        self.offset = self.offset + S
        self._per_stream_max = self._per_stream_max + S
        self._offset = self._per_stream_max
        self._idx = self._per_stream_max % ring_width
        self._offsets_py = [o + S for o in self._offsets_py]

        self.keys = mx.depends(self.keys, (self.left_padding, self.offset))

        # Return the full buffer; make_mask gates which slots are valid.
        return self.keys, self.values

    def make_mask(
        self,
        N: int,
        window_size: Optional[int] = None,
        return_array: bool = False,
    ):
        """Per-stream sliding-window mask over the fixed-size ring.

        The KV buffer is ``max_size`` wide; physical slot ``s`` holds the
        key whose logical position satisfies ``pos % max_size == s``. For a
        query at logical position ``q = offset[b] + i`` (row ``i`` of this
        forward), slot ``s`` is attendable iff the logical position ``p``
        stored there is BOTH causal (``p <= q``) and inside the sliding
        window (``p > q - window``). We reconstruct each slot's stored
        logical position per stream from its own offset, then apply the
        causal + window predicate. This is the per-stream, ring-correct
        analogue of the base class's roll-based mask.
        """
        window = window_size or self.max_size
        ring_width = self.max_size + self._RING_SLACK
        offset = self.offset  # (B,) absolute per-stream logical write base (pre-write)

        # Mask built BEFORE the per-layer update_and_fetch writes this
        # forward's N new tokens, APPLIED after (SDPA post-write). Reconstruct
        # each slot's POST-write stored logical position: the buffer holds
        # positions [hi-ring_width, hi) where hi = offset+N, slot s holding the
        # unique p in that range with p % ring_width == s. The wide ring
        # (max_size + RING_SLACK) guarantees every committed in-window key for
        # every query row survives — the N new tokens occupy only the extra
        # slack slots, never overwriting a still-needed committed key.
        hi = offset[:, None] + N  # (B,1) exclusive upper bound after the write
        slots = mx.arange(ring_width, dtype=offset.dtype)[None, :]  # (1, ring_width)
        base = hi - ring_width  # (B,1) lowest retained position
        stored_pos = base + ((slots - base) % ring_width)  # (B, ring_width)
        valid_slot = stored_pos >= 0  # slots holding no real token yet

        # Query logical positions: (B, N) = offset[b] + i, i in [0, N).
        qpos = offset[:, None] + mx.arange(N, dtype=offset.dtype)[None, :]  # (B, N)

        q = qpos[:, :, None]  # (B, N, 1)
        p = stored_pos[:, None, :]  # (B, 1, ring_width)
        causal = p <= q
        in_window = p > (q - window)
        mask = causal & in_window & valid_slot[:, None, :]  # (B, N, ring_width)

        # SDPA expects (B, 1, N, ring_width).
        return mask[:, None, :, :]

    def extract(self, idx):
        """Reconstruct stream ``idx`` from the wide modular ring into a
        standalone temporally-ordered :class:`RotatingKVCache`.

        This OVERRIDES :meth:`BatchRotatingKVCache.extract`, which is wrong
        for this subclass: the base method slices the buffer with
        ``self._idx`` (the *ring write head* = ``offset % ring_width``),
        but in the per-stream layout that head is NOT a count of valid
        rows. The base extract therefore returns a buffer with only
        ``offset % ring_width`` physical rows while reporting
        ``size() == min(offset, max_size)`` — an inconsistency that makes a
        downstream :meth:`BatchRotatingKVCache.merge` try to broadcast e.g.
        a 15-row tensor into a 128-row slot and crash the runner
        ("[broadcast_shapes] Shapes (1,1,15,512) and (1,1,128,512) cannot be
        broadcast"). (2026-06-15)

        Correct reconstruction is the inverse of
        :meth:`_bootstrap_per_stream_ring`: physical slot ``s`` holds the
        key whose logical position ``p`` satisfies ``p % ring_width == s``.
        Gather the most-recent ``valid = min(offset_b, max_size)`` positions
        ``[offset_b - valid, offset_b)`` in temporal (oldest-first) order so
        the returned cache has ``phys_rows == size() == valid`` and a true
        absolute ``offset`` (RoPE-correct).
        """
        mx.eval(self.offset)
        offset_b = int(self.offset[idx].item())
        cache = RotatingKVCache(self.max_size)
        valid = min(offset_b, self.max_size)
        keys_arr, values_arr = self.keys, self.values
        if keys_arr is None or values_arr is None or valid <= 0:
            cache.offset = offset_b
            cache._idx = 0
            return cache
        ring_width = self.max_size + self._RING_SLACK
        positions = mx.arange(offset_b - valid, offset_b)
        slots = (positions % ring_width).astype(mx.uint32)
        k = mx.take(keys_arr[idx : idx + 1], slots, axis=2)
        v = mx.take(values_arr[idx : idx + 1], slots, axis=2)
        cache.keys = mx.contiguous(k)
        cache.values = mx.contiguous(v)
        # Buffer is already temporal (oldest-first): set _idx == phys rows so
        # RotatingKVCache._temporal_order is a no-op, and offset stays
        # absolute so size()==valid==phys_rows and RoPE positions are right.
        cache._idx = cache.keys.shape[2]
        cache.offset = offset_b
        return cache

    def trim_per_stream(self, n_per_stream) -> None:
        """Roll back per-stream LOGICAL offsets after a speculative cycle
        rejects drafts. Called once per spec cycle (after verify), not per
        layer/step.

        With the fixed-size RING buffer there is nothing physical to trim:
        the buffer is always ``max_size`` wide and rejected-draft slots are
        simply overwritten by the next write at the same ring position. We
        only decrement each stream's logical ``offset[b]`` (and the Python
        parallel state) so the NEXT forward's RoPE position and ``make_mask``
        window reflect the rolled-back position. The stale physical KV left
        at rejected ring slots is excluded from attention by ``make_mask``
        (its reconstructed ``stored_pos`` falls outside the post-rollback
        causal window) and is overwritten on the next write.

        Accepts a Python int sequence (preferred — zero sync) or an
        ``mx.array`` (``.tolist()`` once).
        """
        if isinstance(n_per_stream, mx.array):
            rollback = n_per_stream.tolist()
            n_per_stream_arr = n_per_stream
        else:
            rollback = list(n_per_stream)
            n_per_stream_arr = mx.array(rollback, dtype=mx.int32)

        # GPU-side per-stream offset rollback (no sync).
        self.offset = mx.maximum(
            mx.zeros_like(self.offset), self.offset - n_per_stream_arr
        )
        # Python parallel state in lockstep.
        new_offsets = [max(0, o - r) for o, r in zip(self._offsets_py, rollback)]
        self._offsets_py = new_offsets
        self._per_stream_max = max(new_offsets)
        self._offset = self._per_stream_max
        self._idx = self._per_stream_max % self.max_size


class TokenBuffer:
    """A simple token buffer that can be efficiently appended to in a similar
    fashion to the KVCache.

    Perhaps these could share some logic in the future.
    """

    step = 256

    def __init__(self, tokens=None):
        tokens = [] if tokens is None else tokens
        self._buffer = mx.array(tokens, dtype=mx.int32)
        self._size = len(tokens)

    def update_and_fetch(self, tokens):
        start = self._size
        end = start + len(tokens)

        new_size = ((end + self.step - 1) // self.step) * self.step
        if new_size > self._buffer.size:
            self._buffer = mx.concatenate(
                [self._buffer, mx.zeros(new_size - self._buffer.size, dtype=mx.int32)]
            )
        self._buffer[start:end] = tokens
        self._size = end

        return self._buffer[:end]

    @property
    def state(self):
        return self._buffer

    @property
    def tokens(self):
        return self._buffer[: self._size]


@dataclass
class PromptTrieResult:
    model: Any
    exact: Optional[List[int]]  # Exact match found
    shorter: Optional[List[int]]  # Longest prefix with a value
    longer: Optional[List[int]]  # Shortest value that extends beyond tokens
    common_prefix: int  # Length of common prefix with any path


class PromptTrie:
    def __init__(self):
        self._trie = {}

    def add(self, model: Any, tokens: List[int], value: Any):
        if model not in self._trie:
            self._trie[model] = {}

        current = self._trie[model]
        for tok in tokens:
            if tok not in current:
                current[tok] = {}
            current = current[tok]
        prev = current.get("__value__", None)
        current["__value__"] = value
        return prev

    def get(self, model: Any, tokens: List[int]):
        current = self._trie[model]
        for tok in tokens:
            current = current[tok]
        return current["__value__"]

    def pop(self, model: Any, tokens: List[int]):
        path = [self._trie[model]]
        for tok in tokens:
            path.append(path[-1][tok])
        value = path[-1].pop("__value__")
        for i in range(len(tokens), 0, -1):
            node = path[i]
            parent = path[i - 1]
            tok = tokens[i - 1]
            if len(node) > 0:
                break
            del parent[tok]
        return value

    def pop_prefixes(self, model: Any, tokens: List[int]):
        values = []
        current = self._trie[model]
        for i, tok in enumerate(tokens):
            if "__value__" in current:
                values.append((i, current.pop("__value__")))
            current = current[tok]
        return values

    def search(self, model: Any, tokens: List[int]) -> PromptTrieResult:
        if model not in self._trie:
            return PromptTrieResult(model, None, None, None, 0)

        current = self._trie[model]

        if not tokens and "__value__" in current:
            return PromptTrieResult(model, [], None, None, 0)

        # Walk the tokens as far as we can
        last_index = -1
        index = 0
        while index < len(tokens) and tokens[index] in current:
            current = current[tokens[index]]
            if "__value__" in current:
                last_index = index
            index += 1

        # Got an exact match
        if last_index == len(tokens) - 1 >= 0:
            return PromptTrieResult(model, tokens, None, None, 0)

        # Check if we found a prefix at any point
        shorter = None
        if last_index > 0:
            shorter = tokens[: last_index + 1]

        # Check for sequences that are longer
        longer = None
        common_prefix = index
        if index > 0:
            best = None
            stack = [(current, [])]
            while stack:
                current, extra = stack.pop()
                if "__value__" in current:
                    if best is None or len(extra) < len(best):
                        best = extra
                elif best is None or len(extra) < len(best):
                    for tok in current:
                        stack.append((current[tok], extra + [tok]))
            longer = tokens[:index] + best
        return PromptTrieResult(model, None, shorter, longer, common_prefix)


class LRUPromptCache:
    @dataclass
    class CacheEntry:
        prompt_cache: List[Any]
        nbytes: int
        cache_type: str

    class CacheOrder:
        def __init__(self, ordering: Optional[List[str]] = None):
            self._ordering = (
                ["assistant", "user", "system"] if ordering is None else ordering
            )
            self._lrus = {k: deque() for k in self._ordering}

        def __len__(self):
            return sum(len(lru) for lru in self._lrus.values())

        def push(self, model: Any, tokens: List[Any], cache_type: str = "assistant"):
            self._lrus[cache_type].append((model, tokens))

        def remove(self, model: Any, tokens: List[Any]):
            for cache_type in self._ordering:
                try:
                    self._lrus[cache_type].remove((model, tokens))
                    break
                except ValueError:
                    pass

        def pop(self):
            i = 0
            while i + 1 < len(self._ordering):
                lru_a = self._lrus[self._ordering[i]]
                lru_b = self._lrus[self._ordering[i + 1]]
                if lru_a and len(lru_a) >= len(lru_b):
                    return lru_a.popleft()
                i += 1
            return lru_b.popleft()

    def __init__(self, max_size: int = 10, max_bytes: int = 1 << 63):
        self.max_size = max_size
        self.max_bytes = max_bytes
        self._trie = PromptTrie()
        self._lru = LRUPromptCache.CacheOrder()
        self._n_bytes = 0
        self._n_bytes_by_type = {k: 0 for k in self._lru._ordering}

    def __len__(self):
        return len(self._lru)

    @property
    def nbytes(self):
        return self._n_bytes

    def fetch_nearest_cache(self, model: Any, tokens: List[int]):
        result = self._trie.search(model, tokens)
        if result.exact is not None:
            cache_entry = self._trie.get(result.model, result.exact)
            return copy.deepcopy(cache_entry.prompt_cache), []

        short_length = len(result.shorter) if result.shorter is not None else 0
        if result.longer is not None and result.common_prefix > short_length:
            cache_entry = self._trie.get(result.model, result.longer)
            if can_trim_prompt_cache(cache_entry.prompt_cache):
                cache = copy.deepcopy(cache_entry.prompt_cache)
                prefix = min(len(tokens) - 1, result.common_prefix)
                num_to_trim = len(result.longer) - prefix
                trim_prompt_cache(cache, num_to_trim)
                return cache, tokens[prefix:]

        if short_length > 0:
            cache_entry = self._trie.get(result.model, result.shorter)
            return copy.deepcopy(cache_entry.prompt_cache), tokens[short_length:]

        return None, tokens

    def insert_cache(
        self,
        model: Any,
        tokens: List[int],
        prompt_cache: List[Any],
        *,
        cache_type: str = "assistant",
    ):
        # Make the cache entry
        entry = LRUPromptCache.CacheEntry(
            prompt_cache, sum(c.nbytes for c in prompt_cache), cache_type
        )

        # Insert into the trie and update the byte counter and lru position
        self._n_bytes += entry.nbytes
        self._n_bytes_by_type[cache_type] += entry.nbytes
        prev = self._trie.add(model, tokens, entry)
        if prev is not None:
            self._n_bytes -= prev.nbytes
            self._n_bytes_by_type[prev.cache_type] -= prev.nbytes
            self._lru.remove(model, tokens)
        self._lru.push(model, tokens, cache_type)

        # If it is a trimmable cache remove all prefixes cause they just take
        # space
        if can_trim_prompt_cache(prompt_cache):
            for prefix_len, entry in self._trie.pop_prefixes(model, tokens):
                self._n_bytes -= entry.nbytes
                self._n_bytes_by_type[entry.cache_type] -= entry.nbytes
                self._lru.remove(model, tokens[:prefix_len])

        # Ensure we match the constraints
        if len(self._lru) > self.max_size:
            model, tokens = self._lru.pop()
            entry = self._trie.pop(model, tokens)
            self._n_bytes -= entry.nbytes
            self._n_bytes_by_type[entry.cache_type] -= entry.nbytes
        while self._n_bytes > self.max_bytes:
            model, tokens = self._lru.pop()
            entry = self._trie.pop(model, tokens)
            self._n_bytes -= entry.nbytes
            self._n_bytes_by_type[entry.cache_type] -= entry.nbytes

    def trim_to(
        self, *, n_sequences: Optional[int] = None, n_bytes: Optional[int] = None
    ):
        n_sequences = max(0, n_sequences) if n_sequences is not None else 1 << 63
        n_bytes = max(0, n_bytes) if n_bytes is not None else 1 << 63

        while len(self._lru) > n_sequences:
            model, tokens = self._lru.pop()
            entry = self._trie.pop(model, tokens)
            self._n_bytes -= entry.nbytes
            self._n_bytes_by_type[entry.cache_type] -= entry.nbytes
        while self._n_bytes > n_bytes:
            model, tokens = self._lru.pop()
            entry = self._trie.pop(model, tokens)
            self._n_bytes -= entry.nbytes
            self._n_bytes_by_type[entry.cache_type] -= entry.nbytes

    def stats_by_type(self):
        result = {}
        for cache_type in self._lru._ordering:
            result[cache_type] = {
                "n_sequences": len(self._lru._lrus[cache_type]),
                "n_bytes": self._n_bytes_by_type[cache_type],
            }
        return result
