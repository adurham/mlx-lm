# Copyright © 2026 Apple Inc.

"""Qwen Sparse Attention (QSA) for Qwen4-MoE: its caches and the work on their rows.

The rows of a history (keys, values, index keys) are only appended, never changed. So all
caches of one history (a running request, its snapshots, the prompt kept for the next turn)
share the same buffers, and each has only its own length. A copy is made when two of them
continue differently.

A batch is a list of such caches, one per sequence. It has no padding, and nothing is
copied when a sequence joins, leaves or is snapshotted.

Decode reads only the rows that the index picks. Its cost does not grow with the history,
except for the scan of the index (256 bytes per block of 4 tokens).
"""

import weakref
from functools import lru_cache, partial
from typing import Any, Callable, List, NamedTuple, Optional, Sequence, Tuple

import mlx.core as mx

from mlx_lm.kernels import sparse_attention

from .cache import KVCache

__all__ = [
    "BatchQSAKVCache",
    "QSAKVCache",
    "QSAQuantizedKVCache",
    "Selection",
    "attend",
    "block_scores",
    "select_rows",
    "selection_mask",
]

# Prefill scores this many blocks at a time, so that only one part of the scores is alive.
_BLOCKS_AT_A_TIME = 4096
# Up to this many queries (decode, speculative verify), all blocks are scored at once.
_FEW_QUERIES = 16
_MIN_ROOM = 256


def _rows(x: mx.array, start: int, stop: int, axis: int) -> mx.array:
    return x[(slice(None),) * (axis % x.ndim) + (slice(start, stop),)]


def _put(x: mx.array, start: int, rows: mx.array, axis: int) -> None:
    axis %= x.ndim
    x[(slice(None),) * axis + (slice(start, start + rows.shape[axis]),)] = rows


class _History:
    """The rows of one sequence (or of equally long ones), and the caches that use them."""

    def __init__(self):
        self.kv: Optional[List[mx.array]] = None  # rows on axis 2
        self.index: Optional[mx.array] = None  # raw index keys [B, rows, d]
        self.positions: Optional[mx.array] = (
            None  # None: a row's position is its number
        )
        self.pooled: Optional[mx.array] = (
            None  # one key per complete block [B, blocks, d]
        )
        self.blocks = 0  # blocks whose pooled key is written
        self.ratio: Optional[int] = None
        self.kv_rows = 0  # rows written, by any cache
        self.index_rows = 0
        self.users = weakref.WeakSet()

    def arrays(self) -> List[mx.array]:
        parts = [*(self.kv or ()), self.index, self.positions, self.pooled]
        return [x for x in parts if x is not None]

    @staticmethod
    def _fit(x, used: int, rows: int, room: int, axis: int, like=None):
        """`x` with space for `rows` rows. It grows by a quarter, `room` rows at most."""
        have = 0 if x is None else x.shape[axis]
        if rows <= have:
            return x
        extra = min(max(rows // 4, _MIN_ROOM), max(room, _MIN_ROOM))
        capacity = -(-(rows + extra) // _MIN_ROOM) * _MIN_ROOM
        shape = list((like if x is None else x).shape)
        shape[axis] = capacity - used
        new = mx.zeros(shape, (like if x is None else x).dtype)
        if not used:
            return new
        return mx.concatenate([_rows(x, 0, used, axis), new], axis=axis)

    def write_kv(self, start: int, parts: Sequence[mx.array], room: int) -> None:
        stop = start + parts[0].shape[2]
        kv = self.kv or [None] * len(parts)
        self.kv = [
            self._fit(x, start, stop, room, 2, like=new) for x, new in zip(kv, parts)
        ]
        for x, new in zip(self.kv, parts):
            _put(x, start, new, 2)
        self.kv_rows = stop

    def write_index(self, start: int, keys, positions, room: int) -> None:
        stop = start + keys.shape[1]
        self.index = self._fit(self.index, start, stop, room, 1, like=keys)
        _put(self.index, start, keys, 1)
        if positions is not None or self.positions is not None:
            self._write_positions(start, stop, keys.shape[0], positions, room)
        if self.ratio:
            # A block that gets other rows needs a new pooled key.
            self.blocks = min(self.blocks, start // self.ratio)
        self.index_rows = stop

    def _write_positions(self, start, stop, batch, positions, room) -> None:
        if positions is None:
            positions = mx.arange(start, stop, dtype=mx.int32)
        old = self.positions
        if old is None and start:
            old = mx.broadcast_to(mx.arange(start, dtype=mx.int32), (batch, start))
        ndim = max(positions.ndim, 2, 0 if old is None else old.ndim)
        if ndim > 3:
            raise ValueError(
                "QSA position ids must be 2-D text positions or 3-D MRoPE positions, "
                f"got {positions.shape}."
            )
        lead = (batch,) if ndim == 2 else (3, batch)
        positions = mx.broadcast_to(positions, (*lead, stop - start)).astype(mx.int32)
        if old is not None and old.ndim < ndim:
            old = mx.broadcast_to(old[None], (3, *old.shape))
        old = self._fit(old, start, stop, room, -1, like=positions)
        _put(old, start, positions, -1)
        self.positions = old

    def write_pooled(self, first: int, keys: mx.array) -> None:
        stop = first + keys.shape[1]
        rows = -(-self.index.shape[1] // self.ratio)
        have = 0 if self.pooled is None else self.pooled.shape[1]
        if stop > have:
            shape = (keys.shape[0], max(rows, stop) - first, keys.shape[2])
            new = mx.zeros(shape, keys.dtype)
            self.pooled = (
                mx.concatenate([self.pooled[:, :first], new], axis=1) if first else new
            )
        _put(self.pooled, first, keys, 1)
        self.blocks = stop

    def copy_of(self, kv_rows: int, index_rows: int) -> "_History":
        """A history with only the first rows of this one."""
        new = _History()
        if self.kv is not None and kv_rows:
            new.kv = [mx.contiguous(_rows(x, 0, kv_rows, 2)) for x in self.kv]
            new.kv_rows = kv_rows
        if self.index is not None and index_rows:
            new.index = mx.contiguous(self.index[:, :index_rows])
            new.index_rows = index_rows
            if self.positions is not None:
                new.positions = mx.contiguous(self.positions[..., :index_rows])
            if self.ratio and self.pooled is not None:
                new.ratio = self.ratio
                new.blocks = min(self.blocks, index_rows // self.ratio)
                new.pooled = mx.contiguous(self.pooled[:, : new.blocks])
        return new


class QSAKVCache(KVCache):
    """The keys, values and index keys of one history, up to `offset`.

    `share()` gives another cache of the same rows without a copy.
    """

    preserve_auxiliary_kv_state = True
    step = 16384  # the most free rows that a buffer grows by

    def __init__(self):
        self.offset = 0
        self.index_offset = 0
        self._use(_History())

    def _use(self, history: _History) -> None:
        old = self.__dict__.get("history")
        if old is not None:
            old.users.discard(self)
        self.history = history
        history.users.add(self)

    def share(self) -> "QSAKVCache":
        """A cache of the same rows. The buffers are copied only if the two then differ."""
        other = type(self).__new__(type(self))
        other.__dict__.update(
            (k, v) for k, v in self.__dict__.items() if k != "history"
        )
        other._use(self.history)
        return other

    def __copy__(self):
        return self.share()

    def __deepcopy__(self, memo):
        return self.share()

    def assign(self, other: "QSAKVCache") -> None:
        """Go back to a snapshot that `share()` made."""
        self.__dict__.update(
            (k, v) for k, v in other.__dict__.items() if k != "history"
        )
        self._use(other.history)

    def _writable(self, kind: str, start: int) -> _History:
        """The history to write rows of `kind` to, from `start` on."""
        history = self.history
        written = history.kv_rows if kind == "offset" else history.index_rows
        if start < written and any(
            getattr(user, kind) > start for user in history.users if user is not self
        ):
            new = history.copy_of(self.offset, self.index_offset)
            for user in list(history.users):
                # The shorter snapshots can read either copy. All of them take the new
                # one, so that the old buffers are free when the longer caches are gone.
                if user is self or (
                    user.offset <= self.offset
                    and user.index_offset <= self.index_offset
                ):
                    user._use(new)
        return self.history

    # Attention rows

    def _parts(self, keys: mx.array, values: mx.array) -> List[mx.array]:
        return [keys, values]

    def append(self, keys: mx.array, values: mx.array) -> None:
        history = self._writable("offset", self.offset)
        history.write_kv(self.offset, self._parts(keys, values), self.step)
        self.offset += keys.shape[2]

    def update_and_fetch(self, keys, values):
        self.append(keys, values)
        return self.keys_and_values()

    def keys_and_values(self):
        return tuple(_rows(x, 0, self.offset, 2) for x in self.history.kv)

    def buffers(self) -> Tuple[mx.array, mx.array]:
        """The keys and values with the free rows at the end: contiguous, without a copy."""
        return tuple(self.history.kv)

    def take(self, rows: mx.array) -> Tuple[mx.array, mx.array]:
        """The keys and values [B * L, kv heads, n, d] of the token rows [B, L, n]."""
        return tuple(_take_rows(x, rows) for x in self.history.kv)

    # Index rows

    def update_indexer(self, keys: mx.array, position_ids: Optional[mx.array] = None):
        history = self._writable("index_offset", self.index_offset)
        history.write_index(self.index_offset, keys, position_ids, self.step)
        self.index_offset += keys.shape[1]

    def block_keys(self, ratio: int, pool: Callable) -> mx.array:
        """The buffer with the pooled keys of this cache's `index_offset // ratio` blocks.

        `pool(raw_keys, first_block, positions)` makes the keys of the new blocks.
        """
        history = self.history
        if history.ratio != ratio:
            history.ratio, history.blocks = ratio, 0
        blocks, first = self.index_offset // ratio, history.blocks
        if first < blocks:
            raw = history.index[:, first * ratio : blocks * ratio]
            positions = history.positions
            if positions is not None:
                positions = positions[..., first * ratio : blocks * ratio : ratio]
            history.write_pooled(first, pool(raw, first, positions))
        return history.pooled

    def pending(self) -> List[mx.array]:
        """The index arrays, to tie them to an output that does not read them."""
        history = self.history
        return [
            x
            for x in (history.index, history.positions, history.pooled)
            if x is not None
        ]

    # What the generation loop and the prompt caches use

    @property
    def keys(self):
        return self.history.kv[0] if self.history.kv else None

    @property
    def values(self):
        return self.history.kv[1] if self.history.kv else None

    @property
    def index_keys(self):
        x = self.history.index
        return None if x is None else x[:, : self.index_offset]

    @property
    def index_position_ids(self):
        x = self.history.positions
        return None if x is None else x[..., : self.index_offset]

    @property
    def index_block_ratio(self):
        return self.history.ratio

    @property
    def index_block_keys(self):
        history = self.history
        if history.pooled is None:
            return None
        blocks = min(history.blocks, self.index_offset // history.ratio)
        return history.pooled[:, None, :blocks]

    def _index_state(self):
        return (
            self.index_keys,
            self.index_position_ids,
            self.index_block_keys,
            self.index_block_ratio,
        )

    def _set_index_state(self, keys, positions=None, block_keys=None, ratio=None):
        history = self.history
        history.index, history.positions = keys, positions
        history.index_rows = self.index_offset = 0 if keys is None else keys.shape[1]
        if block_keys is not None and ratio is not None:
            history.pooled, history.ratio = block_keys[:, 0], ratio
            history.blocks = block_keys.shape[2]

    @property
    def state(self):
        kv = self.keys_and_values() if self.history.kv else (None, None)
        return (*kv, *self._index_state())

    @state.setter
    def state(self, value):
        keys, values, *index = value
        self._use(_History())
        self.offset = 0
        if keys is not None:
            self.history.kv = [keys, values]
            self.history.kv_rows = self.offset = keys.shape[2]
        self._set_index_state(*index)

    def trim(self, n):
        n = min(self.offset, n)
        self.offset -= n
        self.index_offset = min(self.index_offset, self.offset)
        return n

    def size(self):
        return self.offset

    def empty(self):
        return self.offset == 0

    def extract(self, idx):
        if idx == 0 and (not self.history.kv or self.history.kv[0].shape[0] == 1):
            return self.share()
        return self._pick([idx])

    def filter(self, batch_indices):
        picked = self._pick(batch_indices)
        self._use(picked.history)

    def _pick(self, batch_indices) -> "QSAKVCache":
        """A cache with some of the sequences of equal length."""
        if not isinstance(batch_indices, mx.array):
            batch_indices = mx.array(batch_indices)
        other = self.share()
        history = self.history.copy_of(self.offset, self.index_offset)
        history.kv = history.kv and [x[batch_indices] for x in history.kv]
        for name in ("index", "pooled"):
            x = getattr(history, name)
            setattr(history, name, None if x is None else x[batch_indices])
        if history.positions is not None:
            history.positions = mx.take(history.positions, batch_indices, axis=-2)
        other._use(history)
        return other

    def to_batch(self, left_padding=(0,)):
        batch = BatchQSAKVCache(left_padding)
        if not self.empty():
            if len(batch.rows) != 1:
                raise ValueError(
                    "A filled QSA cache can only start a batch of one row."
                )
            batch.rows[0] = self.share()
        return batch

    @classmethod
    def merge(cls, caches, prefix_lens=None):
        return BatchQSAKVCache.merge(caches)

    def prefix_cache_merge(self, rows, prefix_lens):
        return self.merge(rows)

    def to_quantized(self, group_size: int = 64, bits: int = 4):
        cache = QSAQuantizedKVCache(group_size=group_size, bits=bits)
        history = self.history.copy_of(0, self.index_offset)
        cache.offset, cache.index_offset = self.offset, self.index_offset
        if self.history.kv and self.offset:
            history.kv = cache._parts(*self.keys_and_values())
            history.kv_rows = self.offset
        cache._use(history)
        return cache

    @property
    def nbytes(self):
        """The size of the buffers. Caches that share them each report all of it."""
        return sum(x.nbytes for x in self.history.arrays())


class QSAQuantizedKVCache(QSAKVCache):
    """A QSA cache with quantized keys and values. The index stays in the model's type."""

    def __init__(self, group_size: int = 64, bits: int = 8):
        super().__init__()
        self.group_size = group_size
        self.bits = bits

    def _parts(self, keys, values):
        how = dict(group_size=self.group_size, bits=self.bits)
        return [*mx.quantize(keys, **how), *mx.quantize(values, **how)]

    def _dense(self, parts):
        how = dict(group_size=self.group_size, bits=self.bits)
        half = len(parts) // 2
        return mx.dequantize(*parts[:half], **how), mx.dequantize(*parts[half:], **how)

    def keys_and_values(self):
        return self._dense(super().keys_and_values())

    def buffers(self):
        return self.keys_and_values()

    def take(self, rows):
        return self._dense(super().take(rows))

    @property
    def values(self):
        kv = self.history.kv
        return kv[len(kv) // 2] if kv else None

    def to_quantized(self, group_size: int = 64, bits: int = 4):
        return self

    @property
    def state(self):
        kv, half = (None, None), 0
        if self.history.kv:
            parts = [_rows(x, 0, self.offset, 2) for x in self.history.kv]
            half = len(parts) // 2
            kv = (tuple(parts[:half]), tuple(parts[half:]))
        return (*kv, self.offset, self.group_size, self.bits, *self._index_state())

    @state.setter
    def state(self, value):
        if len(value) == 4:  # an older layout, without the size and the block keys
            keys, values, *index = value
            offset = 0 if keys is None else keys[0].shape[2]
        else:
            keys, values, offset, self.group_size, self.bits, *index = value
        self._use(_History())
        self.offset = offset
        if keys is not None:
            self.history.kv = [*keys, *values]
            self.history.kv_rows = offset
        self._set_index_state(*index)


class BatchQSAKVCache:
    """One QSA cache per sequence of a batch.

    Prompts of different lengths need no padding here. While a padded batch of prompts is
    read, `spans` tells which columns of the input belong to each sequence.
    """

    preserve_auxiliary_kv_state = True
    metadata_revision = 0

    def __init__(self, left_padding: Sequence[int] = (0,)):
        self.rows: List[QSAKVCache] = [QSAKVCache() for _ in left_padding]
        self._left = [int(n) for n in left_padding]
        self._lengths: Optional[List[int]] = None

    def share(self) -> "BatchQSAKVCache":
        other = type(self)(())
        other.assign(self)
        return other

    def assign(self, other: "BatchQSAKVCache") -> None:
        """Go back to a snapshot that `share()` made."""
        self.rows = [row.share() for row in other.rows]
        self._left = list(other._left)
        self._lengths = None if other._lengths is None else list(other._lengths)

    def __copy__(self):
        return self.share()

    def __deepcopy__(self, memo):
        return self.share()

    @classmethod
    def merge(cls, caches, prefix_lens=None):
        caches = list(caches)
        for cache in caches:
            if not isinstance(cache, QSAKVCache):
                raise TypeError(
                    f"Cannot merge {type(cache).__name__} into a BatchQSAKVCache."
                )
        out = cls([0] * len(caches))
        out.rows = [cache.share() for cache in caches]
        return out

    def extend(self, other):
        if not isinstance(other, BatchQSAKVCache):
            raise TypeError(f"Cannot extend BatchQSAKVCache with {type(other)}")
        if self._lengths is not None or other._lengths is not None:
            self._lengths = self._known_lengths() + other._known_lengths()
        self.rows = self.rows + other.rows
        self._left = self._left + other._left

    def _known_lengths(self) -> List[int]:
        return list(self._lengths or [2**31 - 1] * len(self.rows))

    def filter(self, batch_indices):
        if isinstance(batch_indices, mx.array):
            batch_indices = batch_indices.tolist()
        keep = [int(i) for i in batch_indices]
        self.rows = [self.rows[i] for i in keep]
        self._left = [self._left[i] for i in keep]
        if self._lengths is not None:
            self._lengths = [self._lengths[i] for i in keep]

    def extract(self, idx):
        return self.rows[idx].share()

    # Padded input

    def prepare(self, *, left_padding=None, lengths=None, right_padding=None):
        def ints(x):
            return [int(n) for n in (x.tolist() if isinstance(x, mx.array) else x)]

        if left_padding is not None:
            if not self.empty():
                raise ValueError("Left padding can only be added to an empty cache.")
            self._left = [a + b for a, b in zip(self._left, ints(left_padding))]
        if right_padding is not None and any(ints(right_padding)):
            if lengths is None:
                raise ValueError("Right padding needs the lengths of the rows.")
            self._lengths = ints(lengths)

    def finalize(self):
        self._lengths = None

    @property
    def padded(self) -> bool:
        return self._lengths is not None or any(self._left)

    def spans(self, width: int) -> List[Tuple[int, int]]:
        """The columns [start, stop) of the next `width` that belong to each sequence."""
        lengths = self._known_lengths()
        spans = []
        for left, length in zip(self._left, lengths):
            start = min(left, width)
            spans.append((start, max(start, min(length, width))))
        return spans

    def advance(self, width: int) -> None:
        """Count `width` columns as read."""
        self._left = [max(0, n - width) for n in self._left]
        if self._lengths is not None:
            self._lengths = [max(0, n - width) for n in self._lengths]

    # What the generation loop uses

    @property
    def offsets(self) -> List[int]:
        return [row.offset for row in self.rows]

    @property
    def offset(self) -> mx.array:
        return mx.array(self.offsets, dtype=mx.int32)

    @property
    def left_padding(self) -> mx.array:
        return mx.array(self._left, dtype=mx.int32)

    @property
    def _idx(self) -> int:
        return max(self.offsets, default=0)

    def make_mask(self, N: int, return_array: bool = False, **kwargs):
        # Each sequence is masked on its own, see `attend`.
        return None if N == 1 else "causal"

    def size(self):
        return self._idx

    def empty(self):
        return all(row.empty() for row in self.rows)

    def is_trimmable(self):
        return True

    def trim(self, n):
        return max((row.trim(n) for row in self.rows), default=0)

    @property
    def state(self):
        return [row.state for row in self.rows]

    @state.setter
    def state(self, value):
        self.rows = []
        for row_state in value:
            quantized = isinstance(row_state[0], (tuple, list))
            row = (QSAQuantizedKVCache if quantized else QSAKVCache)()
            row.state = row_state
            self.rows.append(row)
        self._left, self._lengths = [0] * len(self.rows), None

    @classmethod
    def from_state(cls, state):
        cache = cls(())
        cache.state = state
        return cache

    @property
    def nbytes(self):
        return sum(row.nbytes for row in self.rows)


@lru_cache(maxsize=256)
def _first_rows(batch: int, heads: int, capacity: int) -> mx.array:
    first = [i * capacity for i in range(batch * heads)]
    return mx.array(first, dtype=mx.int32).reshape(batch, 1, heads, 1)


def _take_rows(x: mx.array, rows: mx.array) -> mx.array:
    """The rows [B, L, n] of a buffer [B, heads, capacity, d], for every head."""
    batch, heads, capacity, dims = x.shape
    flat = _first_rows(batch, heads, capacity) + rows[:, :, None]
    return mx.take(x.reshape(-1, dims), flat.reshape(-1, heads, flat.shape[-1]), axis=0)


# The scores of all blocks for a few queries: the sum over the heads of relu(q . k), as
# float32 sums of the keys in their own type. The ops first write a float32 copy of the keys.
_SCORES_SOURCE = """
    const uint block = thread_position_in_grid.x;
    const uint row = thread_position_in_grid.y;
    const uint batch = row / L;
    const uint capacity = keys_shape[1];
    const device vec<T, 4>* k =
        (const device vec<T, 4>*)(keys + ((size_t)batch * capacity + block) * D);
    float total = 0.0f;
    for (uint h = 0; h < H; h++) {
      const device float4* q =
          (const device float4*)(queries + (((size_t)batch * H + h) * L + row % L) * D);
      float4 sum = 0.0f;
      for (uint i = 0; i < D / 4; i++) {
        sum = fma(q[i], float4(k[i]), sum);
      }
      total += max(sum.x + sum.y + sum.z + sum.w, 0.0f);
    }
    scores[(size_t)row * blocks + block] = total;
"""


@lru_cache(maxsize=1)
def _scores_kernel():
    return mx.fast.metal_kernel(
        name="qsa_block_scores",
        input_names=["queries", "keys", "blocks"],
        output_names=["scores"],
        source=_SCORES_SOURCE,
    )


def _on_metal(*dtypes: mx.Dtype) -> bool:
    return (
        mx.default_device() == mx.gpu
        and mx.metal.is_available()
        and set(dtypes) in ({mx.bfloat16}, {mx.float16})
    )


def block_scores(queries: mx.array, keys: mx.array, blocks: int) -> mx.array:
    """The scores [B, L, blocks] of the first `blocks` rows of `keys` [B, capacity, d].

    `queries` is [B, heads, L, d].
    """
    batch, heads, length, dims = queries.shape
    if length <= _FEW_QUERIES and dims % 4 == 0 and _on_metal(keys.dtype):
        return _scores_kernel()(
            inputs=[queries.astype(mx.float32), keys, blocks],
            template=[("T", keys.dtype), ("H", heads), ("L", length), ("D", dims)],
            grid=(blocks, batch * length, 1),
            threadgroup=(min(blocks, 256), 1, 1),
            output_shapes=[(batch, length, blocks)],
            output_dtypes=[mx.float32],
        )[0]
    keys = keys[:, None, :blocks].astype(mx.float32)
    scores = queries.astype(mx.float32) @ keys.swapaxes(-1, -2)
    return mx.maximum(scores, 0).sum(axis=1)


class Selection(NamedTuple):
    """The token rows [B, L, n] that each query reads. `valid` None: all of them."""

    rows: mx.array
    valid: Optional[mx.array]


@lru_cache(maxsize=32)
def _steps(n: int) -> mx.array:
    return mx.array(list(range(n)), dtype=mx.int32)


@partial(mx.compile, shapeless=True)
def _rows_of_blocks(blocks, steps, ratio):
    return blocks.astype(mx.int32) * ratio + steps


def select_rows(
    queries: mx.array, keys: mx.array, start: int, *, ratio: int, topk: int
) -> Optional[Selection]:
    """The `topk` best complete blocks of each query's past, and its own partial block.

    `queries` [B, heads, L, d] are at the token rows `start` to `start + L - 1`; `keys`
    [B, capacity, d] has the pooled key of each block of `ratio` rows. None when the budget
    has space for the full past, so that causal attention is the same.
    """
    batch, _, length, _ = queries.shape
    stop = start + length
    blocks = stop // ratio
    if blocks <= topk:
        return None

    if length == 1:
        scores = block_scores(queries, keys, blocks)
        top = mx.argpartition(scores, kth=-topk, axis=-1)[..., -topk:]
        top = mx.stop_gradient(top)
        rows = _rows_of_blocks(top[..., None], _steps(ratio), ratio)
        rows = rows.reshape(batch, 1, -1)
        if stop % ratio:
            own = mx.array(list(range(blocks * ratio, stop)), dtype=mx.int32)
            own = mx.broadcast_to(own, (batch, 1, own.size))
            rows = mx.concatenate([rows, own], axis=-1)
        return Selection(rows, None)

    # A query sees only the blocks that end at or before it.
    last = mx.arange(start, stop, dtype=mx.int32)
    complete = (last + 1) // ratio
    seen_by_all = (start + 1) // ratio
    step = blocks if length <= _FEW_QUERIES else max(_BLOCKS_AT_A_TIME, topk)
    best = ids = None
    for first in range(0, blocks, step):
        count = min(step, blocks - first)
        part = keys[:, first : first + count]
        if best is not None:
            part = mx.depends(part, best)
        scores = block_scores(queries, part, count)
        cols = mx.arange(first, first + count, dtype=mx.int32)
        if first + count > seen_by_all:
            scores = mx.where(cols < complete[:, None], scores, -mx.inf)
        cols = mx.broadcast_to(cols, scores.shape)
        if best is not None:
            scores = mx.concatenate([best, scores], axis=-1)
            cols = mx.concatenate([ids, cols], axis=-1)
        if scores.shape[-1] > topk:
            top = mx.argpartition(scores, kth=-topk, axis=-1)[..., -topk:]
            top = mx.stop_gradient(top)
            scores = mx.take_along_axis(scores, top, axis=-1)
            cols = mx.take_along_axis(cols, top, axis=-1)
        best, ids = scores, cols

    own = mx.broadcast_to(complete[:, None], (batch, length, 1))
    ids = mx.concatenate([ids, own], axis=-1)
    rows = (ids[..., None] * ratio + _steps(ratio)).reshape(batch, length, -1)
    picked = mx.concatenate(
        [best > -mx.inf, mx.ones((batch, length, 1), dtype=mx.bool_)], axis=-1
    )
    valid = mx.repeat(picked, ratio, axis=-1) & (rows <= last[:, None])
    return Selection(rows, mx.stop_gradient(valid))


def selection_mask(selection: Selection, length: int) -> mx.array:
    """The selection as a mask [B, 1, L, length] over all rows."""
    rows, valid = selection
    batch, queries, _ = rows.shape
    if valid is not None:
        rows = mx.where(valid, rows, length)  # a column that is dropped
    mask = mx.zeros((batch, queries, length + 1), dtype=mx.bool_)
    mask = mx.put_along_axis(mask, rows, mx.array(True), axis=-1)
    return mask[:, None, :, :length]


def attend(
    queries: mx.array,
    cache: QSAKVCache,
    selection: Optional[Selection],
    scale: float,
    mask: Any = None,
    fused: bool = True,
) -> mx.array:
    """Attention of the last rows of `cache` over their past, only on the selected rows.

    `mask` is None or "causal", or an array over all rows, which takes the dense path.
    """
    length = queries.shape[2]
    if isinstance(mask, str) and mask != "causal":
        raise ValueError(f"QSA does not know the mask {mask!r}.")
    if not isinstance(mask, mx.array):
        mask = None
        if selection is not None:
            if length <= _FEW_QUERIES:
                return _attend_gathered(queries, cache, selection, scale)
            out = _attend_indexed(queries, cache, selection, scale) if fused else None
            if out is not None:
                return out
        elif length > 1:
            mask = "causal"

    if selection is not None:
        picked = selection_mask(selection, cache.offset)
        if mask is None or mask.dtype == mx.bool_:
            mask = picked if mask is None else mask & picked
        else:
            mask = mask + mx.where(picked, 0.0, -mx.inf).astype(mask.dtype)
    keys, values = cache.keys_and_values()
    return mx.fast.scaled_dot_product_attention(
        queries, keys, values, scale=scale, mask=mask
    )


def _attend_gathered(queries, cache, selection, scale) -> mx.array:
    """Every query with its own copy of its rows (8 MB per query and layer)."""
    batch, heads, length, dims = queries.shape
    rows, valid = selection
    if length > 1:
        queries = queries.transpose(0, 2, 1, 3).reshape(-1, heads, 1, dims)
    keys, values = cache.take(rows)
    out = mx.fast.scaled_dot_product_attention(
        queries,
        keys,
        values,
        scale=scale,
        mask=None if valid is None else valid.reshape(-1, 1, 1, valid.shape[-1]),
    )
    if length > 1:
        out = out.reshape(batch, length, heads, dims).transpose(0, 2, 1, 3)
    return out


def _attend_indexed(queries, cache, selection, scale) -> Optional[mx.array]:
    """One Metal kernel for all queries of a sequence, or None if it cannot run here.

    It makes no copies, but few queries give it too little to do at a time.
    """
    keys, values = cache.buffers()
    if not sparse_attention.supports(
        queries.shape[1],
        queries.shape[-1],
        queries.dtype,
        keys.dtype,
        values.dtype,
        kv_heads=keys.shape[1],
    ):
        return None
    rows, valid = selection
    rows = mx.where(valid, rows, -1)  # the kernel skips -1
    outs = [
        sparse_attention.indexed_attention(
            queries[b], keys[b], values[b], rows[b], scale
        )
        for b in range(queries.shape[0])
    ]
    return None if any(out is None for out in outs) else mx.stack(outs)
