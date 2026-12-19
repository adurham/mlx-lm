# Vendored from PipeNetwork/deepseek-v41-mlx (Apache-2.0), upstream a9567ae plus the
# node-local MTP/DSpark port edits (exo docs phase 3). See README.md here.
"""Engram — n-gram hash lookups added into the residual stream at a few layers.

Layers 1 and 14 of the release each carry a ~384M-row fp8 embedding table
(~100 GB each; together ~40% of the checkpoint). A position is hashed as the
2-, 3- and 4-gram ending there, each split over 8 heads; every (n-gram size,
head) pair owns a disjoint prime-sized bucket range, primes drawn in order from
``engram_vocab_size`` upward and never reused. Hashing runs over a *compressed*
token map (case/accent/whitespace-normalized), so " The"/"the"/"THE" collapse.

The hash: per layer, one odd int64 multiplier per lookback position (seeded
``default_rng(10007 * layer_id)``); the running XOR of ``token * multiplier``
after i steps is the (i+1)-gram hash, taken mod each head's prime. Lookback
stops at the sequence start and at image spans (``token_mask`` False: the
position is cached as ``DEAD`` so no n-gram ever spans one, across chunks and
into decode); blocked slots read the compressed pad token. Image positions also
get no engram write (the gate is shut there), exactly as the reference's
``Transformer.forward`` passes ``engram_mask = ~image_mask``.

Decode needs the previous 3 compressed ids, so :class:`EngramHasher` keeps a
per-sequence id cache — the model's cache object owns one.

The lookup itself (:class:`Engram`) fetches 24 rows of 256, projects them with
``wkv`` into one key per hyper-connection copy plus one shared value, and gates
the value into the stream by a normalized stream-key dot product pushed through
``sigmoid(signed sqrt)``.
"""

from __future__ import annotations

import os

import numpy as np
import mlx.core as mx
import mlx.nn as nn

from .config import ModelArgs
from . import collective as _coll
from . import donation_probe as _donation
from .dequant import dequant_fp8_rows

#: Tensor-parallel split of ``Engram.wkv`` (``exl3_build`` turns it on with DSV41_ENGRAM_WKV_TP=1,
#: world > 1 and a TP group; default OFF = every rank holds and runs the full projection, the
#: unchanged path). DSV41_ENGRAM_WKV_TP_GATHER picks how the split result is put back together:
#: ``out`` (default) = one all_sum of the [B, L, hc, 2] fp32 partial reductions, then one of the
#: zero-padded output halves [B, L, hc, dim] in the activation dtype; ``value`` = ONE all_sum of
#: [B, L, 2*hc + dim] fp32 (the partials plus the zero-padded value columns) and the write is done
#: on the full width locally. Both are exact gathers (a sum with zeros), bit-identical to each other.
WKV_TP_GATHERS = ("out", "value")
_WKV_TP_GATHER = os.environ.get("DSV41_ENGRAM_WKV_TP_GATHER", "out")


def _isprime(n: int) -> bool:
    if n < 2:
        return False
    if n % 2 == 0:
        return n == 2
    i = 3
    while i * i <= n:
        if n % i == 0:
            return False
        i += 2
    return True


def find_next_prime(start: int, seen: set) -> int:
    c = start + 1
    while not _isprime(c) or c in seen:
        c += 1
    return c


def build_layout(args: ModelArgs):
    """Per-layer primes [n_layers][ngram-1][heads], and per-layer flat offsets.

    Primes are drawn sequentially across layers from ``engram_vocab_size - 1``
    upward, matching ``EngramLayout.from_args`` — so the sum of one layer's 24
    primes must equal its ``engram_num_embeddings`` entry.
    """
    primes, seen = [], set()
    for _ in args.engram_layer_ids:
        per_ngram = []
        for _ in range(args.engram_max_ngram_size - 1):
            sizes, current = [], args.engram_vocab_size - 1
            for _ in range(args.engram_n_heads):
                current = find_next_prime(current, seen)
                seen.add(current)
                sizes.append(current)
            per_ngram.append(sizes)
        primes.append(per_ngram)
    flat = [[p for per_ngram in layer for p in per_ngram] for layer in primes]
    offsets = [np.cumsum([0, *sizes[:-1]]) for sizes in flat]
    return np.asarray(primes, dtype=np.int64), np.asarray(offsets, dtype=np.int64)


def compute_hash_multipliers(layer_ids, max_ngram_size: int, compressed_vocab_size: int) -> np.ndarray:
    """One odd multiplier per (layer, lookback), bounded so token*mult fits int64."""
    max_long = np.iinfo(np.int64).max
    bound = max(1, (max_long // compressed_vocab_size) // 2)
    rows = []
    for layer_id in layer_ids:
        g = np.random.default_rng(10007 * layer_id)
        v = g.integers(low=0, high=bound, size=(max_ngram_size,), dtype=np.int64)
        rows.append(v * 2 + 1)
    return np.stack(rows)


def build_compressed_token_map(tokenizer):
    """Token id -> compressed id, collapsing tokens that normalize alike.

    Transcribed from the reference ``engram.py``; needs the ``tokenizers``
    package and the release tokenizer. Tests inject a map directly instead.
    """
    from tokenizers import Regex, normalizers

    sentinel = ""
    normalizer = normalizers.Sequence([
        normalizers.NFKC(),
        normalizers.NFD(),
        normalizers.StripAccents(),
        normalizers.Lowercase(),
        normalizers.Replace(Regex(r"[ \t\r\n]+"), " "),
        normalizers.Replace(Regex(r"^ $"), sentinel),
        normalizers.Strip(),
        normalizers.Replace(sentinel, " "),
    ])
    backend = tokenizer.backend_tokenizer
    key_to_new: dict = {}
    lookup = [0] * len(tokenizer)
    for token_id in range(len(tokenizer)):
        text = backend.decode([token_id], skip_special_tokens=False)
        if "�" in text:
            key = backend.id_to_token(token_id)
        else:
            normalized = normalizer.normalize_str(text)
            key = normalized if normalized else text
        new_id = key_to_new.get(key)
        if new_id is None:
            new_id = len(key_to_new)
            key_to_new[key] = new_id
        lookup[token_id] = new_id
    return lookup, len(key_to_new)


class EngramHasher:
    """Maps positions to the hash ids of the n-grams ending there (numpy, int64).

    Stateless over weights; the per-sequence compressed-id history lives in the
    ``ids_cache`` array the caller passes (see ``cache.ModelCache.engram_ids``).
    """

    def __init__(self, args: ModelArgs, token_map):
        self.args = args
        self.max_ngram = args.engram_max_ngram_size
        self.token_map = np.asarray(token_map, dtype=np.int64)
        n_compressed = int(self.token_map.max()) + 1
        if args.engram_compressed_vocab_size and n_compressed != args.engram_compressed_vocab_size:
            raise ValueError(
                f"compressed vocab {n_compressed} != config "
                f"{args.engram_compressed_vocab_size}; every hash multiplier is "
                f"derived from it, so a mismatch silently rehashes the table")
        self.pad_id = int(self.token_map[args.engram_pad_id])
        self.primes, self.offsets = build_layout(args)          # [L, G-1, H], [L, cols]
        self.multipliers = compute_hash_multipliers(
            args.engram_layer_ids, self.max_ngram, n_compressed)  # [L, G]
        # sanity: bucket layout must match the declared table sizes
        sums = self.primes.reshape(len(args.engram_layer_ids), -1).sum(-1)
        if tuple(int(s) for s in sums) != tuple(args.engram_num_embeddings):
            raise ValueError(f"prime sums {sums} != engram_num_embeddings "
                             f"{args.engram_num_embeddings}")

    #: compressed-id sentinel for positions that take no part in any n-gram
    #: (image spans); the reference's ``NgramHashState.DEAD``.
    DEAD = -1

    def __call__(self, input_ids: np.ndarray, start_pos: int,
                 ids_cache: np.ndarray, token_mask: np.ndarray | None = None) -> np.ndarray:
        """input_ids [B, L] -> hash ids [B, L, n_engram_layers, (G-1)*H].

        ``ids_cache`` [B, max_seq] carries compressed ids across chunks; this
        call writes positions [start_pos, start_pos+L) into it. ``token_mask``
        [B, L] bool is False for image-span positions: they are cached as
        ``DEAD`` and every look-back that reaches one is blocked (pad).
        """
        input_ids = np.asarray(input_ids)
        batch, seqlen = input_ids.shape
        compressed = self.token_map[input_ids]
        if token_mask is not None:
            compressed = np.where(np.asarray(token_mask, dtype=bool), compressed, self.DEAD)
        ids_cache[:batch, start_pos:start_pos + seqlen] = compressed

        positions = np.broadcast_to(np.arange(start_pos, start_pos + seqlen), (batch, seqlen))
        tokens, blocked = [], np.zeros_like(positions, dtype=bool)
        for shift in range(self.max_ngram):
            src_pos = np.clip(positions - shift, 0, None)
            source = np.take_along_axis(ids_cache[:batch], src_pos, axis=1)
            blocked = blocked | (positions < shift) | (source == self.DEAD)
            tokens.append(np.where(blocked, self.pad_id, source))
        tokens = np.stack(tokens, axis=-1)                       # [B, L, G]

        products = tokens[:, :, None, :] * self.multipliers      # [B, L, nL, G]
        rolling, hashes = products[..., 0], []
        for i in range(1, self.max_ngram):
            rolling = np.bitwise_xor(rolling, products[..., i])
            hashes.append(rolling[..., None] % self.primes[:, i - 1])  # [B, L, nL, H]
        return np.concatenate(hashes, axis=-1) + self.offsets


class EngramEmbedding(nn.Module):
    """The hash table; stays fp8 in memory, rows dequantized on lookup.

    ``weight`` uint8 [rows, d] (fp8 e4m3 bytes) + ``scale`` uint8 [rows, d//32]
    (ue8m0) for the real checkpoint; float ``weight``/``scale`` (fp8 values and
    power-of-two scales as floats) for tests.
    """

    def __init__(self, num_embeddings: int, dim: int, block: int = 32):
        super().__init__()
        self.block = block
        self.weight = mx.zeros((num_embeddings, dim), dtype=mx.uint8)
        self.scale = mx.ones((num_embeddings, dim // block), dtype=mx.uint8)

    def __call__(self, indices: mx.array) -> mx.array:
        v = self.weight[indices]                                 # [..., d]
        s = self.scale[indices]                                  # [..., d//block]
        if self.weight.dtype == mx.uint8:
            return dequant_fp8_rows(v, s, self.block)
        vf = v.astype(mx.float32).reshape(*v.shape[:-1], v.shape[-1] // self.block, self.block)
        return (vf * s.astype(mx.float32)[..., None]).reshape(v.shape)


class QuantizedEngramEmbedding(nn.Module):
    """The hash table in MLX affine quantization (weight/scales/biases), rows
    dequantized on lookup. Used when the build was converted with
    ``engram_bits`` — the native fp8 table alone is 203 GB, which does not
    leave room for the rest of the model on a 512 GB machine."""

    def __init__(self, num_embeddings: int, dim: int, group_size: int = 64, bits: int = 4):
        super().__init__()
        self.group_size, self.bits = group_size, bits
        self.weight = mx.zeros((num_embeddings, dim * bits // 32), dtype=mx.uint32)
        self.scales = mx.zeros((num_embeddings, dim // group_size), dtype=mx.bfloat16)
        self.biases = mx.zeros((num_embeddings, dim // group_size), dtype=mx.bfloat16)

    def __call__(self, indices: mx.array) -> mx.array:
        out = mx.dequantize(self.weight[indices], scales=self.scales[indices],
                            biases=self.biases[indices],
                            group_size=self.group_size, bits=self.bits)
        return out.astype(mx.float32)


def wkv_tp_row_ranges(hc_mult: int, dim: int, rank: int, world: int) -> list[tuple[int, int]]:
    """Rank ``rank``'s output rows of ``Engram.wkv.weight`` [(hc+1)*dim, in] under the TP split.

    The output is hc key copies then the value, each ``dim`` wide; of every such group g the rank
    keeps the same ``H = dim // world`` columns: rows ``[g*dim + rank*H, g*dim + (rank+1)*H)``.
    Concatenated in g order they form the local weight [(hc+1)*H, in], whose output is
    ``[key 0 | ... | key hc-1 | value]`` with every part H wide (``Engram._tp_tail``'s layout).
    """
    if world < 1 or not 0 <= rank < world:
        raise ValueError(f"engram wkv TP: rank {rank} out of range for world {world}")
    if dim % world:
        raise ValueError(f"engram wkv TP: dim {dim} not divisible by world {world}")
    h = dim // world
    return [(g * dim + rank * h, g * dim + (rank + 1) * h) for g in range(hc_mult + 1)]


def slice_wkv_rows(w, hc_mult: int, dim: int, rank: int, world: int):
    """This rank's rows (:func:`wkv_tp_row_ranges`) of a full ``wkv`` weight [(hc+1)*dim, in],
    numpy or MLX, in the input's dtype: a contiguous [(hc+1)*(dim//world), in] array."""
    if w.ndim != 2 or w.shape[0] != (hc_mult + 1) * dim:
        raise ValueError(f"engram wkv TP: weight {tuple(w.shape)} is not the full "
                         f"[(hc+1)*dim = {(hc_mult + 1) * dim}, in] projection")
    parts = [w[a:b] for a, b in wkv_tp_row_ranges(hc_mult, dim, rank, world)]
    if isinstance(w, np.ndarray):
        return np.ascontiguousarray(np.concatenate(parts, axis=0))
    return mx.contiguous(mx.concatenate(parts, axis=0))


def _zero_padded_parts(a: mx.array, lo: int, width: int) -> list:
    """``[zeros, a, zeros]`` (last axis) placing ``a`` [..., w] at columns [lo, lo + w) of a
    [..., width] row. The zero parts are broadcast views of one scalar (no buffer), so ONE
    concatenate writes the padded operand exactly once (``mx.pad`` fills the whole output and
    then copies ``a`` into it; a zeros buffer + slice update copies it twice)."""
    w = a.shape[-1]
    parts = []
    if lo:
        parts.append(mx.broadcast_to(mx.zeros((), dtype=a.dtype), (*a.shape[:-1], lo)))
    parts.append(a)
    if width - lo - w:
        parts.append(mx.broadcast_to(mx.zeros((), dtype=a.dtype), (*a.shape[:-1], width - lo - w)))
    return parts


class Engram(nn.Module):
    """Gated write of the n-gram lookup into the hc-expanded residual stream."""

    def __init__(self, args: ModelArgs, layer_hash_index: int):
        super().__init__()
        self.layer_hash_index = layer_hash_index
        self.dim = args.dim
        self.hc_mult = args.hc_mult
        self.eps = args.norm_eps
        self.clamp_value = 1e-6

        n_hash_cols = (args.engram_max_ngram_size - 1) * args.engram_n_heads
        self.embed = EngramEmbedding(args.engram_num_embeddings[layer_hash_index],
                                     args.engram_head_dim)
        self.wkv = nn.Linear(n_hash_cols * args.engram_head_dim,
                             args.dim * (args.hc_mult + 1), bias=False)
        self.q_weight = mx.ones((args.hc_mult, args.dim), dtype=mx.float32)
        self.k_weight = mx.ones((args.hc_mult, args.dim), dtype=mx.float32)
        # Tensor-parallel split of ``wkv`` (DSV41_ENGRAM_WKV_TP; see :meth:`shard_wkv`). With
        # tp_world == 1 (the default) every rank runs the full projection: the unchanged path.
        self.group = None
        self.tp_rank = 0
        self.tp_world = 1
        self.tp_gather = "out"

    def shard_wkv(self, group, rank: int, world: int, gather: str | None = None) -> None:
        """Switch this module to the TP split of ``wkv`` over ``world`` ranks of ``group``.

        Keeps this rank's rows of the weight (:func:`wkv_tp_row_ranges`: the same ``dim // world``
        columns of every key copy and of the value) -- the full [(hc+1)*dim, in] weight is sliced
        here; a weight that already has the local [(hc+1)*dim//world, in] shape (``exl3_build``
        slices the checkpoint tensor before its fp32 cast) is kept as it is. ``gather``: one of
        :data:`WKV_TP_GATHERS` (default DSV41_ENGRAM_WKV_TP_GATHER, else ``out``)."""
        gather = _WKV_TP_GATHER if gather is None else gather
        if gather not in WKV_TP_GATHERS:
            raise ValueError(f"engram wkv TP: gather {gather!r} not in {WKV_TP_GATHERS}")
        if world < 2 or group is None:
            raise ValueError(f"engram wkv TP needs world > 1 and a group (world={world}, "
                             f"group={group!r})")
        wkv_tp_row_ranges(self.hc_mult, self.dim, rank, world)        # validates rank / divisibility
        w = self.wkv.weight
        n_full = (self.hc_mult + 1) * self.dim
        n_local = n_full // world
        if w.shape[0] == n_full:
            self.wkv.weight = slice_wkv_rows(w, self.hc_mult, self.dim, rank, world)
        elif w.shape[0] != n_local:
            raise ValueError(f"engram wkv TP: weight rows {w.shape[0]} are neither the full "
                             f"{n_full} nor the per-rank {n_local}")
        self.group, self.tp_rank, self.tp_world, self.tp_gather = group, rank, world, gather

    def __call__(self, x: mx.array, hash_ids: mx.array,
                 token_mask: mx.array | None = None) -> mx.array:
        """x [B, L, hc, dim]; hash_ids [B, L, n_hash_cols]; token_mask [B, L]
        bool, False shuts the gate so those positions (image spans) pass
        through untouched (reference ``Engram.forward``)."""
        rows = self.embed(hash_ids)                              # [B, L, cols, hd] fp32
        if _donation.LAYERS and x.shape[1] <= 16:                # DIAGNOSTIC bisect (DSV41_DONATION_PROBE=layers)
            _donation.seg("engram.embed", rows)
        rows = rows.reshape(*rows.shape[:-2], -1).astype(x.dtype)
        if _donation.LAYERS and x.shape[1] <= 16:
            _donation.seg("engram.rows dtype=%s shape=%s wkv=%s" % (rows.dtype, tuple(rows.shape), type(self.wkv).__name__), rows)
        kv = self.wkv(rows)                                      # [B, L, (hc+1)*dim]
        if _donation.LAYERS and x.shape[1] <= 16:
            _donation.seg("engram.wkv", kv)
        if self.tp_world > 1:                                    # DSV41_ENGRAM_WKV_TP: kv is this rank's [B, L, (hc+1)*dim/world]
            return self._tp_tail(x, kv, token_mask)
        key = kv[..., :self.hc_mult * self.dim].astype(mx.float32)
        value = kv[..., self.hc_mult * self.dim:].astype(mx.float32)
        key = key.reshape(*key.shape[:-1], self.hc_mult, self.dim)

        weight = self.q_weight.astype(mx.float32) * self.k_weight.astype(mx.float32)
        h = x.astype(mx.float32)
        # normalized per (token, hc copy) over dim, NOT jointly over the copies
        rstd = mx.rsqrt(mx.mean(mx.square(h), axis=-1) + self.eps) * \
            mx.rsqrt(mx.mean(mx.square(key), axis=-1) + self.eps)
        dot = mx.sum(h * weight * key, axis=-1) * rstd * self.dim ** -0.5
        # signed sqrt before the sigmoid, matching the training kernel
        mag = mx.sqrt(mx.maximum(mx.abs(dot), self.clamp_value))
        gate = mx.sigmoid(mx.where(dot < 0, -mag, mag))
        if token_mask is not None:
            gate = mx.where(token_mask[..., None], gate, 0.0)
        out = h + gate[..., None] * value[..., None, :]
        return out.astype(x.dtype)

    def _tp_tail(self, x: mx.array, kv: mx.array, token_mask: mx.array | None) -> mx.array:
        """``__call__`` after ``wkv`` with the projection split over ``tp_world`` ranks.

        ``kv`` [B, L, (hc+1)*H] holds this rank's H = dim // world columns [lo, lo + H) of every
        key copy and of the value (:func:`wkv_tp_row_ranges`). The two reductions over ``dim`` --
        the stream-key dot and the key's sum of squares -- are summed over the ranks' partials in
        one all_sum; the stream norm uses the full ``x`` (replicated on every rank). The gate and
        the write are the unsplit code's arithmetic, element for element: only the summation
        order of those two reductions differs (fp32 rounding).

        ``tp_gather`` "out": the [B, L, hc, 2] partials, then the output halves zero-padded to
        [B, L, hc, dim] -- cast to ``x.dtype`` BEFORE that gather (a sum with zeros is exact in
        any dtype, so this equals gathering fp32 and casting after, at half the bytes).
        "value": ONE all_sum of [partials | zero-padded value] [B, L, 2*hc + dim] fp32 and the
        write on the full width (bit-identical to "out")."""
        hc, dim = self.hc_mult, self.dim
        width = dim // self.tp_world
        lo = self.tp_rank * width
        key = kv[..., :hc * width].astype(mx.float32)
        value = kv[..., hc * width:].astype(mx.float32)                   # [B, L, H]
        key = key.reshape(*key.shape[:-1], hc, width)                     # [B, L, hc, H]

        weight = self.q_weight.astype(mx.float32) * self.k_weight.astype(mx.float32)
        h = x.astype(mx.float32)
        h_loc = h[..., lo:lo + width]
        p_dot = mx.sum(h_loc * weight[:, lo:lo + width] * key, axis=-1)  # [B, L, hc], this rank's columns
        p_ksq = mx.sum(mx.square(key), axis=-1)                           # [B, L, hc], this rank's columns
        if self.tp_gather == "value":
            red = _coll.all_sum(mx.concatenate([p_dot, p_ksq, *_zero_padded_parts(value, lo, dim)],
                                               axis=-1), group=self.group)
            dot_raw, ksq, value = red[..., :hc], red[..., hc:2 * hc], red[..., 2 * hc:]
        else:
            red = _coll.all_sum(mx.stack([p_dot, p_ksq], axis=-1), group=self.group)   # [B, L, hc, 2]
            dot_raw, ksq = red[..., 0], red[..., 1]
        # mx.mean is sum * (1/n): the unsplit rstd's arithmetic on the gathered sum
        rstd = mx.rsqrt(mx.mean(mx.square(h), axis=-1) + self.eps) * \
            mx.rsqrt(ksq * (1.0 / dim) + self.eps)
        dot = dot_raw * rstd * self.dim ** -0.5
        mag = mx.sqrt(mx.maximum(mx.abs(dot), self.clamp_value))
        gate = mx.sigmoid(mx.where(dot < 0, -mag, mag))
        if token_mask is not None:
            gate = mx.where(token_mask[..., None], gate, 0.0)
        if self.tp_gather == "value":
            out = h + gate[..., None] * value[..., None, :]
            return out.astype(x.dtype)
        out = (h_loc + gate[..., None] * value[..., None, :]).astype(x.dtype)   # [B, L, hc, H]
        return _coll.all_sum(mx.concatenate(_zero_padded_parts(out, lo, dim), axis=-1),
                             group=self.group)
