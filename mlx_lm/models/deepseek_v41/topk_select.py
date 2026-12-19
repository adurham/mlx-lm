# LOCAL ADDITION. Radix-select top-k for wide rows (DSV41_TOPK_KERNEL, default OFF).
"""``topk_positions(x, k)``: the positions of the ``k`` largest values of every row of ``x`` [rows, NB] fp32, ascending by position.

Why. The hierarchical indexer picks the top ~536 of 61K (source layer 20: also the top 2048 candidate blocks) block maxima per query row with ``mx.argpartition`` + ``mx.sort``: the generic GPU sort
network over 913 rows x 61K elements. A threshold select needs three passes over a row that sits in L2: one threadgroup (1024 threads) per row builds an 11/11/10-bit radix histogram over the
order-preserving integer key of the fp32 value, walks it from the top bin to find the k-th largest key exactly, then compacts the positions whose key is above the threshold (and the first
``remaining`` positions that equal it) in position order with two simdgroup prefix sums per 1024-element chunk. No sort is needed afterwards: the compaction already emits ascending positions.

Semantics. The SET equals ``argpartition(-x, k - 1)[:k]`` except among elements that tie with the k-th largest value exactly: this kernel keeps the lowest positions, argpartition keeps whichever its
network leaves. Callers use the set as a block-level candidate list followed by an exact re-score with an over-fetch margin, so a tie at the boundary cannot change the final top-k except through an exact tie of the
scores themselves.
"""

from __future__ import annotations

import mlx.core as mx

_TG = 1024
_HEADER = "#include <metal_stdlib>\nusing namespace metal;\n"

_SOURCE = """
    constexpr uint TG = 1024u;
    const uint row = threadgroup_position_in_grid.x;
    const uint tid = thread_position_in_threadgroup.x;
    const uint sgi = simdgroup_index_in_threadgroup;
    const uint lane = thread_index_in_simdgroup;
    const uint NB = meta[0];
    const uint K = meta[1];
    device const float* xr = x + (ulong)row * NB;
    threadgroup atomic_uint hist[2048];
    threadgroup uint sh[2];
    threadgroup uint sg_a[32];
    threadgroup uint sg_b[32];

    uint prefix = 0u;
    uint pmask = 0u;
    uint remaining = K;
    for (uint pass = 0u; pass < 3u; pass++) {
        const uint shift = (pass == 0u) ? 21u : ((pass == 1u) ? 10u : 0u);
        const uint nbins = (pass == 2u) ? 1024u : 2048u;
        const uint dmask = nbins - 1u;
        for (uint b = tid; b < 2048u; b += TG) {
            atomic_store_explicit(&hist[b], 0u, memory_order_relaxed);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        for (uint i = tid; i < NB; i += TG) {
            uint bits = as_type<uint>(xr[i]);
            uint kk = (bits & 0x80000000u) ? ~bits : (bits | 0x80000000u);
            if ((kk & pmask) == prefix) {
                atomic_fetch_add_explicit(&hist[(kk >> shift) & dmask], 1u, memory_order_relaxed);
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (tid == 0u) {
            uint cum = 0u;
            uint bin = 0u;
            for (int b = (int)nbins - 1; b >= 0; b--) {
                uint c = atomic_load_explicit(&hist[b], memory_order_relaxed);
                if (cum + c >= remaining) {
                    bin = (uint)b;
                    break;
                }
                cum += c;
            }
            sh[0] = bin;
            sh[1] = remaining - cum;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        uint bin = sh[0];
        remaining = sh[1];
        prefix |= bin << shift;
        pmask |= dmask << shift;
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    const uint T = prefix;

    device int* orow = out + (ulong)row * K;
    uint out_base = 0u;
    uint eq_used = 0u;
    for (uint c0 = 0u; c0 < NB; c0 += TG) {
        const uint i = c0 + tid;
        const bool valid = i < NB;
        uint kk = 0u;
        if (valid) {
            uint bits = as_type<uint>(xr[i]);
            kk = (bits & 0x80000000u) ? ~bits : (bits | 0x80000000u);
        }
        const uint gt = (valid && kk > T) ? 1u : 0u;
        const uint eq = (valid && kk == T) ? 1u : 0u;
        const uint eq_ex = simd_prefix_exclusive_sum(eq);
        const uint eq_sum = simd_sum(eq);
        if (lane == 0u) {
            sg_a[sgi] = eq_sum;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        uint eq_off = 0u;
        uint eq_chunk = 0u;
        for (uint s = 0u; s < 32u; s++) {
            uint v = sg_a[s];
            if (s < sgi) {
                eq_off += v;
            }
            eq_chunk += v;
        }
        const uint eq_rank = eq_off + eq_ex;
        const uint inc = (gt != 0u || (eq != 0u && eq_used + eq_rank < remaining)) ? 1u : 0u;
        const uint inc_ex = simd_prefix_exclusive_sum(inc);
        const uint inc_sum = simd_sum(inc);
        if (lane == 0u) {
            sg_b[sgi] = inc_sum;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        uint inc_off = 0u;
        uint inc_chunk = 0u;
        for (uint s = 0u; s < 32u; s++) {
            uint v = sg_b[s];
            if (s < sgi) {
                inc_off += v;
            }
            inc_chunk += v;
        }
        if (inc != 0u) {
            orow[out_base + inc_off + inc_ex] = (int)i;
        }
        out_base += inc_chunk;
        eq_used += eq_chunk;
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
"""

_KERNEL = [None]


def available() -> bool:
    try:
        return bool(mx.metal.is_available())
    except Exception:  # noqa: BLE001
        return False


def supported(x: mx.array, k: int) -> bool:
    return bool(available() and x.dtype == mx.float32 and x.ndim >= 2 and 0 < int(k) <= int(x.shape[-1]) and int(x.shape[-1]) < (1 << 31))


def topk_positions(x: mx.array, k: int) -> mx.array:
    """[..., NB] fp32 -> [..., k] int32 positions of the k largest values, ascending (see the module docstring for tie semantics)."""
    shape = tuple(x.shape)
    nb = shape[-1]
    rows = 1
    for d in shape[:-1]:
        rows *= int(d)
    if _KERNEL[0] is None:
        _KERNEL[0] = mx.fast.metal_kernel(name="dsv41_topk_select", input_names=["x", "meta"], output_names=["out"], source=_SOURCE, header=_HEADER)
    out, = _KERNEL[0](
        inputs=[mx.contiguous(x).reshape(rows, nb), mx.array([nb, int(k)], dtype=mx.uint32)],
        grid=(rows * _TG, 1, 1), threadgroup=(_TG, 1, 1),
        output_shapes=[(rows, int(k))], output_dtypes=[mx.int32])
    return out.reshape(*shape[:-1], int(k))


def reference_positions(x, k: int):
    """NumPy reference with the kernel's tie rule: the k largest values, ties at the k-th value resolved to the LOWEST positions; ascending positions."""
    import numpy as np

    a = np.asarray(x, dtype=np.float32)
    flat = a.reshape(-1, a.shape[-1])
    out = np.empty((flat.shape[0], k), dtype=np.int32)
    for r in range(flat.shape[0]):
        row = flat[r]
        order = np.lexsort((np.arange(row.size), -row))      # value descending, position ascending
        out[r] = np.sort(order[:k]).astype(np.int32)
    return out.reshape(*a.shape[:-1], k)


def radix_emulation(x, k: int):
    """NumPy emulation of the kernel's algorithm (3 radix passes + ordered compaction), for tests on hosts without Metal."""
    import numpy as np

    a = np.ascontiguousarray(np.asarray(x, dtype=np.float32))
    flat = a.reshape(-1, a.shape[-1])
    out = np.empty((flat.shape[0], k), dtype=np.int32)
    for r in range(flat.shape[0]):
        bits = flat[r].view(np.uint32)
        key = np.where(bits & np.uint32(0x80000000), ~bits, bits | np.uint32(0x80000000)).astype(np.uint32)
        prefix, pmask, remaining = np.uint32(0), np.uint32(0), k
        for shift, width in ((21, 11), (10, 11), (0, 10)):
            dmask = np.uint32((1 << width) - 1)
            sel = key[(key & pmask) == prefix]
            hist = np.bincount(((sel >> np.uint32(shift)) & dmask).astype(np.int64), minlength=1 << width)
            cum = 0
            for b in range((1 << width) - 1, -1, -1):
                if cum + hist[b] >= remaining:
                    prefix |= np.uint32(b) << np.uint32(shift)
                    remaining -= cum
                    break
                cum += int(hist[b])
            pmask |= dmask << np.uint32(shift)
        gt = key > prefix
        eq = key == prefix
        eq_rank = np.cumsum(eq) - eq
        inc = gt | (eq & (eq_rank < remaining))
        out[r] = np.nonzero(inc)[0].astype(np.int32)
    return out.reshape(*a.shape[:-1], k)
