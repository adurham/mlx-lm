# LOCAL ADDITION (not vendored). Builds the V4.1 model from an EXL3 checkpoint.
"""Build ``deepseek_v41.Model`` from an exllamav3-style EXL3 checkpoint.

Every projection that the checkpoint stores as a trellis group becomes an
``EXL3Linear``; the routed experts of each layer become one stacked
``EXL3SwitchGLU`` (optionally one rank's intermediate-width slice); plain
tensors (norms, gate, sinks, hc mixes, embed) load as weights. The engram
tables are read row-on-demand from the native release (never materialized).

Accounting is strict: every parameter left in the model tree must come from
the checkpoint, and every checkpoint group of a built layer must be consumed.
"""

from __future__ import annotations

import fnmatch
import json
import os
import sys
import time
from typing import Iterable

import numpy as np
import mlx.core as mx

from . import collective as _coll
import mlx.nn as nn
from mlx.utils import tree_flatten

from ..exl3.loader import Exl3Checkpoint, load_dense_linear, load_experts
from .config import ModelArgs
from .model import Block, Model

#: How a layer's routed experts are built. ``None`` (the default) is the stock all-resident stack: ``load_experts`` reads every expert of the layer into one
#: ``EXL3SwitchGLU``. A host process that serves the experts from NVMe through a small pool (exo's streaming lane) sets this to a callable
#: ``(ck, layer_id, rank, world) -> module`` whose result has ``EXL3SwitchGLU``'s ``__call__(x, indices)``; the dense weights, the shared expert and the DSpark draft MoE
#: (``build_mtp``) are built as before.
EXPERTS_FACTORY = None

_SKIP_PREFIXES = ("vision", "aligner.", "image_", "mtp.")


# Compile the small-batch EXL3 linear path: fuses the elementwise work around
# the trellis kernel (same ops, fewer launches).
_COMPILE_LIN = os.environ.get("DSV41_COMPILE_LIN", "1") == "1"


class Exl3Proj(nn.Module):
    """``EXL3Linear`` that keeps the caller's activation dtype."""

    def __init__(self, lin):
        super().__init__()
        self._lin = lin.release_source()
        self._fn = mx.compile(self._lin.__call__) if _COMPILE_LIN else self._lin

    def __call__(self, x: mx.array) -> mx.array:
        rows = x.size // x.shape[-1]
        fn = self._fn if rows <= 16 else self._lin
        return fn(x).astype(x.dtype)


class AffineProj(nn.Module):
    """EXL3 group re-encoded as MLX affine (``bits``/``group``), fp16 activations.

    Built from the EXL3 reconstruction, so it approximates the SAME weights;
    the added error is the affine rounding only."""

    def __init__(self, layer, bits: int, group: int):
        super().__init__()
        from ..exl3.reconstruct import reconstruct_public_mlx
        w = mx.contiguous(reconstruct_public_mlx(layer).T)       # [out, in] fp16
        self._set_weight(w, bits, group)

    @classmethod
    def from_weight(cls, w: mx.array, bits: int, group: int, *,
                    expect: tuple[int, int] | None = None) -> "AffineProj":
        """``AffineProj`` from an already-reconstructed fp16 ``[out, in]`` weight.

        ``w`` must already be ``[out, in]`` -- the layout ``__init__`` builds
        after its ``.T``. This is the affine half of a TP slice: the caller
        reconstructs the dense group, slices the fp16 weight on 128-wide block
        boundaries, and hands the slice here (see ``_dense_slice``). A weight
        still in ``[in, out]`` would quantize the wrong axis and pass silently
        whenever both dims are multiples of ``group``; pass ``expect=(out, in)``
        to pin the orientation so a transposed projection cannot pass.
        """
        self = cls.__new__(cls)
        nn.Module.__init__(self)
        self._set_weight(w, bits, group, expect=expect)
        return self

    def _set_weight(self, w: mx.array, bits: int, group: int, *,
                    expect: tuple[int, int] | None = None) -> None:
        if w.ndim != 2:
            raise ValueError(f"AffineProj: expected a 2-D [out, in] weight, got {w.shape}")
        if expect is not None and tuple(w.shape) != tuple(expect):
            raise ValueError(
                f"AffineProj: weight {tuple(w.shape)} != expected [out, in] "
                f"{tuple(expect)} -- a transposed projection cannot pass")
        w = mx.contiguous(w.astype(mx.float16))
        if w.shape[-1] % group:
            raise ValueError(
                f"AffineProj: in_features {w.shape[-1]} not divisible by group {group}")
        self._q = mx.quantize(w, group_size=group, bits=bits)
        mx.eval(self._q)
        # Release the fp16 reconstruct/transpose/slice intermediates. They stay
        # in MLX's buffer cache otherwise (measured ~1.5 GiB residue after one
        # layer's affine dense roster; exl3 leaves 0), inflating the rank's
        # footprint going into the load warmup (110-114.6 GB affine vs 105.5 GB
        # exl3 on the cluster, ROUND-Q1B). Affine-only: exl3 never builds this.
        mx.clear_cache()
        self._bits, self._group = bits, group
        self.out_features = w.shape[0]

    def __call__(self, x: mx.array) -> mx.array:
        wq, sc, bi = self._q
        y = mx.quantized_matmul(x.astype(mx.float16), wq, sc, bi, transpose=True,
                                group_size=self._group, bits=self._bits)
        return y.astype(x.dtype)


class Exl3GroupedProj(nn.Module):
    """Grouped block-diagonal projection: x [..., g, d_in] -> [..., g, d_out]."""

    def __init__(self, lins):
        super().__init__()
        self._lins = [lin.release_source() for lin in lins]

    def __call__(self, x: mx.array) -> mx.array:
        outs = [lin(x[..., g, :]) for g, lin in enumerate(self._lins)]
        return mx.stack(outs, axis=-2).astype(x.dtype)


class Exl3Experts(nn.Module):
    """``EXL3SwitchGLU`` with the port's ``SwitchGLU`` call convention."""

    def __init__(self, switch):
        super().__init__()
        self._sg = switch

    def __call__(self, x: mx.array, indices: mx.array) -> mx.array:
        squeeze = x.ndim == 2
        if squeeze:
            x = x[None]
        if indices.ndim == 2:
            indices = indices[None]
        y = self._sg(x.astype(mx.float16), indices)
        if y.ndim == 2:
            y = y.reshape(x.shape[0], x.shape[1], indices.shape[-1], -1)
        if squeeze:
            y = y[0]
        return y


class _Grouped(nn.Module):
    """Grouped block-diagonal projection over any per-group modules."""

    def __init__(self, mods):
        super().__init__()
        self._mods = list(mods)

    def __call__(self, x: mx.array) -> mx.array:
        outs = [m(x[..., g, :]) for g, m in enumerate(self._mods)]
        return mx.stack(outs, axis=-2).astype(x.dtype)


_ENGRAM_POOL = None

# Read shape for the engram tables (module read at import). DEFAULT "coarse"
# since 2026-10-02 (measured -10.3% 16K prefill, max|dlogit|=0; set
# DSV41_ENGRAM_READ=legacy to restore the old shape). "legacy" keeps the original per-row fan-out: one pool task
# per unique row for the weights and one for the scales -- 2*U tiny
# submit/result round trips per lookup (80 816 tasks for a 2048-row chunk at
# U = 40 408). "coarse" groups the rows into contiguous index slices and reads
# each slice with ONE task that loops its rows: 2*min(_ENGRAM_SLICES, U) tasks,
# same preads, same bytes. Root cause is the per-row granularity, not the I/O.
_ENGRAM_READ = os.environ.get("DSV41_ENGRAM_READ", "coarse")
_ENGRAM_SLICES = int(os.environ.get("DSV41_ENGRAM_SLICES", "64"))
#: decode / verify lookups read ~100 unique rows: 16 slices (32 pool tasks) measured fastest standalone (1.45 ms vs 1.85 ms at 64) and in situ (2.87 vs 3.14 ms); prefill keeps 64.
_ENGRAM_SLICES_SMALL = int(os.environ.get("DSV41_ENGRAM_SLICES_SMALL", "16"))
#: Deep-context PREFILL lookups read ~44K unique rows per table (x weight + scale = ~88K small preads) and the layer-1 lookup WAITS ~0.4 s for them: the 32-thread pool keeps 32 preads in flight (~350K reads/s on the
#: Studio SSD). DSV41_ENGRAM_POOL_WORKERS deepens that queue; DSV41_ENGRAM_ADVISE_PREFILL=1 (default off) first asks the kernel for every row of a big lookup (F_RDADVISE / posix_fadvise from 16 pool tasks queued
#: ahead of the reads) so the SSD works on all of them at once; DSV41_ENGRAM_PF_LOG=1 prints one "[ENGRAM-PF] ... wait_ms= age_ms= read_ms=" line per prefill lookup (wait = how long the layer stalled).
_ENGRAM_POOL_WORKERS = int(os.environ.get("DSV41_ENGRAM_POOL_WORKERS", "32") or 32)
_ADVISE_PREFILL = os.environ.get("DSV41_ENGRAM_ADVISE_PREFILL", "0") == "1"
_PF_LOG = os.environ.get("DSV41_ENGRAM_PF_LOG", "0") == "1"
#: DSV41_ENGRAM_CGATHER=1 (default OFF): each slice of the prefill row read runs its pread loop in C (a ctypes call releases the GIL for the whole slice) instead of Python's os.pread loop. The ~75K preads of a
#: 1.8K-row delta are bound by the interpreter, not the SSD (32 -> 96 pool workers changed nothing: ~6 us of GIL-held Python per row => 0.43 s read, 0.27-0.31 s of it a stall at layer 1). Same offsets, same bytes.
#: Needs a C compiler on the host (built once into ~/.cache/dsv41); any failure prints one line and falls back to the Python loop.
_CGATHER = os.environ.get("DSV41_ENGRAM_CGATHER", "0") == "1"
_CGATHER_SRC = r"""
#include <stdint.h>
#include <stddef.h>
#include <unistd.h>
int gather_rows(int fd, int64_t base, int64_t width, const int64_t *rows, int64_t lo, int64_t hi, uint8_t *out) {
    for (int64_t i = lo; i < hi; i++) {
        int64_t off = base + rows[i] * width;
        int64_t got = 0;
        while (got < width) {
            ssize_t r = pread(fd, out + i * width + got, (size_t)(width - got), (off_t)(off + got));
            if (r <= 0) return -1;
            got += r;
        }
    }
    return 0;
}
"""
_CGATHER_LIB = [None, False]            # (loaded library, already tried)


def _cgather_lib():
    if _CGATHER_LIB[1]:
        return _CGATHER_LIB[0]
    _CGATHER_LIB[1] = True
    try:
        import ctypes
        import hashlib
        import subprocess

        d = os.path.join(os.path.expanduser("~"), ".cache", "dsv41")
        os.makedirs(d, exist_ok=True)
        so = os.path.join(d, "engram_gather_%s.%s" % (hashlib.sha256(_CGATHER_SRC.encode()).hexdigest()[:12], "dylib" if sys.platform == "darwin" else "so"))
        if not os.path.exists(so):
            tmp = "%s.%d.tmp" % (so, os.getpid())
            subprocess.run(["cc", "-O2", "-shared", "-fPIC", "-x", "c", "-o", tmp, "-"], input=_CGATHER_SRC.encode(), check=True, capture_output=True, timeout=90)
            os.replace(tmp, so)
        lib = ctypes.CDLL(so)
        lib.gather_rows.argtypes = [ctypes.c_int, ctypes.c_int64, ctypes.c_int64, ctypes.c_void_p, ctypes.c_int64, ctypes.c_int64, ctypes.c_void_p]
        lib.gather_rows.restype = ctypes.c_int
        _CGATHER_LIB[0] = lib
    except Exception as e:  # noqa: BLE001 -- any failure: the Python loop
        print("[ENGRAM] C row gather unavailable (%s: %s): Python pread loop" % (type(e).__name__, str(e)[:160]), file=sys.stderr, flush=True)
    return _CGATHER_LIB[0]
#: DSV41_ENGRAM_NOCACHE=1 (default off): F_NOCACHE on the engram table file descriptors. A buffered 2 KB row read pulls a whole 16 KB page (and the 64 B scale read another one): ~37K rows x 2 x 16 KB = ~1.2 GB of page-ins per
#: prefill lookup (the measured 0.43-0.47 s read = ~2.6 GB/s); with F_NOCACHE the reads are device-block sized (no page-in amplification, no page-cache pollution on a lane that has no free memory).
_NOCACHE = os.environ.get("DSV41_ENGRAM_NOCACHE", "0") == "1"
_NOCACHE_DONE: set = set()


def _set_nocache(fd: int) -> None:
    if not _NOCACHE or fd in _NOCACHE_DONE:
        return
    _NOCACHE_DONE.add(fd)
    try:
        import fcntl

        fcntl.fcntl(fd, 48, 1)                         # F_NOCACHE (macOS sys/fcntl.h); other platforms reject it and keep buffered reads
    except Exception:  # noqa: BLE001
        pass


#: DSV41_ENGRAM_ADVISE=0 disables the advise + serial-pread read below. A decode-sized lookup (~100 unique rows) of the FIRST engram table (needed ~1 ms after its prefetch, so the read latency is
#: fully exposed) asks the kernel for every row up front (F_RDADVISE on macOS, posix_fadvise elsewhere: one cheap syscall per row, the SSD works on all of them at once) and then reads them
#: with plain preadv calls in the calling thread. Measured standalone on a cold 98 GB table: 0.93 ms vs 1.55 ms for the thread pool, and no pool-thread wake-ups / GIL hand-offs in situ.
_ENGRAM_ADVISE = os.environ.get("DSV41_ENGRAM_ADVISE", "1") == "1"
_ADVISE_MAX_ROWS = int(os.environ.get("DSV41_ENGRAM_ADVISE_MAX_ROWS", "512"))


def _make_advise():
    if sys.platform == "darwin":
        import fcntl
        import struct

        def adv(fd: int, off: int, ln: int) -> None:
            fcntl.fcntl(fd, 44, struct.pack("qi4x", off, ln))        # F_RDADVISE: struct radvisory { off_t ra_offset; int ra_count; }
        return adv
    if hasattr(os, "posix_fadvise"):
        def adv(fd: int, off: int, ln: int) -> None:
            os.posix_fadvise(fd, off, ln, os.POSIX_FADV_WILLNEED)
        return adv
    return None


_ADVISE = _make_advise()


#: Plain tensors loaded as fp32 (everything else keeps the checkpoint dtype).
#: DSV41_ENGRAM_WKV_F32 (default ON) adds ``engram.wkv.weight``: the checkpoint stores it as F16 [25600, 6144] (300 MiB per engram layer) while the activations are bf16, so every call
#: of ``x @ W.T`` made MLX promote the matmul to fp32 by casting the WHOLE weight into a fresh 600 MiB temporary (measured 4.0 ms per call at 4 rows, twice per round, plus the
#: 600 MiB buffer the first decode round creates afresh). Loading the weight as fp32 gives the identical product (the same fp32 matmul on the same values; bit-equality tested) at
#: 1.95 ms per call with no temporary, for +300 MiB resident per engram layer.
_ENGRAM_WKV_F32 = os.environ.get("DSV41_ENGRAM_WKV_F32", "1") == "1"
_FP32_PLAIN = ("norm.weight", "attn_sink", "hc_", "gate.bias", "q_weight", "k_weight") + (("engram.wkv.weight",) if _ENGRAM_WKV_F32 else ())
#: DSV41_ENGRAM_WKV_TP=1 (default OFF): tensor-parallel split of ``engram.wkv`` (the [4, 6144] x [6144, 25600] fp32 GEMV each engram layer otherwise runs IN FULL on every rank,
#: ~1.95 ms per call, memory-bound). With world > 1 and a TP group, rank r keeps of every output group g (hc key copies + the value) the rows [g*dim + r*H, g*dim + (r+1)*H), H = dim // world
#: (``engram.wkv_tp_row_ranges``): half the weight bytes per rank at world 2 (-315 MB per engram layer), sliced in the checkpoint dtype BEFORE the fp32 cast. ``Engram`` then all-sums the partial
#: reductions and gathers the output (``Engram._tp_tail``; DSV41_ENGRAM_WKV_TP_GATHER=out|value picks the gather). Unset, world 1 or no group: the module is built exactly as before.
_ENGRAM_WKV_TP = os.environ.get("DSV41_ENGRAM_WKV_TP", "0") == "1"


def _engram_wkv_tp_slice(ck: Exl3Checkpoint, name: str, dtype, args: ModelArgs, rank: int, world: int) -> mx.array:
    """This rank's rows of ``engram.wkv.weight`` (DSV41_ENGRAM_WKV_TP), sliced in the checkpoint dtype and only then cast to ``dtype`` (the full fp32 weight is never built)."""
    from .engram import slice_wkv_rows
    a = mx.array(slice_wkv_rows(ck.np(name), args.hc_mult, args.dim, rank, world))
    return a.astype(dtype) if dtype is not None and a.dtype != dtype else a


def _engram_pool():
    global _ENGRAM_POOL
    if _ENGRAM_POOL is None:
        from concurrent.futures import ThreadPoolExecutor
        _ENGRAM_POOL = ThreadPoolExecutor(max_workers=max(1, _ENGRAM_POOL_WORKERS), thread_name_prefix="engram")
    return _ENGRAM_POOL


class Exl3FusedGroup:
    """Several EXL3 projections evaluated by ONE trellis GEMM launch.

    Members share the input shape (and usually the input array). Their
    trellises are concatenated along out-tiles; each member keeps its own
    input rotation (``suh``) through the kernel's stacked-xh ``tile_sub`` map
    and its own output rotation (``svh``, blockwise so concatenation is exact).
    Used for rows <= 16 (decode / verify); larger batches use the members'
    own ``EXL3Linear`` (prefill paths)."""

    def __init__(self, lins):
        from ..exl3 import gemv_metal as G
        from ..exl3.layer_state import _had_fn
        self._G, self._had = G, _had_fn
        self.lins = list(lins)
        rts = [lin._rt for lin in self.lins]
        self.k, self.cb = rts[0].k, rts[0].cb
        self.in_f = self.lins[0].in_features
        self.outs = [lin.out_features for lin in self.lins]
        self.trellis = mx.concatenate([rt.trellis for rt in rts], axis=1)
        self.suh = mx.stack([rt.suh.astype(mx.float16) for rt in rts])     # [n, in]
        self.svh = mx.concatenate([rt.svh.astype(mx.float16) for rt in rts])
        self.tile_sub = mx.array(np.concatenate(
            [np.full(o // 16, i, np.uint32) for i, o in enumerate(self.outs)]))
        self.bounds = np.cumsum([0] + self.outs)
        mx.eval(self.trellis, self.suh, self.svh, self.tile_sub)
        self._x_key = None
        self._ys = None
        self._run = mx.compile(self._run_stacked) if _COMPILE_LIN else self._run_stacked

    @staticmethod
    def compatible(lins) -> bool:
        rts = [lin._rt for lin in lins]
        r0 = rts[0]
        return all(rt.k == r0.k and rt.cb == r0.cb and rt.suh is not None
                   and rt.svh is not None and rt.bias is None
                   and rt.trellis.shape[0] == r0.trellis.shape[0]
                   and rt.trellis.shape[2] == r0.trellis.shape[2]
                   and lin.out_features % 128 == 0 for rt, lin in zip(rts, lins))

    def run_stacked(self, xs: mx.array) -> mx.array:
        return self._run(xs)

    def _run_stacked(self, xs: mx.array) -> mx.array:
        """xs [rows, n, in] (member i reads xs[:, i]) -> [rows, sum(outs)] fp16."""
        rows, n, d = xs.shape
        xh = self._had("pre_scaled")(xs.reshape(rows * n, d),
                                     mx.tile(self.suh, (rows, 1)).reshape(rows * n, d))
        y = self._G.inner_gem_fused_mlx(xh.reshape(rows, n, d), self.trellis,
                                        self.k, self.cb, self.tile_sub)
        return self._had("post_scaled")(y.astype(mx.float16), self.svh)

    def member_out(self, i: int, x: mx.array, lin):
        rows = x.size // x.shape[-1]
        if rows > 16:
            return lin(x)
        if self._x_key is not x:
            x2 = x.reshape(rows, 1, x.shape[-1])
            xs = mx.broadcast_to(x2, (rows, len(self.lins), x.shape[-1]))
            self._ys = self.run_stacked(xs)
            self._x_key = x
        a, b = int(self.bounds[i]), int(self.bounds[i + 1])
        return self._ys[:, a:b].reshape(x.shape[:-1] + (b - a,))


class Exl3Member(nn.Module):
    def __init__(self, group: Exl3FusedGroup, i: int):
        super().__init__()
        self._g, self._i = group, i
        self._lin = group.lins[i]
        self.out_features = group.outs[i]

    def __call__(self, x: mx.array) -> mx.array:
        return self._g.member_out(self._i, x, self._lin).astype(x.dtype)


class Exl3GroupedStack(nn.Module):
    """Grouped block-diagonal wo_a: x [..., g, d_in] -> [..., g, d_out], one launch."""

    def __init__(self, group: Exl3FusedGroup):
        super().__init__()
        self._g = group

    def __call__(self, x: mx.array) -> mx.array:
        g = self._g
        rows = x.size // (x.shape[-1] * x.shape[-2])
        if rows > 16:
            outs = [lin(x[..., i, :]) for i, lin in enumerate(g.lins)]
            return mx.stack(outs, axis=-2).astype(x.dtype)
        y = g.run_stacked(x.reshape(rows, x.shape[-2], x.shape[-1]))
        return y.reshape(x.shape[:-2] + (len(g.lins), g.outs[0])).astype(x.dtype)


# ---------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------
# Affine dense mode (DSV41_DENSE=affineN, the lane's default) -- the launch diet the EXL3 path already has.
#
# Every dense projection of an affine build is an ``AffineProj``: cast to fp16, ONE ``quantized_matmul``, cast back = 3 launches, and the grouped ``wo_a`` is a Python loop of them (4 groups per rank in the body,
# 8 in the draft head: 4 launches per group + a stack). ``_fuse_block`` (below) only ran for ``DENSE_MODE == "exl3"``, so on the affine lane the same-input projections (wq_a + wkv + the compressor's wkv / wgate;
# wq_b + the indexer's wq_b; the shared expert's w1 + w3) each paid their own cast / matmul / cast, and wo_a paid 4g + 1. A decode round launches ~9.6K dispatches and a tiny dependent one costs ~5-8 us on
# the critical path (the uncensor hook's 310 tiny ops measure 5.0 ms), so each one removed is worth that.
#
# DSV41_AFFINE_FUSE=1 (default OFF): (a) same-input members share ONE cast, ONE quantized_matmul over their out-dim-concatenated weights and ONE cast back; (b) wo_a is ONE ``gather_qmm`` (batch = groups). Only for
# rows <= 16 (decode / verify / draft); prefill keeps the members' own calls. Bit-identical by construction: a quantized_matmul computes every output column from its own weight row with the same K reduction
# whatever N is (``_affine_same_kernel`` only fuses members that run the same kernel variant alone and fused), and the members' weights become zero-copy row slices of the fused arrays, so memory does not grow.
# ---------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------
_AFFINE_FUSE = os.environ.get("DSV41_AFFINE_FUSE", "0") == "1"
_AFFINE_ROWS = 16


def _affine_k(m) -> int:
    """In-features of an ``AffineProj`` (its packed weight holds ``32 // bits`` values per uint32)."""
    return int(m._q[0].shape[-1]) * 32 // int(m._bits)


def _affine_same_kernel(members) -> bool:
    """True when the fused ``quantized_matmul`` runs the SAME Metal kernel variant as each member alone: one (bits, group, K), K % 512 == 0 and every out-dim % 8 == 0 (``qmv_fast``'s contract, so the
    members are not on the slower general ``qmv`` while the fused matrix is on ``qmv_fast``)."""
    m0 = members[0]
    k = _affine_k(m0)
    return k % 512 == 0 and all(
        m._bits == m0._bits and m._group == m0._group and _affine_k(m) == k and int(m.out_features) % 8 == 0 for m in members)


class AffineFusedGroup:
    """Several same-input ``AffineProj`` evaluated by ONE ``quantized_matmul`` for rows <= 16 (the affine twin of ``Exl3FusedGroup``).

    The concatenated (weight, scales, biases) are the master copy; every member's ``_q`` is re-pointed at a zero-copy row slice of them and the members' old buffers are released with their last reference.
    ``member_out`` computes the whole group on the first member's call for an input array and serves the other members' slices from the cache (keyed by the input array's IDENTITY: the model passes the same
    ``x`` to every member of a group)."""

    def __init__(self, members) -> None:
        m0 = members[0]
        self.members = list(members)
        self.bits, self.group = m0._bits, m0._group
        w = mx.concatenate([m._q[0] for m in members], axis=0)
        s = mx.concatenate([m._q[1] for m in members], axis=0)
        b = mx.concatenate([m._q[2] for m in members], axis=0)
        mx.eval(w, s, b)
        self.q = (w, s, b)
        self.bounds = [0]
        for m in members:
            self.bounds.append(self.bounds[-1] + int(m.out_features))
        for i, m in enumerate(self.members):
            a, c = self.bounds[i], self.bounds[i + 1]
            m._q = (w[a:c], s[a:c], b[a:c])
        mx.eval(*[t for m in self.members for t in m._q])
        self._x_key = None
        self._y = None

    def member_out(self, i: int, x: mx.array, member) -> mx.array:
        if x.size // x.shape[-1] > _AFFINE_ROWS:
            return member(x)
        if self._x_key is not x:
            y = mx.quantized_matmul(x.astype(mx.float16), *self.q, transpose=True, group_size=self.group, bits=self.bits)
            self._y = y.astype(x.dtype)
            self._x_key = x
        return self._y[..., self.bounds[i]:self.bounds[i + 1]]


class AffineMember(nn.Module):
    """One projection of an ``AffineFusedGroup`` (what ``_fuse_block_affine`` puts where the ``AffineProj`` was)."""

    def __init__(self, group: AffineFusedGroup, i: int) -> None:
        super().__init__()
        self._g, self._i = group, i
        self._lin = group.members[i]
        self.out_features = int(self._lin.out_features)

    def __call__(self, x: mx.array) -> mx.array:
        return self._g.member_out(self._i, x, self._lin)


def _affine_grouped_ok(mods) -> bool:
    m0 = mods[0]
    shape = tuple(m0._q[0].shape)
    return len(mods) >= 2 and all(m._bits == m0._bits and m._group == m0._group and tuple(m._q[0].shape) == shape for m in mods)


#: rows up to which the batched wo_a is BIT-IDENTICAL to the per-group loop on Metal (probed on a Studio, 24 dtype x row cases: ``quantized_matmul`` over stacked weights [g, N, K'] differs from the loop by exactly 0
#: for rows 1-8 and only at 16, where the kernel family changes; ``gather_qmm`` differs in 20 of the 24, so it is NOT used). Decode / verify / draft are 1-5 rows.
_AFFINE_GROUPED_ROWS = 8


class AffineGroupedProj(nn.Module):
    """Grouped block-diagonal ``wo_a`` over ``AffineProj`` members as ONE batched ``quantized_matmul`` (batch = groups) for rows <= 8: x [..., g, d_in] -> [..., g, d_out]. The members' own weights become views of the
    stacked tensors, so everything above 8 rows (prefill) loops over them exactly as ``_Grouped`` does. 3 launches (strided cast-in, matmul, strided cast-out) instead of 4g + 1."""

    def __init__(self, mods) -> None:
        super().__init__()
        self._mods = list(mods)
        self._bits, self._group = mods[0]._bits, mods[0]._group
        w = mx.stack([m._q[0] for m in mods])
        s = mx.stack([m._q[1] for m in mods])
        b = mx.stack([m._q[2] for m in mods])
        mx.eval(w, s, b)
        self._stack = (w, s, b)
        for i, m in enumerate(self._mods):
            m._q = (w[i], s[i], b[i])
        mx.eval(*[t for m in self._mods for t in m._q])

    def __call__(self, x: mx.array) -> mx.array:
        g, d = int(x.shape[-2]), int(x.shape[-1])
        rows = x.size // (g * d)
        if rows > _AFFINE_GROUPED_ROWS or g != len(self._mods):
            outs = [m(x[..., i, :]) for i, m in enumerate(self._mods)]
            return mx.stack(outs, axis=-2).astype(x.dtype)
        xb = x.reshape(rows, g, d).transpose(1, 0, 2).astype(mx.float16)                       # [g, rows, d_in]
        y = mx.quantized_matmul(xb, *self._stack, transpose=True, group_size=self._group, bits=self._bits)   # [g, rows, d_out]
        return y.transpose(1, 0, 2).reshape(x.shape[:-1] + (int(y.shape[-1]),)).astype(x.dtype)


_FUSE_GROUPS = os.environ.get("DSV41_FUSE_GROUPS", "1") == "1"
_GROUPS = (
    ("attn.wq_a", "attn.wkv", "attn.compressor.wkv", "attn.compressor.wgate"),
    ("attn.wq_b", "attn.indexer.wq_b"),
    ("ffn.shared_experts.w1", "ffn.shared_experts.w3"),
)


def _fuse_block(blk: nn.Module, pre: str, ck: Exl3Checkpoint) -> int:
    """Replace same-input EXL3 projections with fused-group members."""
    n = 0

    def get(path):
        obj = blk
        for p in path.split("."):
            obj = getattr(obj, p, None)
            if obj is None:
                return None
        return obj

    for names in _GROUPS:
        present = [(nm, get(nm)) for nm in names]
        present = [(nm, m) for nm, m in present if isinstance(m, Exl3Proj)]
        by_k: dict = {}
        for nm, m in present:
            by_k.setdefault((m._lin._rt.k, m._lin.in_features), []).append((nm, m))
        for members in by_k.values():
            if len(members) < 2 or not Exl3FusedGroup.compatible([m._lin for _, m in members]):
                continue
            grp = Exl3FusedGroup([m._lin for _, m in members])
            for i, (nm, _) in enumerate(members):
                _set(blk, nm, Exl3Member(grp, i))
            n += len(members)
    wo = getattr(blk.attn, "wo_a", None)
    if isinstance(wo, _Grouped) and all(isinstance(m, Exl3Proj) for m in wo._mods):
        lins = [m._lin for m in wo._mods]
        if Exl3FusedGroup.compatible(lins):
            blk.attn.wo_a = Exl3GroupedStack(Exl3FusedGroup(lins))
            n += len(lins)
    return n


def _fuse_block_affine(blk: nn.Module) -> int:
    """The affine twin of ``_fuse_block`` (``DSV41_AFFINE_FUSE=1``): same-input ``AffineProj`` members share one quantized_matmul, ``wo_a`` becomes one ``gather_qmm``. Returns the number of projections
    folded (0 = nothing eligible). Members that would not run the same kernel variant fused as alone stay as they are."""
    n = 0

    def get(path):
        obj = blk
        for p in path.split("."):
            obj = getattr(obj, p, None)
            if obj is None:
                return None
        return obj

    for names in _GROUPS:
        present = [(nm, get(nm)) for nm in names]
        present = [(nm, m) for nm, m in present if isinstance(m, AffineProj)]
        by_k: dict = {}
        for nm, m in present:
            by_k.setdefault((m._bits, m._group, _affine_k(m)), []).append((nm, m))
        for members in by_k.values():
            if len(members) < 2 or not _affine_same_kernel([m for _, m in members]):
                continue
            grp = AffineFusedGroup([m for _, m in members])
            for i, (nm, _) in enumerate(members):
                _set(blk, nm, AffineMember(grp, i))
            n += len(members)
    attn = getattr(blk, "attn", None)
    wo = getattr(attn, "wo_a", None)
    if isinstance(wo, _Grouped) and wo._mods and all(isinstance(m, AffineProj) for m in wo._mods) and _affine_grouped_ok(wo._mods):
        attn.wo_a = AffineGroupedProj(wo._mods)
        n += len(wo._mods)
    _AFFINE_FOLDED[0] += n
    _AFFINE_FOLDED[1] += 1 if n else 0
    return n


#: [projections folded, blocks touched] since process start: the engagement counter of DSV41_AFFINE_FUSE, printed once by ``build_mtp`` (the last thing the loader builds) so a lane arm can prove the flag reached the runner.
_AFFINE_FOLDED = [0, 0]


def _block_bounds(n: int, rank: int, world: int, label: str, key: str) -> tuple[int, int]:
    """Rank's ``[a, b)`` slice of ``n`` 16-wide tiles, on 128-wide blocks.

    The single geometry shared by the trellis slice (:func:`_slice_dense`) and
    the post-reconstruction weight slice (:func:`_slice_weight`): each rank
    owns an integer number of 128-wide blocks, so the blockwise Hadamard
    rotations AND the affine groups (size 64) never straddle a slice boundary.
    """
    if n % (8 * world):
        raise ValueError(f"{key}: {label} {n} not divisible into 128-blocks x {world}")
    return rank * n // world, (rank + 1) * n // world


def _slice_dense(layer, *, axis: str, rank: int, world: int):
    """One rank's slice of a dense EXL3 group, on 128-wide Hadamard blocks
    (exact: the rotations are blockwise). axis="out" slices the output
    features, axis="in" slices the input features."""
    from ..exl3.ref.layer import EXL3Layer
    t = layer.trellis
    if axis == "out":
        a, b = _block_bounds(t.shape[1], rank, world, "out_tiles", layer.key)
        return EXL3Layer(key=f"{layer.key}#out{rank}/{world}", in_features=layer.in_features,
                         out_features=(b - a) * 16, k=layer.k, trellis=np.ascontiguousarray(t[:, a:b]),
                         suh=layer.suh, svh=layer.svh[a * 16:b * 16], mul1=layer.mul1)
    a, b = _block_bounds(t.shape[0], rank, world, "in_tiles", layer.key)
    return EXL3Layer(key=f"{layer.key}#in{rank}/{world}", in_features=(b - a) * 16,
                     out_features=layer.out_features, k=layer.k, trellis=np.ascontiguousarray(t[a:b]),
                     suh=layer.suh[a * 16:b * 16], svh=layer.svh, mul1=layer.mul1)


def _slice_weight(layer, *, axis: str, rank: int, world: int) -> mx.array:
    """One rank's fp16 ``[out, in]`` slice of a dense group, sliced AFTER the
    reconstruction instead of on the trellis (the affine path). The Hadamard
    rotations are blockwise on 128-wide blocks, so a block-boundary slice
    commutes with the reconstruction: this weight equals
    ``reconstruct_public_mlx(_slice_dense(layer, ...))``. axis="out" slices the
    output features, axis="in" the input features."""
    from ..exl3.reconstruct import reconstruct_public_mlx
    w = reconstruct_public_mlx(layer)                        # [in, out] fp16
    # Orientation guard: reconstruct_public_mlx returns [in, out]; assert it
    # against the layer's own metadata so a transposed weight cannot be sliced
    # along the wrong axis and pass silently.
    if tuple(w.shape) != (layer.in_features, layer.out_features):
        raise ValueError(
            f"{layer.key}: reconstruct gave {tuple(w.shape)}, expected [in, out] "
            f"({layer.in_features}, {layer.out_features})")
    w = mx.contiguous(w.T)                                   # [out, in]
    if axis == "out":
        a, b = _block_bounds(layer.out_features // 16, rank, world, "out_tiles", layer.key)
        return mx.contiguous(w[a * 16:b * 16])
    a, b = _block_bounds(layer.in_features // 16, rank, world, "in_tiles", layer.key)
    return mx.contiguous(w[:, a * 16:b * 16])


def _dense_slice(ck: Exl3Checkpoint, name: str, *, axis: str, rank: int, world: int):
    """One rank's TP slice of dense group ``name``, in the resolved policy
    format: the trellis slice re-wrapped as an ``EXL3Linear`` (exl3), or the
    reconstructed fp16 weight sliced on the same 128-wide block boundaries and
    affine-quantized (affineN)."""
    from ..exl3.loader import load_dense_layer
    lay = load_dense_layer(ck, name)
    kind, bits, group = _resolve_dense_mode(name, _DENSE_POLICY, DENSE_MODE)
    if kind == "affine":
        assert bits is not None and group is not None
        w = _slice_weight(lay, axis=axis, rank=rank, world=world)
        expect = ((w.shape[0], lay.in_features) if axis == "out"
                  else (lay.out_features, w.shape[1]))
        return AffineProj.from_weight(w, bits, group, expect=expect)
    from ..exl3 import EXL3Linear
    return Exl3Proj(EXL3Linear(_slice_dense(lay, axis=axis, rank=rank, world=world)))


class ShardedHead(nn.Module):
    """Vocab-sharded head: each rank computes its slice of the logits and
    writes it into a zero row of full width; one all_sum rebuilds the full row
    (adding zeros is exact, so values equal the full head's). all_sum is used
    instead of all_gather because the JACCL mesh all_gather rejects this size."""

    def __init__(self, lin, group, rank: int, world: int, vocab: int):
        super().__init__()
        self._p = Exl3Proj(lin)
        self._group = group
        self._rank, self._world = rank, world
        self._lo = rank * (vocab // world)
        self._vocab = vocab

    def local(self, h: mx.array) -> mx.array:
        """This rank's vocab slice of the logits, fp32."""
        return self._p(h).astype(mx.float32)

    def combine_argmax(self, y: mx.array) -> mx.array:
        """Exact global argmax from per-rank slices: each rank contributes its
        (max, index) pair; ties go to the lowest vocab index, same as
        ``mx.argmax`` over the full row."""
        shp = y.shape[:-1]
        flat = y.reshape(-1, y.shape[-1])
        pair = mx.stack([mx.max(flat, axis=-1),
                         mx.argmax(flat, axis=-1).astype(mx.float32) + self._lo], axis=-1)
        buf = mx.pad(pair[None], [(self._rank, self._world - self._rank - 1), (0, 0), (0, 0)])
        allp = _coll.all_sum(buf, group=self._group)          # [world, rows, 2]
        best = mx.argmax(allp[..., 0], axis=0)                          # first max = lowest idx
        idx = mx.take_along_axis(allp[..., 1], best[None], axis=0)[0]
        return idx.astype(mx.int32).reshape(shp)

    def argmax(self, h: mx.array) -> mx.array:
        return self.combine_argmax(self.local(h))

    def topk_logprobs(self, h: mx.array, k: int):
        """Exact greedy ids + log-probs (selected and top-k), one small all_sum."""
        from . import logprobs as _lp
        y = self.local(h)
        shp = y.shape[:-1]
        buf = _lp.local_buffer(y.reshape(-1, y.shape[-1]), k, self._lo)
        buf = mx.pad(buf[None], [(self._rank, self._world - self._rank - 1), (0, 0), (0, 0)])
        ids, sel, top_ids, top_lp = _lp.combine(_coll.all_sum(buf, group=self._group), k)
        kk = top_ids.shape[-1]
        return ids.reshape(shp), {"selected": sel.reshape(shp),
                                  "top_ids": top_ids.reshape(*shp, kk),
                                  "top_logprobs": top_lp.reshape(*shp, kk)}

    def __call__(self, h: mx.array) -> mx.array:
        y = self._p(h).astype(mx.float32)
        w = y.shape[-1]
        pad = [(0, 0)] * (y.ndim - 1) + [(self._lo, self._vocab - self._lo - w)]
        return _coll.all_sum(mx.pad(y, pad), group=self._group)


#: DSV41_ENGRAM_STATS=N: every N lookups per table log how long the model WAITED for the row read (``wait_ms``: >0 means the SSD / pool read was not finished when the layer
#: needed it, and the GPU pipeline stalls for that long) and how old the prefetch was. 0 = off.
_ENGRAM_STATS = int(os.environ.get("DSV41_ENGRAM_STATS", "0") or 0)
#: DSV41_ENGRAM_AB=5000,200,50 (profiling): python thread switch interval arms in microseconds, rotated every 8 decode forwards (ABAB blocks inside one run), stats kept
#: per arm. The engram reads run on pool threads that need the GIL after every pread while the main thread is busy building the graph; a long switch interval makes them wait.
_ENGRAM_AB = [tuple(int(v) for v in x.split(":")) if ":" in x else (int(x), 0) for x in os.environ.get("DSV41_ENGRAM_AB", "").split(",") if x.strip()]
#: DSV41_SWITCH_US=N: set the interpreter switch interval to N microseconds for the whole process (default Python: 5000).
_SWITCH_US = int(os.environ.get("DSV41_SWITCH_US", "0") or 0)
if _SWITCH_US > 0:
    sys.setswitchinterval(_SWITCH_US * 1e-6)
_AB: dict = {"n": 0, "arm": 0, "leader": None}


def _ab_tick(leader_name: str) -> None:
    """Advance the A/B arm once per decode forward (the first table to prefetch is the leader)."""
    if _AB["leader"] is None:
        _AB["leader"] = leader_name
    if leader_name != _AB["leader"]:
        return
    n = _AB["n"]
    _AB["n"] = n + 1
    arm = (n // 8) % len(_ENGRAM_AB)
    if n == 0 or arm != _AB["arm"]:
        us, sl = _ENGRAM_AB[arm]
        sys.setswitchinterval(us * 1e-6)
        if sl:
            global _ENGRAM_SLICES_SMALL
            _ENGRAM_SLICES_SMALL = sl
    _AB["arm"] = arm
_SHARD_SHARED = os.environ.get("DSV41_TP_SHARED", "1") == "1"
_SHARD_ATTN = os.environ.get("DSV41_TP_ATTN", "1") == "1"
_DRAFT_SHARD = os.environ.get("DSV41_DRAFT_SHARD", "1") == "1"
_SHARD_HEAD = os.environ.get("DSV41_TP_HEAD", "1") == "1"


class LazyEngramTable(nn.Module):
    """Row-on-demand reader for one fp8 engram table of the native release.

    Rows are read with parallel preads (the GIL is released during I/O), and
    ``prefetch`` starts the reads as soon as the token ids are known, so the
    SSD latency overlaps the layers that run before this one."""

    def __init__(self, native: Exl3Checkpoint, layer_id: int):
        super().__init__()
        self._ck = native
        self._w = f"layers.{layer_id}.engram.embed.weight"
        self._s = f"layers.{layer_id}.engram.embed.scale"
        rows, dim = native.header(self._w)["shape"]
        self._dim = dim
        self._pending = None            # (key bytes, uniq, future)

    def _loc(self, name: str):
        sh = self._ck._shard(name)
        ent = sh.header[name]
        fd = sh._open()
        _set_nocache(fd)
        return fd, sh.base + ent["data_offsets"][0], ent["shape"][1]

    def _read(self, uniq: np.ndarray):
        fw, bw, ww = self._loc(self._w)
        fs, bs, ws = self._loc(self._s)
        pool = _engram_pool()
        n = len(uniq)
        if _ENGRAM_READ != "coarse":
            # legacy shape: one pool task PER ROW per tensor (2*n tasks), each
            # result joined one by one -- the per-task Python overhead this
            # branch exists to avoid.
            fut_w = [pool.submit(os.pread, fw, ww, bw + int(r) * ww) for r in uniq]
            fut_s = [pool.submit(os.pread, fs, ws, bs + int(r) * ws) for r in uniq]
            w = np.frombuffer(b"".join(f.result() for f in fut_w), np.uint8).reshape(n, ww)
            sc = np.frombuffer(b"".join(f.result() for f in fut_s), np.uint8).reshape(n, ws)
            return w, sc
        # coarse shape: the rows are split into min(_ENGRAM_SLICES, n) contiguous
        # index slices; each slice is read by ONE task looping its rows into a
        # preallocated bytearray. Same preads, same offsets, same bytes.
        if n and _CGATHER and (lib := _cgather_lib()) is not None:
            uq = np.ascontiguousarray(uniq, dtype=np.int64)
            wo = np.empty((n, ww), np.uint8)
            so = np.empty((n, ws), np.uint8)
            k = max(1, min(_ENGRAM_SLICES_SMALL if n <= 512 else _ENGRAM_SLICES, n))
            step = -(-n // k)

            def cslurp(lo: int, hi: int, fd: int, base: int, width: int, out: np.ndarray) -> None:
                if lib.gather_rows(fd, base, width, uq.ctypes.data, lo, hi, out.ctypes.data) != 0:
                    raise OSError("short read of engram rows [%d, %d)" % (lo, hi))

            futs = [pool.submit(cslurp, i * step, min((i + 1) * step, n), fw, bw, ww, wo) for i in range(k)]
            futs += [pool.submit(cslurp, i * step, min((i + 1) * step, n), fs, bs, ws, so) for i in range(k)]
            for f in futs:
                f.result()
            return wo, so
        wb = bytearray(n * ww)
        sb = bytearray(n * ws)
        if n:
            k = max(1, min(_ENGRAM_SLICES_SMALL if n <= 512 else _ENGRAM_SLICES, n))
            step = -(-n // k)

            def slurp(lo: int, hi: int, fd: int, base: int, width: int, mv) -> None:
                for i in range(lo, hi):
                    mv[i * width:(i + 1) * width] = os.pread(
                        fd, width, base + int(uniq[i]) * width)

            futs = [pool.submit(slurp, i * step, min((i + 1) * step, n),
                                fw, bw, ww, memoryview(wb))
                    for i in range(k)]
            futs += [pool.submit(slurp, i * step, min((i + 1) * step, n),
                                 fs, bs, ws, memoryview(sb))
                     for i in range(k)]
            for f in futs:
                f.result()
        # bytes() keeps the read-only flag the legacy join produced
        w = np.frombuffer(bytes(wb), np.uint8).reshape(n, ww)
        sc = np.frombuffer(bytes(sb), np.uint8).reshape(n, ws)
        return w, sc

    def _advise_rows(self, uniq: np.ndarray) -> bool:
        """Ask the kernel for every row of both tensors now. False (nothing done) when the platform call is missing or fails."""
        if _ADVISE is None:
            return False
        fw, bw, ww = self._loc(self._w)
        fs, bs, ws = self._loc(self._s)
        try:
            for r in uniq.tolist():
                _ADVISE(fw, bw + r * ww, ww)
                _ADVISE(fs, bs + r * ws, ws)
        except OSError:
            return False
        return True

    def _advise_slice(self, uniq: np.ndarray, lo: int, hi: int) -> None:
        """Ask the kernel for rows ``uniq[lo:hi]`` of both tensors (best effort: an error just ends the slice)."""
        fw, bw, ww = self._loc(self._w)
        fs, bs, ws = self._loc(self._s)
        try:
            for r in uniq[lo:hi].tolist():
                _ADVISE(fw, bw + r * ww, ww)
                _ADVISE(fs, bs + r * ws, ws)
        except OSError:
            pass

    def _read_serial(self, uniq: np.ndarray):
        """The rows with plain preadv calls in the calling thread (after ``_advise_rows`` the pages are on their way / already resident)."""
        fw, bw, ww = self._loc(self._w)
        fs, bs, ws = self._loc(self._s)
        n = len(uniq)
        w = np.empty((n, ww), np.uint8)
        s = np.empty((n, ws), np.uint8)
        mw, ms = memoryview(w), memoryview(s)
        for i, r in enumerate(uniq.tolist()):
            if os.preadv(fw, [mw[i:i + 1]], bw + r * ww) != ww or os.preadv(fs, [ms[i:i + 1]], bs + r * ws) != ws:
                raise OSError("short read of engram row %d" % r)
        return w, s

    def _timed_read(self, uniq: np.ndarray):
        r = self._read(uniq)
        self._t_done = time.perf_counter()
        return r

    def prefetch(self, indices, urgent: bool = False) -> None:
        """Start reading the rows ``indices`` will need. ``urgent``: the lookup follows almost immediately (the first table of a decode forward), so a decode-sized one is read
        with advise + serial preadv in the calling thread instead of on the pool."""
        idx = np.asarray(indices, dtype=np.int64)
        uniq = np.unique(idx.reshape(-1))
        if _ENGRAM_AB and idx.shape[1] <= 16:
            _ab_tick(self._w)
        self._arm = _AB["arm"] if (_ENGRAM_AB and idx.shape[1] <= 16) else -1
        self._t_prefetch = time.perf_counter()
        if urgent and _ENGRAM_ADVISE and idx.shape[1] <= 16 and len(uniq) <= _ADVISE_MAX_ROWS and self._advise_rows(uniq):
            self._pending = (idx.tobytes(), uniq, None)          # no future: __call__ reads the (advised) rows itself
            return
        pool = _engram_pool()
        if _ADVISE_PREFILL and _ADVISE is not None and len(uniq) > _ADVISE_MAX_ROWS:
            k = min(16, len(uniq))
            step = -(-len(uniq) // k)
            for i in range(k):
                pool.submit(self._advise_slice, uniq, i * step, min((i + 1) * step, len(uniq)))
        self._pending = (idx.tobytes(), uniq, pool.submit(self._timed_read, uniq))

    def __call__(self, indices) -> mx.array:
        idx = np.asarray(indices, dtype=np.int64)
        flat = idx.reshape(-1)
        pend, self._pending = self._pending, None
        if _ENGRAM_STATS or _PF_LOG:
            t_call = time.perf_counter()
        pf = None
        if pend is not None and pend[0] == idx.tobytes():
            uniq = pend[1]
            if pend[2] is None:
                w_np, s_np = self._read_serial(uniq)
                self._t_done = time.perf_counter()
                kind = "adv"
            else:
                if _ENGRAM_STATS or _PF_LOG:
                    done = pend[2].done()
                (w_np, s_np) = pend[2].result()
                kind = "pend_done" if (_ENGRAM_STATS and done) else "pend_wait"
                if _PF_LOG and idx.shape[1] > 16:
                    pf = (int(done), (time.perf_counter() - t_call) * 1e3, (t_call - self._t_prefetch) * 1e3, (self._t_done - self._t_prefetch) * 1e3)
        else:
            uniq = np.unique(flat)
            w_np, s_np = self._read(uniq)
            kind = "sync"
        if pf is not None:
            print("[ENGRAM-PF] %s rows=%d n=%d done=%d wait_ms=%.1f age_ms=%.1f read_ms=%.1f" % ((self._w, len(uniq), idx.shape[1]) + pf), file=sys.stderr, flush=True)
        if _ENGRAM_STATS and idx.shape[1] <= 16:
            arm = getattr(self, "_arm", -1)
            sts = self.__dict__.setdefault("_stats", {})
            st = sts.setdefault(arm, {"calls": 0, "pend_done": 0, "pend_wait": 0, "sync": 0, "adv": 0, "wait_ms": 0.0, "age_ms": 0.0, "read_ms": 0.0, "rows": 0, "hit": 0})
            st["calls"] += 1
            st[kind] += 1
            st["wait_ms"] += (time.perf_counter() - t_call) * 1e3
            st["rows"] += len(uniq)
            seen = self.__dict__.setdefault("_seen", set())
            ul = uniq.tolist()
            st["hit"] += sum(1 for r in ul if r in seen)
            seen.update(ul)
            if kind != "sync":
                st["age_ms"] += (t_call - self._t_prefetch) * 1e3
                st["read_ms"] += (self._t_done - self._t_prefetch) * 1e3
            nd = self.__dict__.get("_n_dec", 0) + 1
            self._n_dec = nd
            if nd % _ENGRAM_STATS == 0:
                for a, s in sorted(sts.items()):
                    n = s["calls"]
                    k = max(n - s["sync"], 1)
                    print("[ENGRAM] %s arm=%s calls=%d done=%d wait=%d adv=%d sync=%d  wait_ms=%.2f age_ms=%.2f read_ms=%.2f rows=%.1f hit=%.1f%%" % (
                        self._w, ("%dus/%d" % (_ENGRAM_AB[a][0], _ENGRAM_AB[a][1] or _ENGRAM_SLICES_SMALL)) if a >= 0 and _ENGRAM_AB else "-", n, s["pend_done"], s["pend_wait"], s["adv"], s["sync"],
                        s["wait_ms"] / n, s["age_ms"] / k, s["read_ms"] / k, s["rows"] / n, 100.0 * s["hit"] / max(s["rows"], 1)),
                        file=sys.stderr, flush=True)
        w = mx.from_fp8(mx.array(w_np), mx.float32)
        sf = mx.power(mx.array(2.0), mx.array((s_np.astype(np.int32) - 127).astype(np.float32)))
        rows = (w.reshape(len(uniq), -1, 32) * sf[..., None]).reshape(len(uniq), self._dim)
        inv = mx.array(np.searchsorted(uniq, flat).astype(np.int32))
        return rows[inv].reshape(idx.shape + (self._dim,))


def _plain(ck: Exl3Checkpoint, name: str, dtype=None) -> mx.array:
    a = mx.array(ck.np(name))
    return a.astype(dtype) if dtype is not None and a.dtype != dtype else a


def _set(root: nn.Module, path: str, module: nn.Module) -> None:
    parts = path.split(".")
    obj = root
    for p in parts[:-1]:
        obj = obj[int(p)] if p.isdigit() else getattr(obj, p)
    setattr(obj, parts[-1], module)


def _groups(ck: Exl3Checkpoint, prefix: str) -> set[str]:
    return {k[: -len(".trellis")] for k in ck.index
            if k.startswith(prefix) and k.endswith(".trellis")}


DENSE_MODE = os.environ.get("DSV41_DENSE", "exl3")          # exl3 | affine8 | affine6 | affine5
# DSV41_DENSE_TP=0 forces the affine modes back to the REPLICATED (unsharded)
# dense path -- the cluster A/B needs sharded vs replicated vs exl3. Ignored by
# exl3 mode, which is always sharded.
_DENSE_TP = os.environ.get("DSV41_DENSE_TP", "1") == "1"

# DSV41_DENSE_POLICY: per-tensor dense-quant override on top of DSV41_DENSE.
# Either an inline spec ("selector=mode,selector=mode") or an absolute path to
# a JSON file (a dict {selector: mode} or a list of [selector, mode] pairs).
# Selectors are fnmatch globs matched against the FULL tensor name (e.g.
# "layers.20.attn.wq_b"); the LAST matching selector wins, and a tensor matched
# by none (or an unset/empty policy) falls back to the global DSV41_DENSE
# behavior above -- so an unset policy is byte-identical to the pre-policy
# engine. This changes ONLY the per-tensor quant FORMAT, never the sharding.
_POLICY_MODES = {                                  # policy mode -> (kind, bits, group)
    "exl3": ("exl3", None, None),
    "q6g64": ("affine", 6, 64),
    "q6g32": ("affine", 6, 32),
    "q8g64": ("affine", 8, 64),
}


def _parse_dense_policy(spec) -> list[tuple[str, str]]:
    """Parse a ``DSV41_DENSE_POLICY`` spec into ordered ``(selector, mode)`` pairs.

    ``spec`` is either an inline comma-separated ``selector=mode`` string or the
    path to a JSON file (a dict -- insertion order preserved -- or a list of
    ``[selector, mode]`` pairs). Modes are validated here, so a typo fails at
    build time instead of silently falling back mid-load.
    """
    if not spec:
        return []
    # a filesystem path to a JSON spec is the only non-inline form
    if isinstance(spec, str) and os.path.isfile(spec):
        with open(spec) as fh:
            data = json.load(fh)
        if isinstance(data, dict):
            pairs = list(data.items())
        elif isinstance(data, list):
            pairs = [(p[0], p[1]) for p in data]
        else:
            raise ValueError(
                f"DSV41_DENSE_POLICY {spec!r}: JSON must be a dict or a list "
                f"of [selector, mode] pairs, got {type(data).__name__}")
    else:
        pairs = []
        for item in spec.split(","):
            item = item.strip()
            if not item:
                continue
            sel, sep, mode = item.partition("=")
            if not sep:
                raise ValueError(
                    f"DSV41_DENSE_POLICY: bad entry {item!r}; expected selector=mode")
            pairs.append((sel.strip(), mode.strip()))
    out = []
    for sel, mode in pairs:
        if mode not in _POLICY_MODES:
            raise ValueError(
                f"DSV41_DENSE_POLICY: unknown mode {mode!r} for selector {sel!r}; "
                f"allowed: {', '.join(sorted(_POLICY_MODES))}")
        out.append((sel, mode))
    return out


def _resolve_dense_mode(name: str, policy: list[tuple[str, str]],
                        base_mode: str) -> tuple[str, int | None, int | None]:
    """Resolve tensor ``name`` to ``(kind, bits, group)`` (``kind`` exl3|affine).

    Selectors match the full name with ``fnmatch.fnmatchcase`` (``*`` crosses
    ``.``); the LAST match wins. No match -- or an empty policy -- returns
    ``base_mode``'s global behavior, so an unset policy reproduces the current
    engine exactly (byte-identical modules).
    """
    hit = None
    for sel, mode in policy:
        if fnmatch.fnmatchcase(name, sel):
            hit = mode                                     # last match wins
    if hit is not None:
        return _POLICY_MODES[hit]
    if base_mode.startswith("affine"):
        return "affine", int(base_mode[6:]), 64
    return "exl3", None, None


_DENSE_POLICY = _parse_dense_policy(os.environ.get("DSV41_DENSE_POLICY", ""))


def _dense(ck: Exl3Checkpoint, name: str):
    kind, bits, group = _resolve_dense_mode(name, _DENSE_POLICY, DENSE_MODE)
    if kind == "affine":
        assert bits is not None and group is not None
        from ..exl3.loader import load_dense_layer
        return AffineProj(load_dense_layer(ck, name), bits, group)
    return Exl3Proj(load_dense_linear(ck, name))


_BIAS_VL_CACHE: dict = {}


def bias_vl_sidecar_path(model_dir: str) -> str:
    """Where the image-routing biases live when the checkpoint dropped them.

    ``gate.bias_vl`` (one fp32 [n_experts] vector per MoE layer) selects the
    experts for image-span rows. The release ships it; an EXL3 re-quant can
    drop it (the served dealignai 2.9bpw index has 0 of the release's 43).
    ``DSV41_BIAS_VL`` overrides; default
    ``~/.exo/dsv41/gate_bias_vl_<checkpoint dir name>.npz`` (keys = the release
    tensor names, e.g. ``layers.3.ffn.gate.bias_vl``).
    """
    override = os.environ.get("DSV41_BIAS_VL")
    if override:
        return os.path.expanduser(override)
    name = os.path.basename(os.path.normpath(os.path.expanduser(model_dir)))
    return os.path.expanduser(f"~/.exo/dsv41/gate_bias_vl_{name}.npz")


def _bias_vl_sidecar(ck: Exl3Checkpoint):
    path = bias_vl_sidecar_path(ck.model_dir)
    if path not in _BIAS_VL_CACHE:
        _BIAS_VL_CACHE[path] = dict(np.load(path)) if os.path.exists(path) else None
    return _BIAS_VL_CACHE[path]


def _build_experts(ck: Exl3Checkpoint, layer_id: int, rank: int, world: int):
    """The routed-expert module of one MoE layer: ``EXPERTS_FACTORY``'s when a host set one, else the stock stacked ``EXL3SwitchGLU``."""
    if EXPERTS_FACTORY is not None:
        return EXPERTS_FACTORY(ck, layer_id, rank, world)
    return load_experts(ck, layer_id, rank=rank, world=world)


def build_block(ck: Exl3Checkpoint, args: ModelArgs, layer_id: int, *,
                native: Exl3Checkpoint | None = None, rank: int = 0,
                world: int = 1, group=None) -> tuple[Block, dict]:
    """One ``Block`` with EXL3 projections, experts and plain weights loaded.

    Returns ``(block, report)``; raises if accounting is not exact."""
    pre = f"layers.{layer_id}."
    blk = Block(layer_id, args)

    # routed experts (stacked, optionally sliced for TP)
    blk.ffn.experts = Exl3Experts(_build_experts(ck, layer_id, rank, world))
    if world > 1:
        blk.ffn.group = group

    dense = {g for g in _groups(ck, pre) if ".ffn.experts." not in g}
    wo_a = sorted((g for g in dense if ".attn.wo_a.slice." in g),
                  key=lambda g: int(g.rsplit(".", 1)[1]))
    # Affine modes TP-shard EXACTLY like exl3: same head-split of wo_a, same
    # 128-wide block slices of wq_b/wo_b and the shared experts -- only the
    # per-rank projection differs (AffineProj instead of EXL3Proj). The
    # DENSE_MODE gate that previously forced affine to load every dense group
    # FULL (each rank computed the full slice -> roughly break-even, not the
    # priced 2.4x) is gone; DSV41_DENSE_TP=0 restores the replicated behavior.
    tp_on = _DENSE_TP or not DENSE_MODE.startswith("affine")
    attn_tp = world > 1 and _SHARD_ATTN and tp_on and group is not None
    if attn_tp:
        # heads split contiguously: rank r owns heads [r*H/w, (r+1)*H/w) and the
        # wo_a groups over exactly those heads; wo_b takes the matching input slice
        a = blk.attn
        if a.n_heads % world or a.n_groups % world:
            raise ValueError("heads/groups not divisible by world")
        hpr, gpr = a.n_heads // world, a.n_groups // world
        a.n_heads, a.n_groups = hpr, gpr
        a.group = group
        mine = wo_a[rank * gpr:(rank + 1) * gpr]
        blk.attn.wo_a = _Grouped([_dense(ck, g) for g in mine])
    elif wo_a:
        blk.attn.wo_a = _Grouped([_dense(ck, g) for g in wo_a])
    shared_tp = world > 1 and _SHARD_SHARED and tp_on
    for g in sorted(set(dense) - set(wo_a)):
        tail = g[len(pre):]
        if attn_tp and tail in ("attn.wq_b", "attn.wo_b"):
            _set(blk, tail, _dense_slice(
                ck, g, axis="out" if tail == "attn.wq_b" else "in",
                rank=rank, world=world))
        elif shared_tp and tail.startswith("ffn.shared_experts."):
            _set(blk, tail, _dense_slice(
                ck, g, axis="in" if tail.endswith("w2") else "out",
                rank=rank, world=world))
        else:
            _set(blk, tail, _dense(ck, g))
    # Checkpoints can store individual projections UNQUANTIZED (no trellis
    # group). DeepSeek-V4.1 Flash 1017 does exactly that for layer 14, an engram
    # layer: `attn.wo_b` and `ffn.shared_experts.w2` arrive as plain BF16
    # `.weight` tensors while every other layer carries trellis groups.
    #
    # The dense loop above only walks trellis groups, so under Tensor
    # parallelism those two kept their FULL shape while every sibling got the
    # per-rank slice — the sharded activation then met a full-size weight:
    #   [matmul] (1,512,4096) vs (8192,5120)   # attn.wo_b
    #   [matmul] (512,1152)   vs (2304,5120)   # shared_experts.w2
    # Slice them on the same 128-wide block boundaries the dense path uses.
    _RAW_TP = (
        ("attn.wq_b", "out", "attn"),
        ("attn.wo_b", "in", "attn"),
        ("ffn.shared_experts.w1", "out", "shared"),
        ("ffn.shared_experts.w3", "out", "shared"),
        ("ffn.shared_experts.w2", "in", "shared"),
    )
    raw_sliced: set[str] = set()
    for _name, _axis, _kind in _RAW_TP:
        if _name in dense or (_kind == "attn" and not attn_tp) or (_kind == "shared" and not shared_tp):
            continue
        _key = f"{pre}{_name}.weight"
        if _key not in ck.index:
            continue
        _w = _plain(ck, _key)                       # [out, in]
        _n = (_w.shape[0] if _axis == "out" else _w.shape[1]) // 16
        _a, _b = _block_bounds(_n, rank, world, f"{_axis}_tiles", _key)
        _slice = _w[_a * 16 : _b * 16] if _axis == "out" else _w[:, _a * 16 : _b * 16]
        _obj = blk
        for _p in _name.split(".")[:-1]:
            _obj = getattr(_obj, _p)
        getattr(_obj, _name.split(".")[-1]).weight = mx.contiguous(_slice)
        raw_sliced.add(f"{_name}.weight")
    if shared_tp:
        blk.ffn.shared_sharded = True

    if _FUSE_GROUPS and DENSE_MODE == "exl3":
        fused = _fuse_block(blk, pre, ck)
    elif _AFFINE_FUSE and DENSE_MODE.startswith("affine"):
        fused = _fuse_block_affine(blk)
    else:
        fused = 0

    if blk.engram is not None:
        if native is None:
            raise ValueError(f"layer {layer_id} has engram; pass the native release")
        blk.engram.embed = LazyEngramTable(native, layer_id)

    expected = {k for k, _ in tree_flatten(blk.parameters())}
    have = {}
    for k in ck.index:
        if not k.startswith(pre) or ".ffn.experts." in k:
            continue
        tail = k[len(pre):]
        if tail.rsplit(".", 1)[-1] in ("trellis", "suh", "svh", "mul1"):
            continue
        have[tail] = k
    missing = expected - set(have)
    # bias_vl selects experts for image spans only; text runtime keeps zeros
    optional = {t for t in missing if t.endswith("gate.bias_vl")}
    missing -= optional
    unexpected = set(have) - expected
    if missing or unexpected:
        raise ValueError(f"layer {layer_id}: missing={sorted(missing)[:20]} "
                         f"unexpected={sorted(unexpected)[:20]}")
    fp32 = _FP32_PLAIN
    # DSV41_ENGRAM_WKV_TP: only a plain (unquantized) wkv weight is split; anything else keeps the replicated module
    engram_tp = (_ENGRAM_WKV_TP and world > 1 and group is not None and blk.engram is not None
                 and "engram.wkv.weight" in have)
    items = []
    for tail, name in have.items():
        if tail in raw_sliced:
            continue            # already set as this rank's slice above
        dt = mx.float32 if any(s in tail for s in fp32) else None
        if engram_tp and tail == "engram.wkv.weight":
            items.append((tail, _engram_wkv_tp_slice(ck, name, dt, args, rank, world)))
            continue
        items.append((tail, _plain(ck, name, dt)))
    if attn_tp:
        hpr = blk.attn.n_heads
        items = [(t, v[rank * hpr:(rank + 1) * hpr] if t == "attn.attn_sink" else v)
                 for t, v in items]
    vl_src = None
    if "ffn.gate.bias_vl" in optional:
        side = _bias_vl_sidecar(ck)
        key = f"layers.{layer_id}.ffn.gate.bias_vl"
        if side is not None and key in side:
            items.append(("ffn.gate.bias_vl", mx.array(side[key], dtype=mx.float32)))
            optional.discard("ffn.gate.bias_vl")
            vl_src = "sidecar"
    elif "ffn.gate.bias_vl" in have:
        vl_src = "checkpoint"
    blk.load_weights(items, strict=False)
    if engram_tp:
        blk.engram.shard_wkv(group, rank, world)    # the weight loaded above is already this rank's slice
        print("[ENGRAM] layer %d wkv TP split: rank %d/%d keeps %s %s, gather=%s" % (
            layer_id, rank, world, tuple(blk.engram.wkv.weight.shape), blk.engram.wkv.weight.dtype,
            blk.engram.tp_gather), file=sys.stderr, flush=True)
    elif _ENGRAM_WKV_TP and world > 1 and group is not None and blk.engram is not None:
        print("[ENGRAM] layer %d: DSV41_ENGRAM_WKV_TP set but engram.wkv is not a plain weight; "
              "kept replicated" % layer_id, file=sys.stderr, flush=True)
    mx.eval([v for _, v in items])
    return blk, {"dense_groups": len(dense), "plain": len(items), "fused": fused,
                 "optional_absent": sorted(optional), "bias_vl": vl_src}


def build_model(model_dir: str, *, native_dir: str | None = None,
                layers: Iterable[int] | None = None, rank: int = 0,
                world: int = 1, group=None,
                embed_dtype=mx.bfloat16) -> tuple[Model, dict]:
    """Full (or layer-subset) model. ``layers`` builds only those blocks; the
    rest are replaced by ``None`` and must not be run."""
    ck = Exl3Checkpoint(model_dir)
    native = Exl3Checkpoint(native_dir) if native_dir else None
    args = ModelArgs.from_dict(ck.config)
    n_mtp, args.n_mtp_layers = args.n_mtp_layers, 0      # body first; MTP separate
    want = sorted(set(range(args.n_layers) if layers is None else layers))

    model = Model.__new__(Model)
    nn.Module.__init__(model)
    model.args = args
    model.hc_mult = args.hc_mult
    model.mtp = None
    model.engram_hasher = None
    model._break_sharing = False
    model._host_engram = os.environ.get("DSV41_ENGRAM_PREFETCH", "1") == "1"
    model.embed = nn.Embedding(args.vocab_size, args.dim)
    from .layers import RMSNorm
    model.norm = RMSNorm(args.dim, args.norm_eps)
    model.layers = []
    reports = {}
    for i in range(args.n_layers):
        if i in want:
            blk, rep = build_block(ck, args, i, native=native, rank=rank,
                                   world=world, group=group)
            model.layers.append(blk)
            reports[i] = rep
    if world > 1 and _SHARD_HEAD and group is not None:
        from ..exl3 import EXL3Linear
        from ..exl3.loader import load_dense_layer
        hl = _slice_dense(load_dense_layer(ck, "head"), axis="out", rank=rank, world=world)
        model.head = ShardedHead(EXL3Linear(hl), group, rank, world, args.vocab_size)
    else:
        model.head = Exl3Proj(load_dense_linear(ck, "head"))
    model.load_weights([("embed.weight", _plain(ck, "embed.weight", embed_dtype)),
                        ("norm.weight", _plain(ck, "norm.weight", mx.float32))],
                       strict=False)
    top = {k for k in ck.index
           if not k.startswith(("layers.",) + _SKIP_PREFIXES)}
    top_expected = {"embed.weight", "norm.weight", "head.trellis", "head.suh",
                    "head.svh", "head.mul1"}
    stray = top - top_expected
    if stray:
        raise ValueError(f"unconsumed top-level tensors: {sorted(stray)}")
    args.n_mtp_layers = n_mtp
    srcs = {r.get("bias_vl") for r in reports.values()}
    # True only when EVERY built MoE layer has its image-routing bias: an image
    # span routed with the text bias is a different model (it loops).
    model.vl_bias_loaded = bool(reports) and None not in srcs
    model.vl_bias_source = sorted(s for s in srcs if s) or None
    return model, {"layers": reports, "n_mtp_layers_skipped": n_mtp,
                   "vl_bias_loaded": model.vl_bias_loaded}


_MTP_TOP = {
    "main_norm.weight": "main_norm.weight",
    "norm.weight": "norm.weight",
    "markov_head.embed.weight": "markov_embed.weight",
    "markov_head.head.weight": "markov_head.weight",
    "confidence_head.proj.weight": "confidence_proj.weight",
}


def build_mtp(ck: Exl3Checkpoint, args: ModelArgs, *, rank: int = 0, world: int = 1,
              group=None):
    """DSpark draft head (``mtp.*``) with EXL3 projections.

    Routed draft experts take the same intermediate-width rank slice as the
    body (one all_sum per stage); everything else is replicated, so the draft
    runs identically on every rank. Strict accounting like ``build_block``."""
    from .mtp import DSparkHead
    head = DSparkHead(args)
    for s_i, stage in enumerate(head.stages):
        pre = f"mtp.{s_i}."
        stage.ffn.experts = Exl3Experts(load_experts(
            ck, 0, prefix=pre + "ffn.experts.", rank=rank, world=world))
        if world > 1:
            stage.ffn.group = group
        dense = {g for g in _groups(ck, pre) if ".ffn.experts." not in g}
        wo_a = sorted((g for g in dense if ".attn.wo_a.slice." in g),
                      key=lambda g: int(g.rsplit(".", 1)[1]))
        if wo_a:
            stage.attn.wo_a = _Grouped([_dense(ck, g) for g in wo_a])
        for g in sorted(set(dense) - set(wo_a)):
            tail = g[len(pre):]
            if tail == "main_proj":
                head.main_proj = _dense(ck, g)
            else:
                _set(stage, tail, _dense(ck, g))
        if _FUSE_GROUPS and DENSE_MODE == "exl3":
            _fuse_block(stage, pre, ck)
        elif _AFFINE_FUSE and DENSE_MODE.startswith("affine"):
            _fuse_block_affine(stage)
    if _AFFINE_FUSE:
        print(f"[DSV41] affine dense fuse (DSV41_AFFINE_FUSE=1, DENSE_MODE={DENSE_MODE}): {_AFFINE_FOLDED[0]} projections folded in {_AFFINE_FOLDED[1]} blocks "
              f"(body + draft stages, this process)", file=sys.stderr, flush=True)

    expected = {k for k, _ in tree_flatten(head.parameters())}
    have = {}
    for k in ck.index:
        if not k.startswith("mtp.") or ".ffn.experts." in k:
            continue
        if k.rsplit(".", 1)[-1] in ("trellis", "suh", "svh", "mul1"):
            continue
        s_i, tail = k[4:].split(".", 1)
        have[_MTP_TOP.get(tail, f"stages.{s_i}.{tail}")] = k
    missing = {t for t in expected - set(have) if not t.endswith("gate.bias_vl")}
    unexpected = set(have) - expected
    if missing or unexpected:
        raise ValueError(f"mtp: missing={sorted(missing)[:20]} unexpected={sorted(unexpected)[:20]}")
    fp32 = ("norm.weight", "attn_sink", "hc_", "gate.bias")
    items = [(t, _plain(ck, n, mx.float32 if any(f in t for f in fp32) else None))
             for t, n in have.items()]
    head.load_weights(items, strict=False)
    if world > 1 and _SHARD_HEAD and group is not None and _DRAFT_SHARD:
        v = args.vocab_size // world
        w = head.markov_head.weight[rank * v:(rank + 1) * v]
        head.markov_head = nn.Linear(w.shape[1], w.shape[0], bias=False)
        head.markov_head.weight = mx.contiguous(w)
        head.vocab_sharded = True
    mx.eval([v for _, v in items])
    return head