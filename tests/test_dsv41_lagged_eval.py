# Copyright © 2026 Adam Durham (hermes-gw)
"""Lagged strip evaluation (lagged_eval.py): the host blocks later, the numbers do not move.

* ``Lag`` itself: the exact order of ``async_eval`` / ``eval`` calls at depth 0 (the old blocking ``mx.eval``), 1 and 3, and that ``drain`` finishes everything.
* Every loop that uses it is BIT-IDENTICAL across lag depths: the coarse pass, the consumer (candidate) coarse pass, the exact re-score, the whole ``hierarchical_topk_prod`` (source layer with
  a candidate mask, consumer layer), and the sparse-attention query-tile fence.

Run (mlx-lm worktree root):  PYTHONPATH=$PWD <venv>/bin/python -m pytest tests/test_dsv41_lagged_eval.py -q
"""

from __future__ import annotations

import numpy as np
import pytest

import mlx.core as mx

from mlx_lm.models.deepseek_v41 import indexer_hierarchical as H
from mlx_lm.models.deepseek_v41 import lagged_eval as LE
from mlx_lm.models.deepseek_v41 import sparse_attention as sa


# ---------------------------------------------------------------- Lag itself
class _Rec:
    def __init__(self):
        self.calls = []

    def async_eval(self, *a):
        self.calls.append(("async", tuple(id(x) for x in a)))

    def eval(self, *a):
        self.calls.append(("eval", tuple(id(x) for x in a)))


@pytest.mark.parametrize("depth, expect", [
    (0, ["async a", "eval a", "async b", "eval b", "async c", "eval c"]),
    (1, ["async a", "async b", "eval a", "async c", "eval b", "eval c"]),
    (3, ["async a", "async b", "async c", "eval a", "eval b", "eval c"]),
])
def test_lag_call_order(monkeypatch, depth, expect):
    rec = _Rec()
    monkeypatch.setattr(LE.mx, "async_eval", rec.async_eval)
    monkeypatch.setattr(LE.mx, "eval", rec.eval)
    arrs = {"a": object(), "b": object(), "c": object()}
    names = {id(v): k for k, v in arrs.items()}
    lag = LE.Lag(depth)
    for k in "abc":
        lag.step(arrs[k])
    lag.drain()
    got = ["%s %s" % (kind, names[ids[0]]) for kind, ids in rec.calls]
    assert got == expect
    assert not lag._q


def test_lag_ignores_none_and_empty(monkeypatch):
    rec = _Rec()
    monkeypatch.setattr(LE.mx, "async_eval", rec.async_eval)
    monkeypatch.setattr(LE.mx, "eval", rec.eval)
    lag = LE.Lag(1)
    lag.step()
    lag.step(None, None)
    lag.drain()
    assert rec.calls == []


def test_env_depth(monkeypatch):
    monkeypatch.delenv("X_LAG", raising=False)
    assert LE.env_depth("X_LAG", 2) == 2
    for raw, want in (("0", 0), ("3", 3), ("99", 8), ("-4", 0), ("junk", 2), ("", 2)):
        monkeypatch.setenv("X_LAG", raw)
        assert LE.env_depth("X_LAG", 2) == want, raw


# ----------------------------------------------------------------- loops
def _inputs(seed, *, b=1, n=48, nb=1536, h=8, d=64):
    rng = np.random.default_rng(seed)
    q = mx.array(rng.standard_normal((b, n, h, d)).astype(np.float32))
    k = mx.array(rng.standard_normal((b, nb, d)).astype(np.float32)).astype(mx.bfloat16)
    w = mx.array(rng.standard_normal((b, n, h)).astype(np.float32))
    return q, k, w


def _block_mask(rng, b, n, nb, block, n_keep):
    NB = -(-nb // block)
    keep = np.zeros((b, n, NB), bool)
    for bi in range(b):
        for r in range(n):
            keep[bi, r, rng.choice(NB, size=min(n_keep, NB), replace=False)] = True
    return mx.array(np.repeat(keep, block, axis=-1)[..., :nb])


def _set(monkeypatch, coarse, cand, exact):
    monkeypatch.setattr(H, "LAG_COARSE", coarse)
    monkeypatch.setattr(H, "LAG_CAND", cand)
    monkeypatch.setattr(H, "LAG_EXACT", exact)


DEPTHS = [(0, 0, 0), (1, 1, 1), (2, 2, 4), (1, 3, 2)]


def _same(a, b, tag):
    assert a.shape == b.shape, tag
    assert np.array_equal(a, b), "%s differs in %d cells" % (tag, int((a != b).sum()))


def test_coarse_pass_bit_identical_across_depths(monkeypatch):
    q, k, w = _inputs(0)
    lens = mx.full((q.shape[1], 1), k.shape[1], mx.int32)
    ref = None
    for c, d, e in DEPTHS:
        _set(monkeypatch, c, d, e)
        bm = H.coarse_block_scores(q, k, w, lens, block=8, strip=256)         # 6 strips
        mx.eval(bm)
        got = np.array(bm)
        ref = got if ref is None else ref
        _same(ref, got, "coarse depth %s" % ((c, d, e),))
    assert np.isfinite(ref).all()


def test_candidate_coarse_pass_bit_identical_across_depths(monkeypatch):
    q, k, w = _inputs(1)
    n, nb = q.shape[1], k.shape[1]
    lens = mx.full((n, 1), nb, mx.int32)
    cmask = _block_mask(np.random.default_rng(3), 1, n, nb, 8, 40)
    ref = None
    for c, d, e in DEPTHS:
        _set(monkeypatch, c, d, e)
        bm = H.coarse_block_scores_candidates(q, k, w, lens, cmask, block=8, strip=H.coarse_gather_strip(256, q.shape[2], q.shape[3], 8))
        mx.eval(bm)
        got = np.array(bm)
        ref = got if ref is None else ref
        _same(ref, got, "candidate coarse depth %s" % ((c, d, e),))
    assert (np.isfinite(ref).sum(-1) == 40).all()


def test_exact_rescore_bit_identical_across_depths(monkeypatch):
    q, k, w = _inputs(2)
    n, nb = q.shape[1], k.shape[1]
    lens = mx.full((n, 1), nb, mx.int32)
    bm = H.coarse_block_scores(q, k, w, lens, block=8, strip=512)
    blocks = H.top_blocks(bm, 80, block_size=8)
    ref = None
    for c, d, e in DEPTHS:
        _set(monkeypatch, c, d, e)
        v, i = H.exact_rescore_streaming(q, k, w, lens, blocks, strip=80, k=64, block=8)      # 8 strips
        mx.eval(v, i)
        got = (np.array(v), np.array(i))
        ref = got if ref is None else ref
        _same(ref[0], got[0], "exact top_v depth %s" % ((c, d, e),))
        _same(ref[1], got[1], "exact top_i depth %s" % ((c, d, e),))


def test_hierarchical_topk_prod_bit_identical_across_depths(monkeypatch):
    """A candidate SOURCE layer (publishes the mask) and a CONSUMER layer (scores only the mask) end to end."""
    q, k, w = _inputs(3)
    n, nb = q.shape[1], k.shape[1]
    lens = mx.full((n, 1), nb, mx.int32)
    cmask = _block_mask(np.random.default_rng(5), 1, n, nb, 8, 60)
    ref_src = ref_con = None
    for c, d, e in DEPTHS:
        _set(monkeypatch, c, d, e)
        v, i, m = H.hierarchical_topk_prod(q, k, w, lens, 64, 8, 256, 80, 16, cand_src=(40, 8))
        mx.eval(v, i, m)
        src = (np.array(v), np.array(i), np.array(m))
        v2, i2, m2 = H.hierarchical_topk_prod(q, k, w, lens, 64, 8, 256, 80, 16, cand_mask=cmask, consumer_skip=True)
        mx.eval(v2, i2)
        con = (np.array(v2), np.array(i2))
        ref_src = src if ref_src is None else ref_src
        ref_con = con if ref_con is None else ref_con
        for a, b, nm in zip(ref_src, src, ("top_v", "top_i", "mask")):
            _same(a, b, "source %s depth %s" % (nm, (c, d, e)))
        for a, b, nm in zip(ref_con, con, ("top_v", "top_i")):
            _same(a, b, "consumer %s depth %s" % (nm, (c, d, e)))


# --------------------------------------------------------- sparse attention
def _sparse_inputs(seed=7, m=96):
    rng = np.random.default_rng(seed)
    b, h, d, k, n = 1, 4, 64, 40, 256
    q = mx.array(rng.standard_normal((b, m, h, d)).astype(np.float32))
    kv = mx.array(rng.standard_normal((b, n, d)).astype(np.float32)).astype(mx.bfloat16)
    sink = mx.array(rng.standard_normal((h,)).astype(np.float32))
    idx = mx.array(rng.integers(0, n, size=(b, m, k)).astype(np.int32))
    idx[:, :, :5] = -1
    return q, kv, sink, idx


def test_sparse_attn_tile_fence_lag_bit_identical(monkeypatch):
    q, kv, sink, idx = _sparse_inputs()
    outs = {}
    for lag in (-1, 0, 1, 2, 5):
        monkeypatch.setattr(sa, "_SPARSE_LAG", lag)
        o = sa.sparse_attn(q, kv, sink, idx, 0.125, chunk=16)               # 6 query tiles, fence on (m > 16)
        mx.eval(o)
        outs[lag] = np.array(o)
    for lag in (0, 1, 2, 5):
        _same(outs[-1], outs[lag], "sparse_attn lag %d" % lag)


def test_sparse_attn_lag_two_source_bit_identical(monkeypatch):
    rng = np.random.default_rng(11)
    b, m, h, d, k = 1, 80, 4, 64, 32
    split, n2 = 64, 128
    q = mx.array(rng.standard_normal((b, m, h, d)).astype(np.float32))
    kv = mx.array(rng.standard_normal((b, split, d)).astype(np.float32)).astype(mx.bfloat16)
    kv2 = mx.array(rng.standard_normal((b, n2, d)).astype(np.float32)).astype(mx.bfloat16)
    sink = mx.array(rng.standard_normal((h,)).astype(np.float32))
    win = rng.integers(0, split, size=(b, m, 8)).astype(np.int32)
    top = (rng.integers(0, n2, size=(b, m, k - 8)) + split).astype(np.int32)
    idx = mx.array(np.concatenate([win, top], axis=-1))
    ref = None
    for lag in (-1, 0, 2):
        monkeypatch.setattr(sa, "_SPARSE_LAG", lag)
        o = sa.sparse_attn(q, kv, sink, idx, 0.125, chunk=16, kv2=kv2, split=split, colsplit=8)
        mx.eval(o)
        got = np.array(o)
        ref = got if ref is None else ref
        _same(ref, got, "two-source sparse_attn lag %d" % lag)


# ------------------------------------------------- compiled score expression
def test_compiled_score_bit_identical(monkeypatch):
    """DSV41_HIER_COMPILE fuses ``relu * w`` into one kernel; every fused op keeps its dtype rounding, so the strip scores and the whole coarse pass equal the eager expression bit for bit."""
    rng = np.random.default_rng(21)
    b, n, h, d, t = 1, 40, 8, 64, 512
    q = mx.array(rng.standard_normal((b, n, h, d)).astype(np.float32)).astype(mx.bfloat16)
    keys = mx.array(rng.standard_normal((b, t, d)).astype(np.float32)).astype(mx.bfloat16)
    w = mx.array(rng.standard_normal((b, n, h)).astype(np.float32)).astype(mx.bfloat16)
    eager = H._score_shared_columns_eager(q, keys, w)
    comp = H._score_shared_columns_compiled(q, keys, w)
    mx.eval(eager, comp)
    _same(np.array(eager.astype(mx.float32)), np.array(comp.astype(mx.float32)), "strip score bf16")
    # the whole coarse pass, switch off vs on
    qf, kf, wf = _inputs(4)
    lens = mx.full((qf.shape[1], 1), kf.shape[1], mx.int32)
    got = {}
    for on in (False, True):
        monkeypatch.setattr(H, "_COMPILE_SCORE", on)
        bm = H.coarse_block_scores(qf, kf, wf, lens, block=8, strip=256)
        mx.eval(bm)
        got[on] = np.array(bm)
    _same(got[False], got[True], "coarse pass compile on/off")


# ------------------------------------------- fused coarse scoring (plumbing)
def test_fused_coarse_plumbing_matches_the_strip_loop(monkeypatch):
    """The fused coarse path's row chunking, zero padding of the last chunk, causal masking, tail block and block max, with the Metal kernel replaced by an fp32 reference expression (the kernel
    itself is exercised on a Studio by depth/idx_prefill_bench.py and the lane A/B). Same visible columns, same finite pattern, scores within bf16 rounding, same top blocks."""
    from mlx_lm.models.deepseek_v41 import indexer_fused as F

    def ref_scores(q, k, w):                                        # q [N,H,D] bf16, k [NB,D] bf16, w [N,H] fp32 -> [N,NB] fp32
        s = mx.einsum("nhd,td->nht", q.astype(mx.float32), k.astype(mx.float32))
        return mx.sum(mx.maximum(s, 0.0) * w.astype(mx.float32)[:, :, None], axis=1)

    monkeypatch.setattr(F, "scores", ref_scores)
    monkeypatch.setattr(F, "available", lambda: True)
    monkeypatch.setattr(H, "_FUSED_ROWS", 16)
    n, nb, h, d = 40, 1003, 32, 128                                 # 40 rows = 2 full chunks + a padded one; 1003 keys = a partial tail block
    q, k, w = _inputs(9, n=n, nb=nb, h=h, d=d)
    lens = (mx.arange(n)[:, None] + (nb - n + 1)).astype(mx.int32)  # causal band at the end of the pool: row r sees nb - n + r + 1 keys
    got = {}
    for on in (False, True):
        monkeypatch.setattr(H, "_FUSED_COARSE", on)
        bm = H.coarse_block_scores(q, k, w, lens, block=8, strip=256)
        mx.eval(bm)
        got[on] = np.array(bm)
    a, b = got[False], got[True]
    assert a.shape == b.shape == (1, n, -(-nb // 8))
    assert np.array_equal(np.isfinite(a), np.isfinite(b)), "visibility pattern differs"
    fin = np.isfinite(a)
    assert np.allclose(a[fin], b[fin], rtol=2e-2, atol=2e-2 * float(np.abs(a[fin]).max()))     # bf16 chain vs fp32: mixed-sign weights cancel, so the error scales with the largest term
    ta = np.array(H.top_blocks(mx.array(a), 64, block_size=8))
    tb = np.array(H.top_blocks(mx.array(b), 64, block_size=8))
    same_rows = float(np.mean([set(x) == set(y) for x, y in zip(ta[0], tb[0])]))
    assert same_rows >= 0.9, "top-64 block sets differ on %.0f%% of rows" % (100 * (1 - same_rows))


# ------------------------------------------- real-data capture hook (diagnostic)
def test_indexer_dump_is_inert_by_default_and_captures_source_layers(monkeypatch, tmp_path):
    """DSV41_DUMP_INDEXER_DIR: unset = no files and the same outputs; set = the full-pool source-layer call is written once (q32, index_k bf16, w32, lens, top_v/top_i, meta) and round-trips."""
    n, nb, h, d = 48, 1536, 8, 64
    q, k, w = _inputs(21, n=n, nb=nb, h=h, d=d)
    lens = (mx.arange(n)[:, None] + (nb - n + 1)).astype(mx.int32)
    monkeypatch.setattr(H, "_DUMP_DIR", "")
    v0, i0, _ = H.hierarchical_topk_prod(q, k, w, lens, 64, 8, 256, 80, 16)
    mx.eval(v0, i0)
    assert list(tmp_path.iterdir()) == []

    monkeypatch.setattr(H, "_DUMP_DIR", str(tmp_path))
    monkeypatch.setattr(H, "_DUMP_MIN_ROWS", 1)
    monkeypatch.setattr(H, "_DUMP_MIN_KEYS", 1)
    monkeypatch.setattr(H, "_DUMP_MAX_CALLS", 1)
    monkeypatch.setattr(H, "_dump_calls", [0])
    v1, i1, _ = H.hierarchical_topk_prod(q, k, w, lens, 64, 8, 256, 80, 16)
    v2, i2, _ = H.hierarchical_topk_prod(q, k, w, lens, 64, 8, 256, 80, 16)       # over the call budget: not written
    mx.eval(v1, i1, v2, i2)
    assert np.array_equal(np.array(i0), np.array(i1)) and np.array_equal(np.array(i1), np.array(i2))
    files = sorted(tmp_path.iterdir())
    assert len(files) == 1 and files[0].name.startswith("src0_n%d_nb%d_pid" % (n, nb))
    z = mx.load(str(files[0]))
    assert set(z) == {"q32", "index_k", "w32", "lens", "top_v", "top_i", "meta"}
    assert z["index_k"].dtype == mx.bfloat16 and tuple(z["index_k"].shape) == (1, nb, d)
    assert np.array_equal(np.array(z["top_i"]), np.array(i1)) and np.array_equal(np.array(z["q32"]), np.array(q))
    assert list(np.array(z["meta"])) == [64, 8, 16]

    cmask = mx.ones((1, n, nb), dtype=mx.bool_)                                    # a consumer-layer call is never captured
    monkeypatch.setattr(H, "_DUMP_MAX_CALLS", 5)
    H.hierarchical_topk_prod(q, k, w, lens, 64, 8, 256, 80, 16, cand_mask=cmask)
    assert len(list(tmp_path.iterdir())) == 1


# ------------------------------------------- gathered exact kernel (plumbing)
@pytest.mark.parametrize("with_mask", [False, True])
def test_exact_kernel_plumbing_matches_the_streamed_pass(monkeypatch, with_mask):
    """Column gather, visibility / candidate masking, one top-k and the position-order sort of the one-dispatch exact pass, with the Metal kernel replaced by its MLX reference expression (the kernel
    itself is checked on a Studio by depth/idx_exact_bench.py): same top-k values and indices as the streamed pass."""
    from mlx_lm.models.deepseek_v41 import indexer_exact_kernel as EK

    n, nb, h, d, kk, block = 48, 1536, 8, 64, 64, 8
    q, keys, w = _inputs(31, n=n, nb=nb, h=h, d=d)
    lens = (mx.arange(n)[:, None] + (nb - n + 1)).astype(mx.int32)
    bm = H.coarse_block_scores(q, keys, w, lens, block=block, strip=256)
    blocks = H.top_blocks(bm, 80, block_size=block)
    cmask = None
    if with_mask:
        cmask = mx.array(np.random.default_rng(4).random((1, n, nb)) < 0.6)
    monkeypatch.setattr(H, "_EXACT_KERNEL", False)
    ref_v, ref_i = H.exact_rescore_streaming(q, keys, w, lens, blocks, strip=80, k=kk, block=block, col_mask=cmask)
    monkeypatch.setattr(H, "_EXACT_KERNEL", True)
    monkeypatch.setattr(EK, "supported", lambda *a: True)
    monkeypatch.setattr(EK, "scores_gathered", EK.reference)
    got_v, got_i = H.exact_rescore_streaming(q, keys, w, lens, blocks, strip=80, k=kk, block=block, col_mask=cmask)
    mx.eval(ref_v, ref_i, got_v, got_i)
    assert got_v.shape == ref_v.shape == (1, n, kk) and got_i.dtype == mx.int32
    assert np.array_equal(np.array(got_i), np.array(ref_i))
    a, b = np.array(got_v), np.array(ref_v)
    assert np.array_equal(np.isfinite(a), np.isfinite(b))
    assert np.allclose(a[np.isfinite(a)], b[np.isfinite(b)], rtol=1e-5, atol=1e-5)


def test_exact_kernel_guard_keeps_unsupported_shapes_on_the_streamed_pass(monkeypatch):
    """Off by default; on, an unsupported shape (here: h = 8, not the kernel's 32 heads) or a candidate set smaller than k still runs the streamed pass."""
    n, nb = 16, 512
    q, keys, w = _inputs(32, n=n, nb=nb, h=8, d=64)
    lens = (mx.arange(n)[:, None] + (nb - n + 1)).astype(mx.int32)
    blocks = H.top_blocks(H.coarse_block_scores(q, keys, w, lens, block=8, strip=128), 12, block_size=8)
    assert H._EXACT_KERNEL is False
    monkeypatch.setattr(H, "_EXACT_KERNEL", True)
    v, i = H.exact_rescore_streaming(q, keys, w, lens, blocks, strip=64, k=16, block=8)
    mx.eval(v, i)
    assert tuple(v.shape) == (1, n, 16)
    assert not H._exact_kernel_ok(q, keys, blocks, 16, 8)


def test_consumer_kernel_plumbing_matches_the_staged_consumer_path(monkeypatch):
    """A consumer layer through the one-dispatch candidate kernel (kernel replaced by its MLX reference) selects exactly what the staged pipeline (coarse over candidate blocks -> top blocks -> exact) selects, and
    the candidate source publishes its (ids, valid) pair only when asked."""
    from mlx_lm.models.deepseek_v41 import indexer_exact_kernel as EK

    n, nb, h, d, kk, block = 48, 1536, 8, 64, 64, 8
    q1, keys, w1 = _inputs(41, n=n, nb=nb, h=h, d=d)
    q2, _unused, w2 = _inputs(42, n=n, nb=nb, h=h, d=d)
    lens = (mx.arange(n)[:, None] + (nb - n + 1)).astype(mx.int32)
    ids = []
    _v, _i, cmask = H.hierarchical_topk_prod(q1, keys, w1, lens, kk, block, 256, 80, 16, cand_src=(40, block), ids_out=ids)
    mx.eval(cmask)
    assert len(ids) == 1 and tuple(ids[0][0].shape) == (1, n, 40) and ids[0][0].dtype == mx.int32 and ids[0][1].dtype == mx.bool_
    _v0, _i0, none_ids = H.hierarchical_topk_prod(q1, keys, w1, lens, kk, block, 256, 80, 16, cand_src=(40, block))
    mx.eval(_v0)
    ref_v, ref_i, m = H.hierarchical_topk_prod(q2, keys, w2, lens, kk, block, 256, 80, 16, cand_mask=cmask, consumer_skip=True)
    assert m is None
    monkeypatch.setattr(H, "_CAND_KERNEL", True)
    monkeypatch.setattr(EK, "supported", lambda *a: True)
    monkeypatch.setattr(EK, "scores_gathered", EK.reference)
    got_v, got_i, m2 = H.hierarchical_topk_prod(q2, keys, w2, lens, kk, block, 256, 80, 16, cand_mask=cmask, consumer_skip=True, cand_ids=ids[0])
    mx.eval(ref_v, ref_i, got_v, got_i)
    assert m2 is None and got_v.shape == ref_v.shape == (1, n, kk)
    assert np.array_equal(np.array(got_i), np.array(ref_i))
    a, b = np.array(got_v), np.array(ref_v)
    assert np.array_equal(np.isfinite(a), np.isfinite(b)) and np.allclose(a[np.isfinite(a)], b[np.isfinite(b)], rtol=1e-5, atol=1e-5)
    # no ids published (or the flag off): the staged path runs
    monkeypatch.setattr(H, "_CAND_KERNEL", False)
    v3, i3, _ = H.hierarchical_topk_prod(q2, keys, w2, lens, kk, block, 256, 80, 16, cand_mask=cmask, consumer_skip=True, cand_ids=ids[0])
    mx.eval(v3, i3)
    assert np.array_equal(np.array(i3), np.array(ref_i))
