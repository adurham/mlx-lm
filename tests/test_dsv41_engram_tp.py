# LOCAL ADDITION (not vendored).
"""DSV41_ENGRAM_WKV_TP: the tensor-parallel split of the engram ``wkv`` projection (CPU only).

Two TP ranks are emulated by two Python threads and a fake ``collective.all_sum`` (the name
``engram.py`` calls): every rank deposits its operand, a ``threading.Barrier`` releases them
together and each sums the deposits in rank order (fp32). A rank thread runs while holding a
"turn" lock that it gives up only while it waits inside ``all_sum``, so exactly one thread is in
MLX at any time (no reliance on MLX thread safety) while the collective keeps its real
rendezvous semantics.

Pins:

1. the split output equals the unsplit ``Engram`` (bf16: >= 99.9 % of elements bit-identical,
   none more than 1 ulp apart; fp32 activations / intermediates within 1e-5 relative) for
   L in {1, 4, 16, 37}, both gathers, and both ranks return the same (replicated) output;
2. ``token_mask`` False rows pass through untouched;
3. the default path (flag off / world 1 / no group) is the pre-change code, bit for bit, issues
   no collective and keeps the module's type and shape;
4. the loader (``exl3_build.build_block`` on a fake checkpoint) keeps exactly the expected rows
   per rank, the ranks' slices partition the weight, and nothing but ``engram.wkv`` changes;
5. a tiny full ``Model`` forward with both engram layers split matches the unsplit model.

Run (mlx-lm worktree root):

    PYTHONPATH=$PWD <venv>/bin/python -m pytest tests/test_dsv41_engram_tp.py -q -p no:cacheprovider
"""
from __future__ import annotations

import threading

import mlx.core as mx
import mlx.nn as nn
import numpy as np
import pytest
from mlx.utils import tree_flatten

from mlx_lm.models.deepseek_v41 import collective as C
from mlx_lm.models.deepseek_v41 import engram as E
from mlx_lm.models.deepseek_v41 import exl3_build as B
from mlx_lm.models.deepseek_v41 import model as M
from mlx_lm.models.deepseek_v41.config import ModelArgs
from mlx_lm.models.deepseek_v41.engram import Engram, build_layout

DIM, HC, HD = 64, 4, 32          # wkv: in = (4-1)*1 cols * 32 = 96 (6144 in the release), out = (HC+1)*DIM = 320
LS = [1, 4, 16, 37]               # decode / verify rows and a prefill-sized (> 16) forward


def _args(**kw) -> ModelArgs:
    base = dict(vocab_size=256, dim=DIM, n_layers=4, n_heads=2, head_dim=128, rope_head_dim=16, q_lora_rank=32, o_lora_rank=32, o_groups=2,
                window_size=8, moe_inter_dim=32, n_routed_experts=8, n_shared_experts=1, n_activated_experts=2, compress_ratios=(2, 2, 2, 2),
                kv_source_layers=(0, 2), index_source_layers=(0,), index_n_heads=2, index_head_dim=32, index_topk=8, hc_mult=HC, max_seq_len=64,
                engram_layer_ids=(1, 3), engram_max_ngram_size=4, engram_vocab_size=40, engram_n_heads=1, engram_head_dim=HD, engram_pad_id=2,
                engram_num_embeddings=(100, 100))
    base.update(kw)
    return ModelArgs(**base)


IN_F = (_args().engram_max_ngram_size - 1) * _args().engram_n_heads * HD


# --------------------------------------------------------------------------- two-rank harness
class _Group:
    """Stands in for ``mx.distributed.Group``: the fake all_sum only needs the rank."""

    def __init__(self, rank: int, world: int):
        self._r, self._w = rank, world

    def rank(self) -> int:
        return self._r

    def size(self) -> int:
        return self._w


class _Ranks:
    """``world`` TP ranks on threads plus the fake ``all_sum`` they rendezvous in (module doc)."""

    def __init__(self, world: int = 2):
        self.world = world
        self._turn = threading.Lock()
        self._bar = threading.Barrier(world, timeout=120)
        self._slots: list = [None] * world
        self.calls: list = [[] for _ in range(world)]     # per rank: (dtype, shape, operand f32, sum f32)

    def all_sum(self, x, group=None):
        r = group.rank()
        a = np.array(x.astype(mx.float32))                # exact for the fp32 / bf16 operands used here
        self._slots[r] = a
        self._turn.release()
        try:
            self._bar.wait()                              # every rank has deposited
            total = self._slots[0].copy()
            for s in self._slots[1:]:
                total = total + s                         # fp32, rank order
            self._bar.wait()                              # every rank has read the deposits
        finally:
            self._turn.acquire()
        self.calls[r].append((x.dtype, tuple(x.shape), a, total))
        return mx.array(total).astype(x.dtype)

    def run(self, fn):
        out, err = [None] * self.world, [None] * self.world

        def body(r):
            self._turn.acquire()
            try:
                out[r] = fn(r)
            except BaseException as e:                    # noqa: BLE001 -- re-raised below
                err[r] = e
                self._bar.abort()                         # free a peer stuck in the rendezvous
            finally:
                self._turn.release()

        ts = [threading.Thread(target=body, args=(r,), daemon=True) for r in range(self.world)]
        for t in ts:
            t.start()
        for t in ts:
            t.join(timeout=300)
        assert not any(t.is_alive() for t in ts), "a rank thread hung"
        for e in err:
            if e is not None:
                raise e
        return out


# --------------------------------------------------------------------------- module helpers
class _FakeEmbed:
    """Stands in for the host table: fixed fp32 rows [B, L, cols, hd] whatever the ids."""

    def __init__(self, rows):
        self.rows = rows

    def __call__(self, ids):
        return self.rows[:, : ids.shape[1]]


def _make(args: ModelArgs, n: int, x_dtype=mx.bfloat16, seed: int = 0):
    """Unsplit reference ``Engram`` (random fp32 wkv, non-trivial q/k weights) and its inputs."""
    mx.random.seed(seed)
    eng = Engram(args, 0)
    eng.wkv.weight = (mx.random.normal(eng.wkv.weight.shape) * 0.05).astype(mx.float32)
    eng.q_weight = 1.0 + 0.1 * mx.random.normal(eng.q_weight.shape)
    eng.k_weight = 1.0 + 0.1 * mx.random.normal(eng.k_weight.shape)
    cols = (args.engram_max_ngram_size - 1) * args.engram_n_heads
    eng.embed = _FakeEmbed((0.5 * mx.random.normal((1, n, cols, args.engram_head_dim))).astype(mx.float32))
    x = mx.random.normal((1, n, args.hc_mult, args.dim)).astype(x_dtype)
    ids = mx.zeros((1, n, cols), dtype=mx.int32)
    mx.eval(eng.parameters(), eng.embed.rows, x)
    return eng, x, ids


def _replica(ref: Engram, args: ModelArgs) -> Engram:
    """What every rank loads: a fresh module with ``ref``'s parameters and table."""
    e = Engram(args, ref.layer_hash_index)
    e.embed = ref.embed                               # first: replaces the (parameter-carrying) default table
    e.load_weights(list(tree_flatten(ref.parameters())))
    mx.eval(e.parameters())
    return e


def _run_split(monkeypatch, ref, args, x, ids, mask=None, gather="out", world=2):
    ranks = _Ranks(world)
    monkeypatch.setattr(C, "all_sum", ranks.all_sum)
    mods = []
    for r in range(world):
        e = _replica(ref, args)
        e.shard_wkv(_Group(r, world), r, world, gather=gather)
        mods.append(e)
    mx.eval([m.parameters() for m in mods])

    def fn(r):
        y = mods[r](x, ids, mask)
        mx.eval(y)
        return y

    return ranks.run(fn), ranks, mods


def _old_call(eng: Engram, x, hash_ids, token_mask=None):
    """``Engram.__call__`` as it was before this change (diagnostic hooks dropped), verbatim."""
    rows = eng.embed(hash_ids)
    rows = rows.reshape(*rows.shape[:-2], -1).astype(x.dtype)
    kv = eng.wkv(rows)
    key = kv[..., :eng.hc_mult * eng.dim].astype(mx.float32)
    value = kv[..., eng.hc_mult * eng.dim:].astype(mx.float32)
    key = key.reshape(*key.shape[:-1], eng.hc_mult, eng.dim)
    weight = eng.q_weight.astype(mx.float32) * eng.k_weight.astype(mx.float32)
    h = x.astype(mx.float32)
    rstd = mx.rsqrt(mx.mean(mx.square(h), axis=-1) + eng.eps) * \
        mx.rsqrt(mx.mean(mx.square(key), axis=-1) + eng.eps)
    dot = mx.sum(h * weight * key, axis=-1) * rstd * eng.dim ** -0.5
    mag = mx.sqrt(mx.maximum(mx.abs(dot), eng.clamp_value))
    gate = mx.sigmoid(mx.where(dot < 0, -mag, mag))
    if token_mask is not None:
        gate = mx.where(token_mask[..., None], gate, 0.0)
    out = h + gate[..., None] * value[..., None, :]
    return out.astype(x.dtype)


def _bits(a: mx.array) -> np.ndarray:
    """Raw bit pattern of a 16- or 32-bit float array."""
    return np.array(a.view(mx.uint16 if a.dtype in (mx.bfloat16, mx.float16) else mx.uint32))


def _ulps(a: mx.array, b: mx.array) -> np.ndarray:
    """|a - b| in bf16 units in the last place (sign-magnitude patterns on one monotone integer line)."""
    def line(v):
        u = np.array(v.astype(mx.bfloat16).view(mx.uint16)).astype(np.int64)
        return np.where(u & 0x8000, -(u & 0x7FFF), u & 0x7FFF)
    return np.abs(line(a) - line(b))


def _close(got, want, rtol=1e-5):
    got, want = np.asarray(got, np.float32), np.asarray(want, np.float32)
    np.testing.assert_allclose(got, want, rtol=rtol, atol=rtol * float(np.abs(want).max()))


def _assert_bf16_match(got: mx.array, want: mx.array):
    assert got.dtype == want.dtype == mx.bfloat16 and got.shape == want.shape
    d = _ulps(got, want)
    assert d.max() <= 1, f"max {d.max()} bf16 ulps apart"
    assert (d == 0).mean() >= 0.999, f"only {(d == 0).mean():.4%} identical"
    return d


# --------------------------------------------------------------------------- 1. split == unsplit
@pytest.mark.parametrize("gather", E.WKV_TP_GATHERS)
@pytest.mark.parametrize("n", LS)
def test_split_output_matches_unsplit_bf16(monkeypatch, n, gather):
    args = _args()
    ref, x, ids = _make(args, n)
    want = ref(x, ids)
    mx.eval(want)
    outs, _, _ = _run_split(monkeypatch, ref, args, x, ids, gather=gather)
    for got in outs:
        _assert_bf16_match(got, want)
    assert np.array_equal(_bits(outs[0]), _bits(outs[1])), "ranks disagree on the gathered output"


@pytest.mark.parametrize("gather", E.WKV_TP_GATHERS)
@pytest.mark.parametrize("n", LS)
def test_split_fp32_intermediates_match_unsplit(monkeypatch, n, gather):
    args = _args()
    hc, dim, H = args.hc_mult, args.dim, args.dim // 2
    ref, x, ids = _make(args, n)
    rows = ref.embed(ids)
    rows = rows.reshape(*rows.shape[:-2], -1).astype(x.dtype)
    kv = ref.wkv(rows)                                                     # [1, n, (hc+1)*dim] fp32
    key = kv[..., :hc * dim].reshape(1, n, hc, dim)
    h = x.astype(mx.float32)
    dot_raw = mx.sum(h * (ref.q_weight * ref.k_weight) * key, axis=-1)
    ksq = mx.sum(mx.square(key), axis=-1)
    _, ranks, mods = _run_split(monkeypatch, ref, args, x, ids, gather=gather)

    locs = []
    for r, m in enumerate(mods):                                           # each rank's projection = its columns
        kv_loc = m.wkv(rows)
        assert kv_loc.dtype == mx.float32 and kv_loc.shape == (1, n, (hc + 1) * H)
        for g in range(hc + 1):
            _close(kv_loc[..., g * H:(g + 1) * H], kv[..., g * dim + r * H:g * dim + (r + 1) * H])
        locs.append(np.array(kv_loc))
    for r in range(2):
        red = ranks.calls[r][0][3]                                         # the first all_sum's result
        if gather == "out":
            dot_g, ksq_g = red[..., 0], red[..., 1]
        else:
            dot_g, ksq_g, val_g = red[..., :hc], red[..., hc:2 * hc], red[..., 2 * hc:]
            # exact gather: the value columns are the ranks' own columns, bit for bit
            assert np.array_equal(val_g, np.concatenate([lc[..., hc * H:] for lc in locs], axis=-1))
            _close(val_g, kv[..., hc * dim:])
        _close(dot_g, dot_raw)
        _close(ksq_g, ksq)

    # fp32 activations: the whole chain (gate, value, write) in fp32
    ref32, x32, ids32 = _make(args, n, x_dtype=mx.float32)
    want32 = ref32(x32, ids32)
    mx.eval(want32)
    outs32, _, _ = _run_split(monkeypatch, ref32, args, x32, ids32, gather=gather)
    for got in outs32:
        assert got.dtype == mx.float32 and got.shape == want32.shape
        _close(got, want32)


def test_both_gathers_are_bit_identical(monkeypatch):
    args = _args()
    ref, x, ids = _make(args, 37)
    mask = mx.array(np.arange(37)[None] % 5 != 2)
    a, _, _ = _run_split(monkeypatch, ref, args, x, ids, mask, gather="out")
    b, _, _ = _run_split(monkeypatch, ref, args, x, ids, mask, gather="value")
    assert np.array_equal(_bits(a[0]), _bits(b[0]))


@pytest.mark.parametrize("gather", E.WKV_TP_GATHERS)
def test_collective_sequence_and_exact_gather_operands(monkeypatch, gather):
    args = _args()
    hc, dim, H, n = args.hc_mult, args.dim, args.dim // 2, 4
    ref, x, ids = _make(args, n)
    outs, ranks, _ = _run_split(monkeypatch, ref, args, x, ids, gather=gather)
    for r in range(2):
        seq = [(d, s) for d, s, _, _ in ranks.calls[r]]
        if gather == "out":      # [B, L, hc, 2] fp32 partials, then the [B, L, hc, dim] output halves in x.dtype
            assert seq == [(mx.float32, (1, n, hc, 2)), (mx.bfloat16, (1, n, hc, dim))]
            op = ranks.calls[r][1][2]
        else:                    # ONE [B, L, 2*hc + dim] fp32 all_sum
            assert seq == [(mx.float32, (1, n, 2 * hc + dim))]
            op = ranks.calls[r][0][2][..., 2 * hc:]
        others = np.ones(dim, bool)
        others[r * H:(r + 1) * H] = False
        assert not np.any(op[..., others]), "a gather operand must be zero outside the rank's columns"
    if gather == "out":          # the gathered output is the ranks' halves side by side, exactly
        halves = [ranks.calls[r][1][2][..., r * H:(r + 1) * H] for r in range(2)]
        assert np.array_equal(np.array(outs[0].astype(mx.float32)), np.concatenate(halves, axis=-1))


# --------------------------------------------------------------------------- 2. token_mask
@pytest.mark.parametrize("gather", E.WKV_TP_GATHERS)
def test_token_mask_false_rows_pass_through_untouched(monkeypatch, gather):
    args = _args()
    n = 16
    ref, x, ids = _make(args, n)
    keep = np.arange(n) % 3 == 1                                           # False rows: image span
    mask = mx.array(~keep[None])
    want = ref(x, ids, mask)
    mx.eval(want)
    outs, _, _ = _run_split(monkeypatch, ref, args, x, ids, mask, gather=gather)
    xf = np.array(x.astype(mx.float32))
    for got in outs:
        gf = np.array(got.astype(mx.float32))
        assert np.array_equal(gf[:, keep], xf[:, keep])                    # gate shut: out == x
        assert not np.array_equal(gf[:, ~keep], xf[:, ~keep])              # the open rows did get a write
        _assert_bf16_match(got, want)


# --------------------------------------------------------------------------- 3. default path
def test_default_path_is_the_old_code_and_issues_no_collective(monkeypatch):
    def boom(*a, **k):
        raise AssertionError("a collective on the unsplit path")

    monkeypatch.setattr(C, "all_sum", boom)
    args = _args()
    for n in LS:
        for x_dtype in (mx.bfloat16, mx.float32):    # fp32 activations expose any fp32 reordering
            ref, x, ids = _make(args, n, x_dtype=x_dtype)
            assert (ref.tp_world, ref.tp_rank, ref.group) == (1, 0, None)
            assert type(ref.wkv) is nn.Linear and ref.wkv.weight.shape == ((HC + 1) * DIM, IN_F)
            for mask in (None, mx.array(np.arange(n)[None] % 2 == 0)):
                got, old = ref(x, ids, mask), _old_call(ref, x, ids, mask)
                mx.eval(got, old)
                assert got.dtype == old.dtype == x_dtype and np.array_equal(_bits(got), _bits(old))


def test_shard_wkv_rejects_what_it_cannot_split():
    e = Engram(_args(), 0)
    with pytest.raises(ValueError):
        e.shard_wkv(_Group(0, 3), 0, 3)               # 64 % 3
    with pytest.raises(ValueError):
        e.shard_wkv(None, 0, 2)                       # no group
    with pytest.raises(ValueError):
        e.shard_wkv(_Group(0, 1), 0, 1)               # world 1
    with pytest.raises(ValueError):
        e.shard_wkv(_Group(2, 2), 2, 2)               # rank out of range
    with pytest.raises(ValueError):
        e.shard_wkv(_Group(0, 2), 0, 2, gather="bogus")
    with pytest.raises(ValueError):                   # neither the full nor the per-rank row count
        e.wkv.weight = mx.zeros((7, IN_F))
        e.shard_wkv(_Group(0, 2), 0, 2)
    assert (e.tp_world, e.group) == (1, None)


# --------------------------------------------------------------------------- 4. loader slicing
def test_row_ranges_follow_the_spec_and_partition_the_weight():
    for hc, dim, world in [(4, 64, 2), (4, 64, 4), (2, 48, 3), (4, 5120, 2)]:
        h = dim // world
        picked = []
        for r in range(world):
            rr = E.wkv_tp_row_ranges(hc, dim, r, world)
            assert rr == [(g * dim + r * h, g * dim + (r + 1) * h) for g in range(hc + 1)]
            picked.append(np.concatenate([np.arange(a, b) for a, b in rr]))
        allp = np.concatenate(picked)
        assert len(allp) == (hc + 1) * dim and np.array_equal(np.sort(allp), np.arange((hc + 1) * dim))
    assert sum(b - a for a, b in E.wkv_tp_row_ranges(4, 5120, 0, 2)) == 12800      # the release: [25600, 6144] -> [12800, 6144]
    w = np.repeat(np.arange(5 * 64, dtype=np.float16)[:, None], 3, axis=1)       # row i holds the value i
    for r in range(2):
        want = np.concatenate([np.arange(g * 64 + r * 32, g * 64 + (r + 1) * 32) for g in range(5)])
        sn = E.slice_wkv_rows(w, 4, 64, r, 2)
        sm = E.slice_wkv_rows(mx.array(w), 4, 64, r, 2)
        assert sn.dtype == np.float16 and sn.flags["C_CONTIGUOUS"] and np.array_equal(sn[:, 0], want)
        assert sm.dtype == mx.float16 and np.array_equal(np.array(sm)[:, 0], want)


class _FakeCk:
    """What ``build_block`` reads of an EXL3 checkpoint: the tensor index and plain reads."""

    def __init__(self, tensors: dict):
        self._t = tensors
        self.index = {k: "fake.safetensors" for k in tensors}
        self.model_dir = "/nonexistent/fake-ckpt"

    def np(self, name):
        return self._t[name]


class _FakeNative:
    def header(self, name):
        return {"shape": [100, HD]}


def _fake_ck(args: ModelArgs, layer_id: int, seed: int = 7) -> _FakeCk:
    """A checkpoint with every plain tensor of one block (no trellis groups); ``engram.wkv.weight``
    is F16 as in the release (the loader keeps it fp32)."""
    mx.random.seed(seed)
    blk = M.Block(layer_id, args)
    t = {}
    for k, v in tree_flatten(blk.parameters()):
        if k.startswith(("engram.embed.", "ffn.experts.")):
            continue                                  # row-on-demand table / routed experts: not plain tensors
        if k == "engram.wkv.weight":
            v = (mx.random.normal(v.shape) * 0.05).astype(mx.float16)
        t[f"layers.{layer_id}.{k}"] = np.array(v.astype(mx.float32) if v.dtype == mx.bfloat16 else v)
    return _FakeCk(t)


def _build(monkeypatch, ck, args, *, flag: bool, world: int, rank: int, group, layer_id: int = 1):
    monkeypatch.setattr(B, "_ENGRAM_WKV_TP", flag)
    monkeypatch.setattr(B, "_SHARD_ATTN", False)     # the fake has no trellis groups to head-split
    monkeypatch.setattr(B, "_SHARD_SHARED", False)
    monkeypatch.setattr(B, "EXPERTS_FACTORY", lambda ck, layer, rank, world: object())
    blk, _ = B.build_block(ck, args, layer_id, native=_FakeNative(), rank=rank, world=world, group=group)
    return blk


@pytest.mark.parametrize("rank", [0, 1])
def test_loader_keeps_exactly_this_ranks_rows(monkeypatch, rank):
    args = _args()
    ck = _fake_ck(args, 1)
    g = _Group(rank, 2)
    blk = _build(monkeypatch, ck, args, flag=True, world=2, rank=rank, group=g)
    e, H = blk.engram, DIM // 2
    full = ck.np("layers.1.engram.wkv.weight")                             # F16 [(hc+1)*dim, in]
    want = np.concatenate([np.arange(gg * DIM + rank * H, gg * DIM + (rank + 1) * H) for gg in range(HC + 1)])
    assert type(e.wkv) is nn.Linear
    assert e.wkv.weight.shape == ((HC + 1) * H, IN_F) and e.wkv.weight.dtype == mx.float32
    assert np.array_equal(np.array(e.wkv.weight), full[want].astype(np.float32))
    assert (e.tp_rank, e.tp_world, e.group, e.tp_gather) == (rank, 2, g, "out")
    # only the engram projection changed shape: every other parameter equals the flag-off build's
    off = _build(monkeypatch, ck, args, flag=False, world=2, rank=rank, group=g)
    on_p, off_p = dict(tree_flatten(blk.parameters())), dict(tree_flatten(off.parameters()))
    assert on_p.keys() == off_p.keys()
    for k in on_p:
        if k != "engram.wkv.weight":
            assert on_p[k].shape == off_p[k].shape and np.array_equal(np.array(on_p[k]), np.array(off_p[k])), k


def test_loader_rank_slices_partition_the_full_weight(monkeypatch):
    args = _args()
    ck = _fake_ck(args, 1)
    full = ck.np("layers.1.engram.wkv.weight").astype(np.float32)
    got = np.zeros_like(full)
    hits = np.zeros(full.shape[0], np.int64)
    for rank in range(2):
        w = np.array(_build(monkeypatch, ck, args, flag=True, world=2, rank=rank, group=_Group(rank, 2)).engram.wkv.weight)
        rows = np.concatenate([np.arange(a, b) for a, b in E.wkv_tp_row_ranges(HC, DIM, rank, 2)])
        got[rows] = w
        hits[rows] += 1
    assert np.all(hits == 1) and np.array_equal(got, full)


@pytest.mark.parametrize("flag,world,group", [(False, 2, _Group(0, 2)), (True, 1, None), (True, 1, _Group(0, 1)), (True, 2, None)])
def test_loader_off_cases_build_the_unchanged_module(monkeypatch, flag, world, group):
    args = _args()
    ck = _fake_ck(args, 1)
    e = _build(monkeypatch, ck, args, flag=flag, world=world, rank=0, group=group).engram
    assert type(e.wkv) is nn.Linear and (e.tp_world, e.group) == (1, None)
    assert e.wkv.weight.shape == ((HC + 1) * DIM, IN_F) and e.wkv.weight.dtype == mx.float32
    assert np.array_equal(np.array(e.wkv.weight), ck.np("layers.1.engram.wkv.weight").astype(np.float32))


def test_loader_split_block_matches_unsplit_block_output(monkeypatch):
    """End to end through the loader: the two ranks' built engram modules vs the world-1 build."""
    args = _args()
    ck = _fake_ck(args, 1)
    n, cols = 4, (args.engram_max_ngram_size - 1) * args.engram_n_heads
    mx.random.seed(3)
    table = _FakeEmbed((0.5 * mx.random.normal((1, n, cols, HD))).astype(mx.float32))
    x = mx.random.normal((1, n, HC, DIM)).astype(mx.bfloat16)
    ids = mx.zeros((1, n, cols), dtype=mx.int32)
    full = _build(monkeypatch, ck, args, flag=True, world=1, rank=0, group=None).engram
    full.embed = table
    want = full(x, ids)
    mx.eval(want, x)
    mods = []
    for rank in range(2):
        e = _build(monkeypatch, ck, args, flag=True, world=2, rank=rank, group=_Group(rank, 2)).engram
        e.embed = table
        mods.append(e)
    ranks = _Ranks(2)
    monkeypatch.setattr(C, "all_sum", ranks.all_sum)

    def fn(r):
        y = mods[r](x, ids)
        mx.eval(y)
        return y

    for got in ranks.run(fn):
        _assert_bf16_match(got, want)


# --------------------------------------------------------------------------- 5. full tiny model
def _model_args() -> ModelArgs:
    """hc_mult=2 (the CPU-tested reference hyper-connection path) and a hashable engram layout."""
    base = dict(vocab_size=256, dim=64, n_layers=4, n_heads=2, head_dim=128, rope_head_dim=16, q_lora_rank=32, o_lora_rank=32, o_groups=2,
                window_size=8, moe_inter_dim=32, n_routed_experts=8, n_shared_experts=1, n_activated_experts=2, compress_ratios=(2, 2, 2, 2),
                kv_source_layers=(0, 2), index_source_layers=(0,), index_n_heads=2, index_head_dim=32, index_topk=8, hc_mult=2, max_seq_len=64,
                engram_layer_ids=(1, 3), engram_max_ngram_size=3, engram_vocab_size=40, engram_n_heads=2, engram_head_dim=HD, engram_pad_id=2)
    a = ModelArgs(**base, engram_num_embeddings=(0, 0))
    primes, _ = build_layout(a)
    return ModelArgs(**base, engram_num_embeddings=tuple(int(s) for s in primes.reshape(2, -1).sum(-1)))


@pytest.mark.parametrize("gather", E.WKV_TP_GATHERS)
@pytest.mark.parametrize("ids", [[[5, 9, 12, 7]], [list(range(3, 3 + 24))]], ids=["verify4", "prefill24"])
def test_tiny_model_forward_with_split_engram_matches_unsplit(monkeypatch, gather, ids):
    args = _model_args()
    token_map = np.arange(256) % 50
    mx.random.seed(5)
    ref = M.Model(args, token_map)
    rng = np.random.default_rng(1)
    for layer in ref.layers:                          # non-trivial fp8 tables (the default is all zeros)
        if layer.engram is not None:
            rows = args.engram_num_embeddings[layer.engram.layer_hash_index]
            layer.engram.embed.weight = mx.array(rng.integers(0, 0x70, size=(rows, HD), dtype=np.uint8))
            layer.engram.embed.scale = mx.array(rng.integers(120, 134, size=(rows, HD // 32), dtype=np.uint8))
    mx.eval(ref.parameters())
    monkeypatch.setattr(M, "_ASYNC_EVAL", False)      # keep each rank's evaluation inside its own turn
    monkeypatch.setattr(C, "_depth", [0])             # the forward's warm-up guard state, restored afterwards
    monkeypatch.setattr(C, "_seen", {})
    tok = mx.array(ids, dtype=mx.int32)
    want = ref(tok, ref.make_cache(1, max_seq_len=64))
    mx.eval(want)

    params = tree_flatten(ref.parameters())
    models = []
    for r in range(2):
        m = M.Model(args, token_map)
        m.load_weights(params)
        for layer in m.layers:
            if layer.engram is not None:
                layer.engram.shard_wkv(_Group(r, 2), r, 2, gather=gather)
        mx.eval(m.parameters())
        models.append(m)
    ranks = _Ranks(2)
    monkeypatch.setattr(C, "all_sum", ranks.all_sum)

    def fn(r):
        y = models[r](tok, models[r].make_cache(1, max_seq_len=64))
        mx.eval(y)
        return y

    outs = ranks.run(fn)
    per_layer = 2 if gather == "out" else 1
    assert [len(c) for c in ranks.calls] == [2 * per_layer, 2 * per_layer]   # two engram layers, nothing else sharded
    assert np.array_equal(_bits(outs[0]), _bits(outs[1]))
    got, ref_l = np.array(outs[0]), np.array(want)
    assert got.shape == ref_l.shape
    np.testing.assert_allclose(got, ref_l, rtol=1e-3, atol=1e-3 * float(np.abs(ref_l).max()))
