# LOCAL ADDITION (not vendored). The host-engram forward path: deferred hashing + chained prefetch on a REAL tiny deepseek_v41.Model (CPU).
"""A decode / verify forward with host-resident engram tables (production: ``exl3_build`` replaces each ``engram.embed`` with a ``LazyEngramTable``).

Pins: (1) the output is bit-identical with the deferred host read on / off and the prefetch chain on / off; (2) the order of events -- with the deferral the ids are read back
and hashed only after layer 0 has been built, without it before; (3) every table is prefetched exactly once per forward, before its use, and a prefill-sized forward keeps the
all-at-once shape.

Usage::

    PYTHONPATH=. <venv>/bin/python -m pytest tests/test_dsv41_engram_forward.py -q
"""
from __future__ import annotations

import os
import tempfile

import mlx.core as mx
import numpy as np
import pytest

from mlx_lm.models.deepseek_v41 import exl3_build as B
from mlx_lm.models.deepseek_v41 import model as M
from mlx_lm.models.deepseek_v41.config import ModelArgs
from mlx_lm.models.deepseek_v41.engram import build_layout

HD = 32                    # engram_head_dim == dequantised row width == fp8 bytes per row (one scale byte per 32)


def _args() -> ModelArgs:
    base = dict(vocab_size=256, dim=64, n_layers=4, n_heads=2, head_dim=128, rope_head_dim=16, q_lora_rank=32, o_lora_rank=32, o_groups=2,
                window_size=8, moe_inter_dim=32, n_routed_experts=8, n_shared_experts=1, n_activated_experts=2, compress_ratios=(2, 2, 2, 2),
                kv_source_layers=(0, 2), index_source_layers=(0,), index_n_heads=2, index_head_dim=32, index_topk=8, hc_mult=2, max_seq_len=64,
                engram_layer_ids=(1, 3), engram_max_ngram_size=3, engram_vocab_size=40, engram_n_heads=2, engram_head_dim=HD, engram_pad_id=2)
    a = ModelArgs(**base, engram_num_embeddings=(0, 0))
    primes, _ = build_layout(a)
    return ModelArgs(**base, engram_num_embeddings=tuple(int(s) for s in primes.reshape(2, -1).sum(-1)))


class _Shard:
    def __init__(self, fd, header):
        self._fd, self.header, self.base = fd, header, 0

    def _open(self):
        return self._fd


class _Ck:
    def __init__(self, fd, header):
        self._sh, self._h = _Shard(fd, header), header

    def header(self, name):
        return self._h[name]

    def _shard(self, name):
        return self._sh


class _Table(B.LazyEngramTable):
    """The production table, recording when each prefetch / use happens."""
    log: list = []

    def prefetch(self, indices, urgent=False):
        _Table.log.append(("prefetch", self._w))
        super().prefetch(indices, urgent=urgent)

    def __call__(self, indices):
        _Table.log.append(("use", self._w))
        return super().__call__(indices)


@pytest.fixture
def toy(tmp_path):
    args = _args()
    token_map = np.arange(256) % 50
    mx.random.seed(5)
    m = M.Model(args, token_map)
    mx.eval(m.parameters())
    rng = np.random.default_rng(1)
    fds = []
    for li, layer in enumerate(m.layers):
        if layer.engram is None:
            continue
        rows = args.engram_num_embeddings[layer.engram.layer_hash_index]
        w = rng.integers(0, 0x70, size=(rows, HD), dtype=np.uint8)
        s = rng.integers(120, 134, size=(rows, HD // 32), dtype=np.uint8)
        p = tmp_path / ("t%d.bin" % li)
        p.write_bytes(w.tobytes() + s.tobytes())
        fd = os.open(str(p), os.O_RDONLY)
        fds.append(fd)
        hdr = {"layers.%d.engram.embed.weight" % li: {"data_offsets": [0, rows * HD], "shape": [rows, HD]},
               "layers.%d.engram.embed.scale" % li: {"data_offsets": [rows * HD, rows * (HD + HD // 32)], "shape": [rows, HD // 32]}}
        layer.engram.embed = _Table(_Ck(fd, hdr), li)
    m._host_engram = True
    _Table.log = []
    yield m
    for fd in fds:
        os.close(fd)


def _run(m, ids, defer: bool, chain: bool):
    saved = (M._ENGRAM_DEFER, M._ENGRAM_CHAIN)
    M._ENGRAM_DEFER, M._ENGRAM_CHAIN = defer, chain
    try:
        _Table.log = []
        cache = m.make_cache(1, max_seq_len=64)
        out = m(mx.array(ids, dtype=mx.int32), cache, return_taps=False, argmax=False)
        mx.eval(out)
        return np.array(out.astype(mx.float32)), list(_Table.log)
    finally:
        M._ENGRAM_DEFER, M._ENGRAM_CHAIN = saved


IDS_DECODE = [[5, 9, 12, 7]]            # a verify batch: 4 rows
IDS_PREFILL = [list(range(3, 3 + 24))]  # more than 16 rows


@pytest.mark.parametrize("defer,chain", [(True, True), (True, False), (False, True), (False, False)])
def test_decode_output_is_bit_identical_in_every_configuration(toy, defer, chain):
    ref, _ = _run(toy, IDS_DECODE, defer=False, chain=False)
    got, _ = _run(toy, IDS_DECODE, defer=defer, chain=chain)
    np.testing.assert_array_equal(got, ref)


def test_every_table_is_prefetched_once_before_its_use(toy):
    _, log = _run(toy, IDS_DECODE, defer=True, chain=True)
    t1, t3 = "layers.1.engram.embed.weight", "layers.3.engram.embed.weight"
    assert log == [("prefetch", t1), ("use", t1), ("prefetch", t3), ("use", t3)]


def test_chain_off_issues_every_prefetch_up_front(toy):
    _, log = _run(toy, IDS_DECODE, defer=True, chain=False)
    t1, t3 = "layers.1.engram.embed.weight", "layers.3.engram.embed.weight"
    assert log == [("prefetch", t1), ("prefetch", t3), ("use", t1), ("use", t3)]


def test_prefill_sized_forward_keeps_the_old_shape_and_output(toy):
    ref, _ = _run(toy, IDS_PREFILL, defer=False, chain=False)
    got, log = _run(toy, IDS_PREFILL, defer=True, chain=True)
    np.testing.assert_array_equal(got, ref)
    t1, t3 = "layers.1.engram.embed.weight", "layers.3.engram.embed.weight"
    assert log == [("prefetch", t1), ("prefetch", t3), ("use", t1), ("use", t3)]


def test_deferral_reads_the_ids_back_only_after_layer_0_is_built(toy, monkeypatch):
    events: list = []
    orig_call = M.Block.__call__

    def block_call(self, *a, **k):
        events.append(("layer", self.layer_id))
        return orig_call(self, *a, **k)

    monkeypatch.setattr(M.Block, "__call__", block_call)
    orig_hash = toy.engram_hasher.__class__.__call__

    def hash_call(self, *a, **k):
        events.append(("hash",))
        return orig_hash(self, *a, **k)

    monkeypatch.setattr(toy.engram_hasher.__class__, "__call__", hash_call)
    _run(toy, IDS_DECODE, defer=True, chain=True)
    assert events.index(("hash",)) > events.index(("layer", 0))
    assert events.index(("hash",)) < events.index(("layer", 1))
    events.clear()
    _run(toy, IDS_DECODE, defer=False, chain=True)
    assert events.index(("hash",)) < events.index(("layer", 0))