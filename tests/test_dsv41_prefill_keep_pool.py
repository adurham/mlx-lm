# LOCAL ADDITION (not vendored).
"""``DSV41_PREFILL_KEEP_POOL_ROWS``: a short prefill leaves the allocator pool alone; default behaviour (clears) is unchanged.

Uses the tiny real ``deepseek_v41.Model`` on CPU (same fixture idea as test_dsv41_fence_hook.py) and counts ``mx.clear_cache`` calls.
"""
import mlx.core as mx
import numpy as np
import pytest

from mlx_lm.models.deepseek_v41 import prefill as PF
from mlx_lm.models.deepseek_v41.config import ModelArgs
from mlx_lm.models.deepseek_v41.model import Model

ROWS = 8


def toy_args() -> ModelArgs:
    return ModelArgs(
        vocab_size=256, dim=64, n_layers=4,
        n_heads=2, head_dim=128, rope_head_dim=16,
        q_lora_rank=32, o_lora_rank=32, o_groups=2, window_size=8,
        moe_inter_dim=32, n_routed_experts=8, n_shared_experts=1,
        n_activated_experts=2, compress_ratios=(2, 2, 2, 2),
        kv_source_layers=(0, 2), index_source_layers=(0,),
        index_n_heads=2, index_head_dim=32, index_topk=8,
        hc_mult=2, max_seq_len=64)


@pytest.fixture
def model() -> Model:
    mx.random.seed(7)
    m = Model(toy_args())
    mx.eval(m.parameters())
    return m


@pytest.fixture
def clears(monkeypatch):
    calls = []
    real = mx.clear_cache
    monkeypatch.setattr(mx, "clear_cache", lambda: (calls.append(1), real())[1])
    return calls


def run(m, **kw):
    PF.prefill(m, np.arange(ROWS, dtype=np.int64), m.make_cache(), chunk=2, clear_cache_every=2, **kw)


def test_default_clears_periodically_and_at_the_end(model, clears, monkeypatch):
    monkeypatch.setattr(PF, "KEEP_POOL_ROWS", 0)
    run(model)
    assert len(clears) == 2                      # after chunk 2 (rows left) + the final clear


def test_a_short_prefill_keeps_the_pool(model, clears, monkeypatch):
    monkeypatch.setattr(PF, "KEEP_POOL_ROWS", ROWS)
    run(model)
    assert clears == []


def test_a_prefill_longer_than_the_limit_still_clears(model, clears, monkeypatch):
    monkeypatch.setattr(PF, "KEEP_POOL_ROWS", ROWS - 1)
    run(model)
    assert len(clears) == 2


def test_outputs_are_identical_with_and_without_the_clears(model, monkeypatch):
    monkeypatch.setattr(PF, "KEEP_POOL_ROWS", 0)
    a = PF.prefill(model, np.arange(ROWS, dtype=np.int64), model.make_cache(), chunk=2, clear_cache_every=2)
    monkeypatch.setattr(PF, "KEEP_POOL_ROWS", ROWS)
    b = PF.prefill(model, np.arange(ROWS, dtype=np.int64), model.make_cache(), chunk=2, clear_cache_every=2)
    mx.eval(a, b)
    assert np.array_equal(np.array(a.astype(mx.float32)), np.array(b.astype(mx.float32)))
