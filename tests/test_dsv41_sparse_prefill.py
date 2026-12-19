"""sparse_prefill: the fused prefill sparse-attention kernels against the tiled MLX path (Metal only; skipped elsewhere)."""
import numpy as np
import pytest

import mlx.core as mx

from mlx_lm.models.deepseek_v41 import sparse_attention as SA
from mlx_lm.models.deepseek_v41 import sparse_prefill as SP

pytestmark = pytest.mark.skipif(not SP.available(), reason="needs Metal")


def _case(m, h, window, topk, pool, seed=3):
    rng = np.random.default_rng(seed)
    wp = window
    n1 = wp + m
    q = mx.array(rng.standard_normal((1, m, h, 512)).astype(np.float32) * 0.8).astype(mx.bfloat16)
    kv = mx.array(rng.standard_normal((1, n1, 512)).astype(np.float32)).astype(mx.bfloat16)
    kv2 = mx.array(rng.standard_normal((1, pool, 512)).astype(np.float32)).astype(mx.bfloat16)
    sink = mx.array(rng.standard_normal((h,)).astype(np.float32) * 0.5)
    ii, jj = np.arange(m)[:, None], np.arange(window)[None, :]
    widx = np.maximum(ii + wp - window + 1, 0) + jj
    widx = np.where(widx > ii + wp, -1, widx).astype(np.int32)
    cidx = np.sort(rng.integers(0, pool, size=(m, topk)), axis=1).astype(np.int32) + n1
    cidx[rng.random(cidx.shape) < 0.05] = -1
    cidx[m // 2, :] = -1
    return q, kv, kv2, sink, mx.array(np.concatenate([widx, cidx], axis=1)[None]), n1


@pytest.mark.parametrize("m,h,window,topk,pool", [(300, 32, 128, 512, 5000), (70, 16, 64, 100, 900), (513, 32, 128, 512, 20000)])
def test_matches_the_tiled_path(m, h, window, topk, pool):
    q, kv, kv2, sink, idx, split = _case(m, h, window, topk, pool)
    scale = 512 ** -0.5
    ref = np.array(SA.sparse_attn(q, kv, sink, idx, scale, chunk=256, kv2=kv2, split=split).astype(mx.float32))
    got = np.array(SP.sparse_attn_prefill(q, kv, sink, idx, scale, kv2=kv2, split=split, rows=128).astype(mx.float32))
    assert not np.isnan(got).any()
    rel = np.abs(ref - got) / np.maximum(np.abs(ref), 1e-6)
    assert np.mean(rel > 1e-2) < 1e-3 and np.abs(ref - got).max() < 0.05


def test_fully_masked_row_is_zero():
    q, kv, kv2, sink, idx, split = _case(40, 32, 8, 16, 300)
    idx = mx.array(np.full((1, 40, 24), -1, dtype=np.int32))
    out = np.array(SP.sparse_attn_prefill(q, kv, sink, idx, 0.044, kv2=kv2, split=split).astype(mx.float32))
    assert (out == 0).all()
