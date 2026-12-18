# LOCAL ADDITION (not vendored).
"""Loading ``engram.wkv.weight`` as fp32 (DSV41_ENGRAM_WKV_F32, default on) must give BIT-IDENTICAL engram outputs to the F16 weight the checkpoint stores.

With bf16 activations and an F16 weight MLX promotes the matmul to fp32 (casting the whole weight into a temporary on every call); with the weight already fp32 the same fp32 product is
computed without the cast. Pinned here on the real ``Engram`` module for decode / verify row counts and a prefill-sized one, and the loader gate is checked.
"""
import mlx.core as mx
import numpy as np
import pytest

from mlx_lm.models.deepseek_v41 import exl3_build as B
from mlx_lm.models.deepseek_v41.config import ModelArgs
from mlx_lm.models.deepseek_v41.engram import Engram

HD = 32


def _args() -> ModelArgs:
    return ModelArgs(vocab_size=256, dim=64, n_layers=4, n_heads=2, head_dim=128, rope_head_dim=16, q_lora_rank=32, o_lora_rank=32, o_groups=2, window_size=8,
                     moe_inter_dim=32, n_routed_experts=8, n_shared_experts=1, n_activated_experts=2, compress_ratios=(2, 2, 2, 2), kv_source_layers=(0, 2),
                     index_source_layers=(0,), index_n_heads=2, index_head_dim=32, index_topk=8, hc_mult=2, max_seq_len=64, engram_layer_ids=(1, 3),
                     engram_max_ngram_size=3, engram_vocab_size=40, engram_n_heads=2, engram_head_dim=HD, engram_pad_id=2, engram_num_embeddings=(100, 100))


class _FakeEmbed:
    """Stands in for the host table: fixed fp32 rows [B, L, cols, hd] whatever the ids."""

    def __init__(self, rows):
        self.rows = rows

    def __call__(self, ids):
        return self.rows[:, : ids.shape[1]]


@pytest.mark.parametrize("n", [1, 4, 8, 64])
def test_fp32_weight_is_bit_identical_to_the_f16_weight(n):
    mx.random.seed(3)
    a = _args()
    eng = Engram(a, 0)
    cols = (a.engram_max_ngram_size - 1) * a.engram_n_heads
    eng.embed = _FakeEmbed((mx.random.normal((1, 64, cols, HD)) * 0.5).astype(mx.float32))
    w16 = (mx.random.normal(eng.wkv.weight.shape) * 0.05).astype(mx.float16)
    x = mx.random.normal((1, n, a.hc_mult, a.dim)).astype(mx.bfloat16)
    ids = mx.zeros((1, n, cols), dtype=mx.int32)
    eng.wkv.weight = w16
    ref = eng(x, ids)
    eng.wkv.weight = w16.astype(mx.float32)
    got = eng(x, ids)
    mx.eval(ref, got)
    assert got.dtype == ref.dtype
    assert np.array_equal(np.array(ref.astype(mx.float32)), np.array(got.astype(mx.float32)))


def test_loader_casts_the_engram_wkv_to_fp32_by_default():
    assert "engram.wkv.weight" in B._FP32_PLAIN
    assert any(s in "layers.1.engram.wkv.weight" for s in B._FP32_PLAIN)        # the loader's substring test
    assert not any(s in "layers.1.engram.embed.scale" for s in ("engram.wkv.weight",))
