"""DSV41_MOE_ALLSUM_SPLIT: adding the (sharded) shared expert and all-summing in row chunks is the same function of the rows as doing both on the whole tail at once."""
import numpy as np
import pytest

import mlx.core as mx

from mlx_lm.models.deepseek_v41 import moe as M


@pytest.mark.parametrize("n, parts", [(40, 2), (41, 2), (7, 3), (1000, 4), (5, 1), (3, 8)])
def test_chunked_tail_equals_one_shot(monkeypatch, n, parts):
    calls = []

    def fake_tail(y, group):                      # stands for the cross-rank sum (+ its bf16 payload rounding): any element-wise map pins the chunking
        calls.append(int(y.shape[0]))
        return (y * 2.0 + 1.0).astype(mx.bfloat16).astype(mx.float32)

    monkeypatch.setattr(M, "_all_sum_tail", fake_tail)
    rng = np.random.default_rng(n * 7 + parts)
    y = mx.array(rng.standard_normal((n, 12)).astype(np.float32))
    xf = mx.array(rng.standard_normal((n, 12)).astype(np.float32))
    w = mx.array(rng.standard_normal((12, 12)).astype(np.float32))
    shared = lambda rows: (rows @ w).astype(mx.float16)                           # a row-wise "shared expert"
    got = M._rows_pipelined_tail(y, xf, shared, object(), parts)
    ref = fake_tail(y + shared(xf).astype(mx.float32), object())
    mx.eval(got, ref)
    assert got.shape == ref.shape == (n, 12) and got.dtype == mx.float32
    assert np.array_equal(np.array(got), np.array(ref))
    chunked = calls[:-1]                                                           # the last call is the one-shot reference
    assert sum(chunked) == n and len(chunked) == min(parts, n)


def test_split_is_off_by_default():
    assert M._MOE_ALLSUM_SPLIT == 1 and M._MOE_ALLSUM_SPLIT_MIN_ROWS == 512
