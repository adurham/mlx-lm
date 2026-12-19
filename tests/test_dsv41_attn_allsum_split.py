"""DSV41_ATTN_ALLSUM_SPLIT: the row-chunked projection + all_sum is the same function of the rows as one projection + one all_sum (the collective is element-wise over rows)."""
import numpy as np
import pytest

import mlx.core as mx

from mlx_lm.models.deepseek_v41 import attention as A


@pytest.mark.parametrize("n, parts", [(40, 2), (41, 2), (7, 3), (1000, 4), (5, 1), (3, 8)])
def test_chunked_allsum_equals_one_shot(monkeypatch, n, parts):
    calls = []

    def fake_all_sum(x, group=None):               # stands for the cross-rank sum: any element-wise map is enough to pin the chunking
        calls.append(tuple(x.shape))
        return x * 2.0 + 1.0

    monkeypatch.setattr(A._coll, "all_sum", fake_all_sum)
    rng = np.random.default_rng(n * 10 + parts)
    o = mx.array(rng.standard_normal((1, n, 6, 4)).astype(np.float32))
    w = mx.array(rng.standard_normal((24, 5)).astype(np.float32))
    fn = lambda rows: rows.reshape(1, rows.shape[1], -1) @ w                      # a row-wise projection
    got = A._rows_pipelined_allsum(o, fn, object(), parts)
    ref = fake_all_sum(fn(o))
    mx.eval(got, ref)
    assert got.shape == ref.shape == (1, n, 5)
    assert np.array_equal(np.array(got), np.array(ref))
    chunked = calls[:-1]                                                           # the last call is the one-shot reference
    assert sum(c[1] for c in chunked) == n                                         # every row exactly once
    assert len(chunked) == min(parts, n)


def test_split_is_off_by_default():
    assert A._ALLSUM_SPLIT == 1 and A._ALLSUM_SPLIT_MIN_ROWS == 512
