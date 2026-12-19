"""DSV41_TOPK_KERNEL plumbing: with the radix kernel replaced by its NumPy reference, top_blocks and the candidate publisher return the same sets as the argpartition path."""
import numpy as np
import pytest

import mlx.core as mx

from mlx_lm.models.deepseek_v41 import indexer_hierarchical as H
from mlx_lm.models.deepseek_v41 import topk_select as T


@pytest.fixture
def kernel_on(monkeypatch):
    def fake(x, k):
        return mx.array(T.reference_positions(np.array(x), int(k)))
    monkeypatch.setattr(H, "_TOPK_KERNEL", True)
    monkeypatch.setattr(T, "supported", lambda x, k: True)
    monkeypatch.setattr(T, "topk_positions", fake)


def test_top_blocks_same_set_and_sorted(kernel_on):
    rng = np.random.default_rng(1)
    bm = mx.array(rng.standard_normal((1, 7, 3000)).astype(np.float32))
    got = np.array(H.top_blocks(bm, 536))
    H_off = H._TOPK_KERNEL
    H._TOPK_KERNEL = False
    try:
        ref = np.array(H.top_blocks(bm, 536))
    finally:
        H._TOPK_KERNEL = H_off
    np.testing.assert_array_equal(got, ref)
    assert (np.diff(got, axis=-1) > 0).all()


def test_candidate_publisher_same_mask(kernel_on):
    rng = np.random.default_rng(2)
    nbb, n, blk = 500, 5, 8
    bm = mx.array(rng.standard_normal((1, n, nbb)).astype(np.float32))
    lens = mx.array((np.arange(n)[:, None] * 700 + 3000).astype(np.int32))
    ids_on = []
    m_on = np.array(H.candidate_mask_from_block_maxima(bm, lens, 200, blk, ids_on))
    H._TOPK_KERNEL = False
    ids_off = []
    m_off = np.array(H.candidate_mask_from_block_maxima(bm, lens, 200, blk, ids_off))
    np.testing.assert_array_equal(m_on, m_off)
    np.testing.assert_array_equal(np.sort(np.array(ids_on[0][0]), axis=-1), np.sort(np.array(ids_off[0][0]), axis=-1))


def test_flag_is_off_by_default():
    assert H._TOPK_KERNEL is False
