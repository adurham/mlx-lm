"""topk_select: the NumPy emulation of the radix-select kernel (same algorithm, same tie rule) against the plain reference; the Metal kernel itself is compared on a Studio by depth/topk_bench.py."""
import numpy as np
import pytest

from mlx_lm.models.deepseek_v41 import topk_select as T


@pytest.mark.parametrize("nb, k", [(61412, 536), (30706, 536), (4288, 512), (16384, 512), (2048, 512), (700, 536), (536, 536)])
def test_random_rows_match_the_reference(nb, k):
    rng = np.random.default_rng(nb + k)
    x = rng.standard_normal((5, nb)).astype(np.float32)
    np.testing.assert_array_equal(T.radix_emulation(x, k), T.reference_positions(x, k))


def test_ties_resolve_to_the_lowest_positions():
    rng = np.random.default_rng(3)
    x = np.round(rng.standard_normal((6, 5000)).astype(np.float32) * 2) / 2          # heavy ties: ~20 distinct values
    for k in (1, 7, 100, 536, 1999):
        np.testing.assert_array_equal(T.radix_emulation(x, k), T.reference_positions(x, k))


def test_negative_infinity_ranks_last_and_all_equal_rows_work():
    x = np.full((3, 3000), -np.inf, dtype=np.float32)
    x[0, 10] = 1.0
    x[1, :] = 0.0
    x[2, 5::7] = 2.0
    for k in (1, 50, 400):
        np.testing.assert_array_equal(T.radix_emulation(x, k), T.reference_positions(x, k))


def test_positions_are_ascending_and_exactly_k():
    x = np.random.default_rng(0).standard_normal((4, 9000)).astype(np.float32)
    got = T.radix_emulation(x, 536)
    assert got.shape == (4, 536) and (np.diff(got, axis=-1) > 0).all()
