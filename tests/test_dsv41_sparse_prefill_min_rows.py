"""DSV41_SPARSE_PREFILL_MIN_ROWS: the fused prefill kernels run only for forwards above max(fence floor, the min-rows floor); the default (0) keeps the old gate."""

import pytest

sa = pytest.importorskip("mlx_lm.models.deepseek_v41.sparse_attention")


def gate(monkeypatch: pytest.MonkeyPatch, kernel: bool, floor: int):
    monkeypatch.setattr(sa, "_PREFILL_KERNEL", kernel)
    monkeypatch.setattr(sa, "_PREFILL_KERNEL_MIN_ROWS", floor)
    return sa._prefill_kernel_rows_ok


def test_the_default_floor_keeps_the_old_gate(monkeypatch: pytest.MonkeyPatch) -> None:
    ok = gate(monkeypatch, True, 0)
    assert not ok(1) and not ok(4) and not ok(sa._FENCE_MIN_ROWS)
    assert ok(sa._FENCE_MIN_ROWS + 1) and ok(1826)


def test_a_floor_keeps_short_forwards_on_the_tiled_path(monkeypatch: pytest.MonkeyPatch) -> None:
    ok = gate(monkeypatch, True, 256)
    assert not ok(18) and not ok(256)           # the 18-token battery prompt and a 256-row chunk stay tiled
    assert ok(257) and ok(1773) and ok(1876)    # real delta prefills keep the kernels


def test_the_kernel_flag_off_is_never_ok(monkeypatch: pytest.MonkeyPatch) -> None:
    ok = gate(monkeypatch, False, 0)
    assert not ok(4096)


def test_a_floor_below_the_fence_floor_changes_nothing(monkeypatch: pytest.MonkeyPatch) -> None:
    ok = gate(monkeypatch, True, 8)
    assert not ok(sa._FENCE_MIN_ROWS) and ok(sa._FENCE_MIN_ROWS + 1)
