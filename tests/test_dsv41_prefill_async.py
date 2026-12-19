"""DSV41_PREFILL_ASYNC_COLLECTIVES: multi-row forwards keep host-synchronised collectives until enough deep forwards have completed, then (flag on) run the in-graph path like decode."""
import contextlib

import pytest

import mlx.core as mx

from mlx_lm.models.deepseek_v41 import collective as C
from mlx_lm.models.deepseek_v41 import model as M


class _Fake:
    def __init__(self):
        self.calls = []

    def _forward(self, input_ids, cache, **kw):
        self.calls.append(int(input_ids.shape[1]))
        return "out"


@pytest.fixture
def sync_log(monkeypatch):
    log = []

    @contextlib.contextmanager
    def fake_sync(enabled=True):
        log.append("sync")
        yield

    monkeypatch.setattr(C, "sync_collectives", fake_sync)
    monkeypatch.setattr(M, "_DEEP_FORWARDS", [0])
    return log


def _call(fake, rows):
    return M.Model.__call__(fake, mx.zeros((1, rows), dtype=mx.int32), None)


def test_default_always_syncs_multi_row_forwards(sync_log, monkeypatch):
    monkeypatch.setattr(M, "_PREFILL_ASYNC", False)
    f = _Fake()
    for _ in range(10):
        assert _call(f, 1000) == "out"
    assert sync_log == ["sync"] * 10


def test_async_only_after_enough_deep_forwards_and_only_for_deep_rows(sync_log, monkeypatch):
    monkeypatch.setattr(M, "_PREFILL_ASYNC", True)
    monkeypatch.setattr(M, "_PREFILL_ASYNC_AFTER", 3)
    monkeypatch.setattr(M, "_PREFILL_ASYNC_MIN_ROWS", 512)
    f = _Fake()
    for _ in range(3):                                  # warm-up phase: three deep forwards, all host-synchronised
        _call(f, 600)
    assert sync_log == ["sync"] * 3 and M._DEEP_FORWARDS[0] == 3
    _call(f, 600)                                       # fourth deep forward: in-graph collectives
    assert sync_log == ["sync"] * 3
    _call(f, 100)                                       # a shallow multi-row forward never goes async (and does not count)
    assert sync_log == ["sync"] * 4 and M._DEEP_FORWARDS[0] == 4


def test_flag_is_off_by_default():
    assert M._PREFILL_ASYNC is False and M._PREFILL_ASYNC_AFTER == 6 and M._PREFILL_ASYNC_MIN_ROWS == 512
