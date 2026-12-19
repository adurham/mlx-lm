"""Lagged evaluation: keep the GPU fed while a strip loop's host side builds the next strip.

Several prefill loops (the indexer's coarse and exact passes, the consumer coarse pass, the sparse-attention query tiles) bound the lazy graph's live memory by calling ``mx.eval`` after every strip.
That is a host round trip per strip: the GPU drains, the host notices, builds the next strip's ops, encodes and commits them, and only then does the GPU start again. A delta prefill at 491K makes
~800 of them (measured: GPU busy 7.2 s of an 8.8 s prefill, the gap is host-side bubbles plus collective waits) and every one is idle GPU time.

``Lag(depth)`` replaces ``mx.eval(x)`` with ``lag.step(x)``: the strip is SUBMITTED (``mx.async_eval``) and the host then waits for the strip ``depth`` behind it. While the host waits, the GPU is
running the strip that was just submitted; when the wait returns the host builds the next strip while the GPU is still busy, so the queue never empties. At most ``depth + 1`` strips' transients
are alive at once (the one executing plus ``depth`` queued), against exactly one for the blocking ``mx.eval`` -- pair a lagged loop with a smaller strip to keep the footprint unchanged.

``depth = 0`` is the old behaviour exactly: ``step`` is ``async_eval`` followed at once by ``eval`` of the same arrays, which is ``mx.eval``. No op, shape or dtype changes at any depth, so outputs are
bit-identical; only the times at which the host blocks move. ``drain()`` waits for everything still in flight (call it before the loop's results are consumed, and always on the way out).
"""

from __future__ import annotations

import os
from collections import deque
from typing import Any

import mlx.core as mx


def env_depth(name: str, default: int) -> int:
    """Lag depth from an environment variable (``0`` = blocking, the old behaviour); malformed values fall back to ``default``."""
    raw = os.environ.get(name, "").strip()
    if raw == "":
        return default
    try:
        return max(0, min(8, int(raw)))
    except ValueError:
        return default


class Lag:
    def __init__(self, depth: int) -> None:
        self.depth = max(0, int(depth))
        self._q: deque[tuple[Any, ...]] = deque()

    def step(self, *arrays: Any) -> None:
        """Submit ``arrays`` (this strip's heavy results) and block until the strip ``depth`` behind has finished."""
        arrays = tuple(a for a in arrays if a is not None)
        if not arrays:
            return
        mx.async_eval(*arrays)
        self._q.append(arrays)
        while len(self._q) > self.depth:
            mx.eval(*self._q.popleft())

    def drain(self) -> None:
        while self._q:
            mx.eval(*self._q.popleft())
