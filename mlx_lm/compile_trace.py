# LOCAL ADDITION. DSV41_COMPILE_TRACE=1: how much host time does a NEW row count cost in mx.compile retraces?
"""``install()`` (called from ``mlx_lm/__init__`` when ``DSV41_COMPILE_TRACE=1``, i.e. before any model module compiles anything) wraps ``mx.compile`` so every compiled function records, per call, the wall time of the
call and whether its (shape, dtype, scalar) signature was seen before ON THAT COMPILED FUNCTION. A first-seen signature is a *cold* call: MLX traces the Python body and builds the compiled graph. Calls are lazy
(they build graph nodes, no GPU work), so the call time is host time only; the *excess* of a cold call over the site's mean warm call is the retrace cost. ``snapshot()`` / ``line(prev)`` give a per-prefill summary
(printed on the engine's ``[PREFILLMEM]`` line). Diagnostic only: the wrapper adds one signature walk per compiled call (microseconds), and is off unless the env flag is set.
"""
import functools
import os
import time

import mlx.core as mx

ACTIVE = False
_ORIG = mx.compile
_SITES: dict = {}          # name -> [calls, cold_n, cold_s, warm_n, warm_s]


def _sig(args, kwargs):
    out = []

    def walk(x):
        if isinstance(x, mx.array):
            out.append((tuple(x.shape), str(x.dtype)))
        elif isinstance(x, (list, tuple)):
            for y in x:
                walk(y)
        elif isinstance(x, dict):
            for k in sorted(x, key=str):
                walk(x[k])
        elif isinstance(x, (int, float, bool, str, type(None))):
            out.append(x)
        else:
            out.append(type(x).__name__)

    walk(args)
    walk(kwargs)
    return tuple(out)


def _compile(fun=None, *a, **k):
    if fun is None:
        return lambda f: _compile(f, *a, **k)
    cf = _ORIG(fun, *a, **k)
    name = "%s.%s" % (getattr(fun, "__module__", "?"), getattr(fun, "__qualname__", repr(fun)))
    st = _SITES.setdefault(name, [0, 0, 0.0, 0, 0.0])
    seen: set = set()

    def call(*args, **kwargs):
        key = _sig(args, kwargs)
        t = time.perf_counter()
        try:
            return cf(*args, **kwargs)
        finally:
            dt = time.perf_counter() - t
            st[0] += 1
            if key in seen:
                st[3] += 1
                st[4] += dt
            else:
                seen.add(key)
                st[1] += 1
                st[2] += dt

    try:
        functools.update_wrapper(call, fun)
    except Exception:  # noqa: BLE001
        pass
    return call


def install() -> None:
    global ACTIVE
    if ACTIVE:
        return
    mx.compile = _compile
    ACTIVE = True


def snapshot() -> dict:
    return {k: list(v) for k, v in _SITES.items()}


def stats(prev: dict) -> tuple:
    """(cold calls, cold seconds, estimated retrace seconds, top sites [(excess_s, name, n)]) since ``prev`` (a ``snapshot()``)."""
    cold_n, cold_s, excess, rows = 0, 0.0, 0.0, []
    for k, v in _SITES.items():
        p = prev.get(k, [0, 0, 0.0, 0, 0.0])
        dn, ds = v[1] - p[1], v[2] - p[2]
        if dn <= 0:
            continue
        wmean = (v[4] / v[3]) if v[3] else 0.0           # mean warm call of this site over the whole process so far (0 until a warm call exists: then excess == cold time, an upper bound)
        ex = ds - dn * wmean
        cold_n += dn
        cold_s += ds
        excess += ex
        rows.append((ex, k, dn))
    rows.sort(reverse=True)
    return cold_n, cold_s, excess, rows[:4]


def line(prev: dict) -> str:
    n, s, ex, top = stats(prev)
    tops = " ".join("%s x%d=%.0fms" % (k.rsplit(".", 2)[-2] + "." + k.rsplit(".", 1)[-1] if k.count(".") >= 2 else k, c, e * 1e3) for e, k, c in top)
    return "ctrace cold=%d cold_ms=%.0f est_retrace_ms=%.0f top: %s" % (n, s * 1e3, ex * 1e3, tops or "-")


if os.environ.get("DSV41_COMPILE_TRACE") == "1":
    install()
