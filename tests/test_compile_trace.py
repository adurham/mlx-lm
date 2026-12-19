"""DSV41_COMPILE_TRACE: the mx.compile wrapper counts a first-seen signature as cold and a repeated one as warm, per compiled function object."""
import importlib

import mlx.core as mx
import pytest


@pytest.fixture
def ct():
    from mlx_lm import compile_trace as c
    orig = c._ORIG
    c._SITES.clear()
    c.install()
    yield c
    mx.compile = orig
    c.ACTIVE = False
    c._SITES.clear()


def test_cold_then_warm_per_signature(ct):
    @mx.compile
    def f(x):
        return x * 2 + 1

    prev = ct.snapshot()
    a = mx.ones((4, 8))
    mx.eval(f(a), f(a), f(a))
    n, s, ex, top = ct.stats(prev)
    assert n == 1                                            # one signature -> one cold call, two warm
    mx.eval(f(mx.ones((5, 8))))                              # a new row count: cold again
    assert ct.stats(prev)[0] == 2
    assert "ctrace cold=2" in ct.line(prev)


def test_per_instance_closures_each_pay_their_own_cold_call(ct):
    fns = [mx.compile(lambda x, k=k: x + k) for k in range(5)]
    a = mx.ones((3, 3))
    prev = ct.snapshot()
    mx.eval([f(a) for f in fns])
    assert ct.stats(prev)[0] == 5                            # 5 compiled objects, same signature: 5 traces (the cost a shared compiled function would not pay)
    prev = ct.snapshot()
    mx.eval([f(a) for f in fns])
    assert ct.stats(prev)[0] == 0


def test_results_unchanged(ct):
    f = mx.compile(lambda x, y: mx.where(x > y, x, y))
    a, b = mx.arange(10).astype(mx.float32), mx.full((10,), 4.5)
    assert mx.array_equal(f(a, b), mx.where(a > b, a, b)).item()
