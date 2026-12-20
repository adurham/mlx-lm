"""DSV41_GATE_COMPILE: the router's score -> bias -> negate chain as ONE compiled kernel is BIT-IDENTICAL to the eager chain (same experts, same weights), on CPU and on a Studio's Metal GPU, and launches fewer kernels.

Run from the worktree root:  PYTHONPATH=$PWD python -m pytest tests/test_dsv41_gate_compile.py -q -p no:cacheprovider
"""
import os
import re
import tempfile
import types

import mlx.core as mx
import pytest

from mlx_lm.models.deepseek_v41 import moe

_VIEW = {"Reshape", "Squeeze", "ExpandDims", "Transpose", "BroadcastAxes", "Broadcast", "AsStrided", "Flatten", "Unflatten", "View", "StopGradient", "Depends", "NoOp"}


def _gate(n_experts=384, dim=512, topk=6, norm=True):
    args = types.SimpleNamespace(n_routed_experts=n_experts, n_activated_experts=topk, score_func="sqrtsoftplus", gate_temp=1.0, norm_topk_prob=norm, route_scale=2.5, dim=dim)
    g = moe.Gate(args)
    mx.random.seed(3)
    g.weight = (mx.random.normal((n_experts, dim)) * 0.05).astype(mx.float16)
    g.bias = mx.random.normal((n_experts,)) * 0.3
    return g


def _bits(a):
    return a.view(mx.uint32) if a.dtype == mx.float32 else a


@pytest.mark.parametrize("dtype", [mx.bfloat16, mx.float16, mx.float32])
@pytest.mark.parametrize("rows", [1, 2, 3, 4, 5, 16, 64])
def test_gate_compile_is_bit_identical(monkeypatch, dtype, rows):
    g = _gate()
    bad = []
    for scale in (0.1, 1.0, 8.0):
        for t in range(5):
            x = (mx.random.normal((rows, 512)) * scale).astype(dtype)
            monkeypatch.setattr(moe, "_GATE_COMPILE", False)
            w0, i0 = g(x)
            monkeypatch.setattr(moe, "_GATE_COMPILE", True)
            w1, i1 = g(x)
            mx.eval(w0, i0, w1, i1)
            same_i = bool(mx.array_equal(i0, i1))
            same_w = bool(mx.array_equal(_bits(w0), _bits(w1)))
            if not (same_i and same_w):
                bad.append((scale, t, same_i, same_w))
    assert not bad, bad[:4]


def test_gate_compile_without_norm_and_with_ties(monkeypatch):
    g = _gate(norm=False)
    g.bias = mx.zeros_like(g.bias)                   # many equal biases: ties in the top-k must resolve the same way
    x = mx.zeros((3, 512), dtype=mx.bfloat16)
    monkeypatch.setattr(moe, "_GATE_COMPILE", False)
    w0, i0 = g(x)
    monkeypatch.setattr(moe, "_GATE_COMPILE", True)
    w1, i1 = g(x)
    mx.eval(w0, i0, w1, i1)
    assert bool(mx.array_equal(i0, i1)) and bool(mx.array_equal(_bits(w0), _bits(w1)))


def _launches(fn, *args):
    out = fn(*args)
    path = tempfile.mktemp(suffix=".dot")
    mx.export_to_dot(path, *out)
    txt = open(path).read()
    os.unlink(path)
    labels = [re.split(r"\\n|\s", lab.strip())[0] for lab in re.findall(r'label\s*=\s*"([^"]*)"', txt)]
    return [lab for lab in labels if lab and lab not in _VIEW]


def test_gate_compile_launches_fewer_kernels(monkeypatch):
    g = _gate()
    x = mx.random.normal((4, 512)).astype(mx.bfloat16)
    monkeypatch.setattr(moe, "_GATE_COMPILE", False)
    old = _launches(g, x)
    monkeypatch.setattr(moe, "_GATE_COMPILE", True)
    new = _launches(g, x)
    assert len(new) < len(old), (old, new)
