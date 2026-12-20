"""DSV41_RMS_SPLIT: the 3-launch RMSNorm equals the 4-launch one BIT FOR BIT, on whatever device MLX runs on (CPU in CI, the Metal GPU when run on a Studio).

The point is exactness, not speed: a numerics change would need the whole quality benchmark, a bit-identical one does not. Run on a Studio too:
  rsync the worktree's mlx_lm + this file to the Studio, then  PYTHONPATH=$PWD ~/repos/exo/.venv/bin/python -m pytest tests/test_dsv41_rms_split.py -q -p no:cacheprovider
"""
import os
import re
import tempfile

import mlx.core as mx
import pytest

from mlx_lm.models.deepseek_v41 import layers

_SHAPES = [(1, 1, 7168), (1, 2, 7168), (1, 4, 7168), (1, 5, 7168), (2, 4, 7168), (1, 4, 1536), (1, 5, 512), (1, 4, 128), (1, 4, 64, 512), (1, 3, 8, 128), (1, 1, 4096)]
_VIEW = {"Reshape", "Squeeze", "ExpandDims", "Transpose", "BroadcastAxes", "Broadcast", "AsStrided", "Flatten", "Unflatten", "View", "StopGradient", "Depends", "NoOp"}
_UINT = {mx.bfloat16: mx.uint16, mx.float16: mx.uint16, mx.float32: mx.uint32}


def _bits(a):
    return a.view(_UINT[a.dtype])


@pytest.mark.parametrize("dtype", [mx.bfloat16, mx.float16, mx.float32])
@pytest.mark.parametrize("eps", [1e-20, 1e-6])
def test_split_is_bit_identical(dtype, eps):
    mx.random.seed(7)
    bad = []
    for shape in _SHAPES:
        w = mx.random.uniform(low=0.2, high=3.0, shape=(shape[-1],)).astype(mx.float32)
        for scale in (1e-3, 1.0, 30.0, 1e3):
            for _ in range(6):
                x = (mx.random.normal(shape) * scale).astype(dtype)
                a, b = layers._rms_c(x, w, eps), layers._rms_split(x, w, eps)
                mx.eval(a, b)
                if not bool(mx.array_equal(_bits(a), _bits(b))):
                    bad.append((shape, scale, int(mx.sum(_bits(a) != _bits(b)).item())))
    assert not bad, "bitwise differences: %r" % bad[:6]


def test_split_with_zero_and_constant_rows():
    for dtype in (mx.bfloat16, mx.float32):
        w = mx.ones((7168,), dtype=mx.float32)
        for x in (mx.zeros((1, 4, 7168), dtype=dtype), mx.full((1, 4, 7168), 3.0, dtype=dtype), mx.full((1, 4, 7168), -1e-4, dtype=dtype)):
            a, b = layers._rms_c(x, w, 1e-20), layers._rms_split(x, w, 1e-20)
            mx.eval(a, b)
            assert bool(mx.array_equal(_bits(a), _bits(b)))


def _launches(fn, *args):
    out = fn(*args)
    path = tempfile.mktemp(suffix=".dot")
    mx.export_to_dot(path, out)
    txt = open(path).read()
    os.unlink(path)
    labels = re.findall(r'label\s*=\s*"([^"]*)"', txt)
    return [lab.split("\\n")[0].split()[0] for lab in labels if lab.split("\\n")[0].split() and lab.split("\\n")[0].split()[0] not in _VIEW]


def test_split_launches_one_kernel_fewer():
    x = mx.random.normal((1, 4, 7168)).astype(mx.bfloat16)
    w = mx.ones((7168,), dtype=mx.float32)
    old, new = _launches(layers._rms_c, x, w, 1e-20), _launches(layers._rms_split, x, w, 1e-20)
    assert len(new) == len(old) - 1, (old, new)


def test_flag_selects_the_path(monkeypatch):
    x = mx.random.normal((1, 2, 512)).astype(mx.bfloat16)
    n = layers.RMSNorm(512, 1e-20)
    monkeypatch.setattr(layers, "_RMS_SPLIT", False)
    a = n(x)
    monkeypatch.setattr(layers, "_RMS_SPLIT", True)
    b = n(x)
    mx.eval(a, b)
    assert bool(mx.array_equal(_bits(a), _bits(b)))
