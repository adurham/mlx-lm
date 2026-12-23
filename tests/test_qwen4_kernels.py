# Copyright © 2026 Apple Inc.

"""The Metal kernels of Qwen4 against their definition."""

import mlx.core as mx
import mlx.nn as nn
import numpy as np
import pytest
from mlx.utils import tree_map

from mlx_lm.kernels import hyper_connection
from mlx_lm.kernels.rms_norm import rms_norm
from mlx_lm.models.qwen4_moe import (
    ModelArgs,
    Qwen4GatedDeltaNet,
    Qwen4GatedResidual,
    Qwen4LinearCache,
)

metal = pytest.mark.skipif(not mx.metal.is_available(), reason="needs Metal")


def _np(x):
    return np.array(x.astype(mx.float32)).astype(np.float64)


def _random(shape, seed, dtype=mx.bfloat16, scale=1.0):
    return (mx.random.normal(shape, key=mx.random.key(seed)) * scale).astype(dtype)


# RMS norm


def _rms_norm(x, weight, eps, group_size=None):
    x, w = _np(x), _np(weight)
    dims = group_size or x.shape[-1]
    y = x.reshape(*x.shape[:-1], -1, dims)
    y = y / np.sqrt((y**2).mean(axis=-1, keepdims=True) + eps)
    return (y * (1 + w.reshape(-1, dims))).reshape(x.shape)


@pytest.mark.parametrize("dtype", [mx.float32, mx.bfloat16, mx.float16])
@pytest.mark.parametrize(
    "dims,groups", [(128, 1), (256, 1), (2048, 4), (64, 1), (96, 2)]
)
@pytest.mark.parametrize("use_kernel", [True, False])
def test_rms_norm(dims, groups, dtype, use_kernel):
    weight = _random((dims * groups,), 1, mx.bfloat16, 0.05)
    group = dims if groups > 1 else None
    x = _random((2, 3, 5, dims * groups), 2, dtype, 4)
    parts = {
        "all": x,
        "one row": x[:1, 1:2, 2:3],
        "transposed": x.transpose(1, 0, 2, 3),
        "every second row": x[:, :, ::2],
        "a split": mx.split(mx.concatenate([x, x + 1], axis=-1), 2, axis=-1)[1],
        "columns as rows": mx.contiguous(x.swapaxes(-1, -2)).swapaxes(-1, -2),
        "one axis": x[0, 0, 0],
    }
    for name, part in parts.items():
        got = rms_norm(part, weight, 1e-6, group, use_kernel=use_kernel)
        want = _rms_norm(part, weight, 1e-6, group)
        assert got.dtype == dtype and got.shape == part.shape
        limit = {mx.float32: 3e-6, mx.float16: 2e-3, mx.bfloat16: 9e-3}[dtype]
        assert np.abs(_np(got) - want).max() < limit * np.abs(want).max(), name


# Hyper connections


def _site(dims=512, low=64, hc=4, bits=8, group_size=64, dtype=mx.bfloat16, **config):
    mx.random.seed(5)
    args = ModelArgs(hidden_size=dims, hc_lowrank=low, hc_count=hc, **config)
    site = Qwen4GatedResidual(args)
    site.hc_norm.weight = _random((dims * hc,), 6, mx.float32, 0.05)
    nn.quantize(site, group_size=group_size, bits=bits)
    site.update(
        tree_map(
            lambda p: p.astype(dtype) if mx.issubdtype(p.dtype, mx.floating) else p,
            site.parameters(),
        )
    )
    site.eval()
    mx.eval(site.parameters())
    return site


def _dense(linear):
    w = mx.dequantize(
        linear.weight,
        linear.scales,
        linear.biases,
        group_size=linear.group_size,
        bits=linear.bits,
    )
    return _np(w)


def _definition(site, streams, pending):
    hc, dims = site.hc_count, site.hidden_size
    h = _np(streams).reshape(-1, hc, dims)
    if pending is not None:
        x, gates = (_np(p) for p in pending)
        h = h + x.reshape(-1, 1, dims) * gates.reshape(-1, hc, 1)
    normed = h / np.sqrt((h**2).mean(axis=-1, keepdims=True) + site.hc_norm.eps)
    normed = normed * (1 + _np(site.hc_norm.weight).reshape(hc, dims))
    flat = normed.reshape(len(h), -1)
    low = flat @ _dense(site.input_mix_weight_down).T / hc
    low = low / (1 + np.exp(-low))
    up = 1 / (1 + np.exp(-low @ _dense(site.input_mix_weight_up).T))
    mixed = (up.reshape(-1, hc, dims) * normed).mean(axis=1)
    gates = 2 / (1 + np.exp(-flat @ _dense(site.block_inject_weight).T / hc))
    return mixed, h.reshape(len(h), -1), gates


@metal
@pytest.mark.parametrize("tokens", [1, 2, 3, 8])
@pytest.mark.parametrize("pending", [False, True])
@pytest.mark.parametrize("shape", [(512, 64, 4), (2048, 256, 4), (1024, 128, 2)])
def test_hyper_connection(shape, tokens, pending, monkeypatch):
    dims, low, hc = shape
    site = _site(dims, low, hc)
    streams = _random((tokens, 1, dims * hc), 7, scale=3)
    extra = None
    if pending:
        extra = (_random((tokens, 1, dims), 8), _random((tokens, 1, hc), 9))

    calls, mix = [], hyper_connection.mix
    monkeypatch.setattr(
        hyper_connection, "mix", lambda *args: calls.append(1) or mix(*args)
    )
    fused = site.mix(streams, extra)
    assert calls == [1]
    monkeypatch.setattr(hyper_connection, "MAX_TOKENS", 0)
    ops = site.mix(streams, extra)
    assert calls == [1]

    want = _definition(site, streams, extra)
    for got, plain, exact in zip(fused, ops, want):
        assert got.shape == plain.shape and got.dtype == plain.dtype == mx.bfloat16
        exact = exact.reshape(got.shape)
        size = np.abs(exact).max()
        error = np.abs(_np(got) - exact).max() / size
        assert error < 0.02
        # as close to the definition as the ops are
        assert error < 1.5 * np.abs(_np(plain) - exact).max() / size + 0.004


@metal
def test_hyper_connection_uses_the_ops_for_other_sites():
    x = _random((1, 1, 2048), 7)
    assert _site()._fused(x)
    assert not _site()._fused(_random((1, 9, 2048), 7))
    assert not _site(bits=4)._fused(x)
    assert not _site(dtype=mx.float32)._fused(x.astype(mx.float32))
    assert not _site(dims=256)._fused(_random((1, 1, 1024), 7))
    assert not _site(group_size=32, low=1024)._fused(x)
    training = _site()
    training.train()
    assert not training._fused(x)
    # new weights are checked again
    site = _site()
    assert site._fused(x)
    site.input_mix_weight_down = nn.Linear(2048, 64, bias=False)
    assert not site._fused(x)


# Linear attention: one token at a time takes other ops than a prompt


@pytest.mark.parametrize("dtype", [mx.float32, mx.bfloat16])
def test_linear_attention_step_by_step(dtype):
    mx.random.seed(1)
    args = ModelArgs(
        hidden_size=64,
        linear_num_value_heads=4,
        linear_num_key_heads=2,
        linear_key_head_dim=32,
        linear_value_head_dim=32,
    )
    layer = Qwen4GatedDeltaNet(args)
    layer.update(tree_map(lambda p: p.astype(dtype), layer.parameters()))
    layer.eval()
    x = _random((2, 21, 64), 3, dtype)
    whole = Qwen4LinearCache(2)
    want = layer(x, cache=whole)
    cache = Qwen4LinearCache(2)
    outs = [layer(x[:, :7], cache=cache)]
    outs += [layer(x[:, i : i + 1], cache=cache) for i in range(7, 21)]
    got = mx.concatenate(outs, axis=1)
    limit = 1e-5 if dtype == mx.float32 else 0.03
    assert np.abs(_np(got) - _np(want)).max() < limit * np.abs(_np(want)).max()
    for a, b in zip(cache.cache, whole.cache):
        assert np.abs(_np(a) - _np(b)).max() < limit * np.abs(_np(b)).max()
