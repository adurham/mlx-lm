"""Tests for the Qwen4-MoE native MTP drafter and speculative decode.

Run with the dev mlx_lm on PYTHONPATH, for example:

    PYTHONPATH=/Users/adam.durham/repos/mlx-lm-qwen4 \
        /Users/adam.durham/repos/exo/.venv/bin/python -m pytest \
        tests/test_qwen4_moe_mtp.py -q
"""

import json
from pathlib import Path

import mlx.core as mx
from mlx.utils import tree_flatten

from mlx_lm.models.qwen4_exp_mtp import (
    Model as MTPModel,
    ModelArgs as MTPArgs,
    Qwen4HiddenCapture,
    forward_with_hidden,
    load_qwen4_mtp_drafter,
    speculative_generate_greedy,
)
from mlx_lm.models.qwen4_moe import Model as TargetModel
from mlx_lm.models.qwen4_moe import ModelArgs as TargetArgs
from mlx_lm.models.qwen4_moe import Qwen4LinearCache
from mlx_lm.models.speculative_cache import commit_speculative_round

from test_qwen4_moe import TINY_CONFIG, _greedy_lm


def _build_pair(target_seed=7, drafter_seed=123):
    mx.random.seed(target_seed)
    target = TargetModel(TargetArgs(model_type="qwen4_moe", **TINY_CONFIG))
    target.eval()
    mx.eval(target.parameters())

    mx.random.seed(drafter_seed)
    drafter = MTPModel(
        MTPArgs(model_type="qwen4_exp_mtp", **TINY_CONFIG, block_size=4)
    )
    drafter.eval()
    mx.eval(drafter.parameters())
    return target, drafter


def test_greedy_speculative_decode_matches_plain_decode():
    target, drafter = _build_pair(target_seed=7, drafter_seed=123)
    prompt = mx.array([[1, 2, 3, 4, 1, 2, 3, 4, 1, 2]], dtype=mx.int32)
    plain, _ = _greedy_lm(target, prompt, 16)

    tokens, stats = speculative_generate_greedy(
        target, drafter, prompt, 16, gamma=3
    )
    assert tokens == plain
    assert len(tokens) == 16
    assert stats["rounds"] > 0
    assert 3 * (stats["rounds"] - 1) <= stats["proposed"] <= 3 * stats["rounds"]
    assert stats["accepted"] <= stats["proposed"]


def test_drafts_are_accepted_on_repetitive_prompt():
    target, drafter = _build_pair(target_seed=7, drafter_seed=3)
    prompt = mx.array([[7] * 12], dtype=mx.int32)
    plain, _ = _greedy_lm(target, prompt, 24)

    tokens, stats = speculative_generate_greedy(
        target, drafter, prompt, 24, gamma=3
    )
    assert tokens == plain
    assert len(tokens) == 24
    assert stats["proposed"] > 0
    assert stats["accepted"] > 0
    assert sum(drafter.accept_lens) == stats["accepted"]
    assert sum(drafter.draft_lens) == stats["proposed"]


def test_exo_prefill_path_matches_reference_prefill():
    target, _ = _build_pair(target_seed=7, drafter_seed=123)
    drafters = []
    for _ in range(2):
        mx.random.seed(123)
        drafter = MTPModel(
            MTPArgs(model_type="qwen4_exp_mtp", **TINY_CONFIG, block_size=4)
        )
        drafter.eval()
        mx.eval(drafter.parameters())
        drafters.append(drafter)
    ref, exo = drafters

    prompt = mx.array([[1, 2, 3, 4, 1, 2, 3, 4, 1, 2]], dtype=mx.int32)
    capture = Qwen4HiddenCapture(target)
    capture.install()
    try:
        cache = target.make_cache()
        logits, hidden = forward_with_hidden(target, prompt, cache, capture)
        mx.eval(logits, hidden)
        y = int(mx.argmax(logits[:, -1, :], axis=-1).item())

        ref.reset(target)
        ref.prefill_from_target_hidden(prompt, hidden, y, temp=0.0)
        ref_ids, _ = ref.draft_tokens(hidden[:, -1:, :], y, 3, temp=0.0)

        exo.reset(target)
        exo.predict(hidden[:, :-1], prompt[:, 1:])
        exo_ids, _ = exo.draft_tokens(hidden[:, -1:, :], y, 3, temp=0.0)
    finally:
        capture.restore()

    assert [int(v[0]) for v in ref_ids] == [int(v[0]) for v in exo_ids]
    assert ref._cache[0].offset == exo._cache[0].offset
    assert ref._next_position == exo._next_position


def test_drafter_load_roundtrip_and_config(tmp_path: Path):
    target, drafter = _build_pair(target_seed=7, drafter_seed=123)
    weights = dict(tree_flatten(drafter.parameters()))
    mx.save_safetensors(str(tmp_path / "model.safetensors"), weights)
    config = {
        "model_type": "qwen4_exp_mtp",
        "text_config": {"model_type": "qwen4_moe_text", **TINY_CONFIG},
        "block_size": 2,
        "tie_word_embeddings": False,
    }
    (tmp_path / "config.json").write_text(json.dumps(config))

    loaded, _ = load_qwen4_mtp_drafter(tmp_path, target_model=target)
    assert isinstance(loaded, MTPModel)
    # A single native MTP layer (checkpoint block_size == 2) still defaults to
    # the reference runtime block of 4 total tokens (3 drafts).
    assert loaded.args.block_size == 4

    stripped = loaded.sanitize(
        {"mtp.fc_embedding.weight": mx.zeros((TINY_CONFIG["hidden_size"],) * 2)}
    )
    assert "fc_embedding.weight" in stripped

    prompt = mx.array([[1, 2, 3, 4, 1, 2, 3, 4, 1, 2]], dtype=mx.int32)
    plain, _ = _greedy_lm(target, prompt, 8)
    tokens, _ = speculative_generate_greedy(target, loaded, prompt, 8, gamma=3)
    assert tokens == plain


def test_runtime_block_size_override():
    args = MTPArgs.from_dict(
        {
            "model_type": "qwen4_exp_mtp",
            "text_config": {"model_type": "qwen4_moe_text", **TINY_CONFIG},
            "block_size": 2,
            "draft_block_size": 2,
        }
    )
    assert args.block_size == 2


def _assert_linear_cache_close(a, b, tol=2e-4):
    """Compare two Qwen4LinearCache states array-by-array."""
    assert isinstance(a, Qwen4LinearCache) and isinstance(b, Qwen4LinearCache)
    for slot, (xa, xb) in enumerate(zip(a.cache, b.cache)):
        if xa is None or xb is None:
            assert xa is None and xb is None, f"slot {slot}: {xa} vs {xb}"
            continue
        mx.eval(xa, xb)
        assert tuple(xa.shape) == tuple(xb.shape), f"slot {slot}: {xa.shape} vs {xb.shape}"
        diff = float(
            mx.max(mx.abs(xa.astype(mx.float32) - xb.astype(mx.float32))).item()
        )
        assert diff <= tol, f"slot {slot}: max diff {diff}"


def test_verify_commit_selects_recorded_states_without_replay(monkeypatch):
    """Fork-style commit selects recorded GDN/conv states; no layer replay."""
    import mlx_lm.models.qwen4_moe as qm

    target, _ = _build_pair(target_seed=7, drafter_seed=123)
    lm = target.language_model
    prompt = mx.array([[1, 2, 3, 4, 1, 2, 3, 4, 1, 2]], dtype=mx.int32)
    verify_input = mx.array([[11, 22, 33, 44]], dtype=mx.int32)

    def primed():
        cache = target.make_cache()
        mx.eval(target(prompt, cache=cache))
        return cache

    # Reference caches computed before monkeypatching the layer call.
    ref_partial = primed()
    mx.eval(target(verify_input[:, :2], cache=ref_partial))
    ref_full = primed()
    mx.eval(target(verify_input, cache=ref_full))

    layer_ids = [id(layer) for layer in target.model.layers]
    # Partial accept: accepted=1 => keep first 2 tokens (state after token 1).
    cache = primed()
    hidden, _, tx = lm.speculative_verify_hidden(verify_input, cache)
    mx.eval(hidden)
    assert [id(layer) for layer in target.model.layers] == layer_ids
    # All-accepted: accepted=3 => final state is already correct.
    cache_all = primed()
    hidden_all, _, tx_all = lm.speculative_verify_hidden(verify_input, cache_all)
    mx.eval(hidden_all)
    assert [id(layer) for layer in target.model.layers] == layer_ids

    def fail_layer(*_args, **_kwargs):
        raise AssertionError(
            "speculative commit replayed decoder layers; expected recorded-state selection"
        )

    monkeypatch.setattr(qm.Qwen4DecoderLayer, "__call__", fail_layer)
    commit_speculative_round(lm, cache, tx, 1, 4)
    commit_speculative_round(lm, cache_all, tx_all, 3, 4)

    for a, b in zip(cache, ref_partial):
        if isinstance(a, Qwen4LinearCache):
            _assert_linear_cache_close(a, b)
        elif hasattr(a, "offset"):
            assert a.offset == b.offset
    for a, b in zip(cache_all, ref_full):
        if isinstance(a, Qwen4LinearCache):
            _assert_linear_cache_close(a, b)
        elif hasattr(a, "offset"):
            assert a.offset == b.offset
