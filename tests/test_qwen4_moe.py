"""Correctness tests for the mlx_lm Qwen4-MoE port.

Run with the dev mlx_lm on PYTHONPATH, for example:

    PYTHONPATH=/Users/adam.durham/repos/mlx-lm-qwen4 \
        /Users/adam.durham/repos/exo/.venv/bin/python -m pytest \
        tests/test_qwen4_moe.py -q
"""

import copy
import json
import os
import sys
import types
from pathlib import Path
from types import SimpleNamespace

import mlx.core as mx
import pytest
from mlx.utils import tree_flatten, tree_map

from mlx_lm.models import qwen4_moe, qwen4_qsa
from mlx_lm.models.cache import KVCache, trim_prompt_cache
from mlx_lm.models.qwen4_moe import Model, ModelArgs
from mlx_lm.generate import _merge_caches

TINY_CONFIG = dict(
    hidden_size=64,
    num_hidden_layers=4,
    num_attention_heads=2,
    num_key_value_heads=1,
    head_dim=32,
    linear_num_value_heads=4,
    linear_num_key_heads=2,
    linear_key_head_dim=32,
    linear_value_head_dim=32,
    linear_conv_kernel_dim=4,
    num_experts=4,
    num_experts_per_tok=2,
    shared_expert_intermediate_size=16,
    moe_intermediate_size=16,
    rms_norm_eps=1e-6,
    vocab_size=64,
    max_position_embeddings=128,
    hc_count=4,
    hc_lowrank=8,
    full_attention_interval=4,
    ple_layer_ids=[2],
    ple_embed_dim=32,
    ple_conv_kernel_size=4,
    ngram_size=3,
    heads_per_ngram=2,
    ngram_vocab_size_base=64,
    make_ngram_vocab_size_divisible_by=16,
    split_ngram_parts=4,
    seed=1234,
    indexer_n_heads=2,
    indexer_kv_heads=1,
    indexer_head_dim=32,
    indexer_budget=8,
    indexer_compress_ratio=4,
    output_gate_type="sigmoid",
    hidden_act="silu",
    norm_topk_prob=True,
    eos_token_id=5,
    tie_word_embeddings=False,
    attention_bias=False,
    rope_parameters={
        "type": "default",
        "mrope_section": [11, 11, 10],
        "rope_theta": 10000,
        "partial_rotary_factor": 0.25,
    },
)

TOKENS = mx.array([[1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14]], dtype=mx.int32)


def _load_vlm_reference():
    """Import the qwen4_exp reference from the mlx_vlm fork.

    The exo venv carries an older mlx_vlm without qwen4_exp. Fall back to
    loading the subpackage from the llm/current site-packages without running
    its top-level __init__ (which would pull the python3.12 numpy build).
    """

    try:
        from mlx_vlm.models.qwen4_exp.config import TextConfig
        from mlx_vlm.models.qwen4_exp.language import LanguageModel

        return TextConfig, LanguageModel
    except Exception:
        pass

    root = os.environ.get(
        "MLX_VLM_REF_ROOT",
        "/Users/adam.durham/llm/current/lib/python3.12/site-packages/mlx_vlm",
    )
    if not os.path.isdir(os.path.join(root, "models", "qwen4_exp")):
        raise RuntimeError("mlx_vlm qwen4_exp reference implementation is unavailable")

    for name in list(sys.modules):
        if name == "mlx_vlm" or name.startswith("mlx_vlm."):
            del sys.modules[name]
    stubs = (
        ("mlx_vlm", root),
        ("mlx_vlm.models", root + "/models"),
        ("mlx_vlm.speculative", root + "/speculative"),
        ("mlx_vlm.models.qwen4_exp", root + "/models/qwen4_exp"),
        ("mlx_vlm.models.qwen3_5", root + "/models/qwen3_5"),
        ("mlx_vlm.models.qwen3_vl", root + "/models/qwen3_vl"),
        ("mlx_vlm.models.qwen3_5_moe", root + "/models/qwen3_5_moe"),
    )
    for name, path in stubs:
        module = types.ModuleType(name)
        module.__path__ = [path]
        sys.modules[name] = module

    from mlx_vlm.models.qwen4_exp.config import TextConfig
    from mlx_vlm.models.qwen4_exp.language import LanguageModel

    return TextConfig, LanguageModel


def _cast(model, dtype):
    model.update(
        tree_map(
            lambda p: (
                p.astype(dtype) if mx.issubdtype(p.dtype, mx.floating) else p
            ),
            model.parameters(),
        )
    )
    return model


def _build_pair(dtype=mx.float32):
    TextConfig, VlmLanguageModel = _load_vlm_reference()
    mx.random.seed(0)
    vlm_args = TextConfig(model_type="qwen4_moe_text", **TINY_CONFIG)
    vlm_cfg = SimpleNamespace(
        vision_config=SimpleNamespace(spatial_merge_size=1),
        image_token_id=248056,
        video_token_id=248057,
        vision_start_token_id=248053,
    )
    lm_vlm = VlmLanguageModel(vlm_args, vlm_cfg)
    mx.eval(lm_vlm.parameters())

    model = Model(ModelArgs(model_type="qwen4_moe", **TINY_CONFIG))
    vlm_params = dict(tree_flatten(lm_vlm.parameters()))
    weights = {"language_model." + key: value for key, value in vlm_params.items()}
    sanitized = model.sanitize(weights)
    our_params = dict(tree_flatten(model.parameters()))
    assert set(sanitized) == set(our_params)
    model.load_weights(list(sanitized.items()), strict=True)
    lm_vlm.eval()
    model.eval()

    if dtype != mx.float32:
        _cast(lm_vlm, dtype)
        _cast(model, dtype)
    return lm_vlm, model


def _vlm_logits(lm, tokens, cache=None):
    return lm(tokens, cache=cache).logits


def _greedy_vlm(lm, prompt, steps):
    cache = lm.make_cache()
    tokens = []
    logits = None
    nxt = prompt
    for _ in range(steps):
        logits = _vlm_logits(lm, nxt, cache=cache)
        nxt = mx.argmax(logits[:, -1], axis=-1)[:, None]
        tokens.append(int(nxt.item()))
    return tokens, logits


def _greedy_lm(model, prompt, steps):
    cache = model.make_cache()
    tokens = []
    logits = None
    nxt = prompt
    for _ in range(steps):
        logits = model(nxt, cache=cache)
        nxt = mx.argmax(logits[:, -1], axis=-1)[:, None]
        tokens.append(int(nxt.item()))
    return tokens, logits


def test_parity_with_mlx_vlm_forward_and_greedy():
    lm_vlm, model = _build_pair()

    vlm_out = _vlm_logits(lm_vlm, TOKENS)
    lm_out = model(TOKENS)
    mx.eval(vlm_out, lm_out)
    diff = float(mx.max(mx.abs(vlm_out - lm_out)).item())
    print(f"fp32 full forward max abs diff: {diff:.6g}")
    assert diff < 2e-4

    prompt = mx.array([[3, 1, 4, 1, 5, 9, 2]], dtype=mx.int32)
    vlm_tokens, _ = _greedy_vlm(lm_vlm, prompt, 6)
    lm_tokens, _ = _greedy_lm(model, prompt, 6)
    assert vlm_tokens == lm_tokens


def test_parity_bf16_sparse_qsa():
    lm_vlm, model = _build_pair(mx.bfloat16)

    vlm_out = _vlm_logits(lm_vlm, TOKENS)
    lm_out = model(TOKENS)
    mx.eval(vlm_out, lm_out)
    diff = float(mx.max(mx.abs(vlm_out - lm_out)).item())
    print(f"bf16 full forward max abs diff: {diff:.6g}")
    # Tiny random weights produce near-tied bf16 logits, so greedy tokens are
    # not compared here; fp32 greedy parity is checked above.
    assert diff < 5e-2


def test_incremental_decode_matches_full_forward():
    lm_vlm, model = _build_pair()
    tokens = TOKENS

    full = model(tokens)
    mx.eval(full)
    for prefill_len in (1, 4, 7, 13):
        cache = model.make_cache()
        parts = [model(tokens[:, :prefill_len], cache=cache)]
        for idx in range(prefill_len, tokens.shape[1]):
            parts.append(model(tokens[:, idx : idx + 1], cache=cache))
        incremental = mx.concatenate(parts, axis=1)
        mx.eval(incremental)
        diff = float(mx.max(mx.abs(full - incremental)).item())
        print(f"incremental prefill={prefill_len} max abs diff: {diff:.6g}")
        assert diff < 2e-5
        assert mx.array_equal(
            mx.argmax(full, axis=-1), mx.argmax(incremental, axis=-1)
        )

        vlm_cache = lm_vlm.make_cache()
        vlm_parts = [_vlm_logits(lm_vlm, tokens[:, :prefill_len], cache=vlm_cache)]
        for idx in range(prefill_len, tokens.shape[1]):
            vlm_parts.append(
                _vlm_logits(lm_vlm, tokens[:, idx : idx + 1], cache=vlm_cache)
            )
        vlm_inc = mx.concatenate(vlm_parts, axis=1)
        mx.eval(vlm_inc)
        cross = float(mx.max(mx.abs(vlm_inc - incremental)).item())
        print(f"vlm vs lm incremental prefill={prefill_len}: {cross:.6g}")
        assert cross < 2e-4


def test_batched_unequal_lengths_matches_individual():
    _, model = _build_pair()
    p0 = mx.array([[1, 2, 3, 4, 5, 6, 7]], dtype=mx.int32)
    p1 = mx.array([[9, 8, 7, 4]], dtype=mx.int32)
    l0, l1 = p0.shape[1], p1.shape[1]
    max_len = max(l0, l1)
    padding = [max_len - l0, max_len - l1]
    padded = mx.array(
        [
            p0[0].tolist() + [0] * padding[0],
            p1[0].tolist() + [0] * padding[1],
        ],
        dtype=mx.int32,
    )

    caches = [model.make_cache(), model.make_cache()]
    merged = _merge_caches(caches)
    for c in merged:
        c.prepare(lengths=[l0, l1], right_padding=padding)
    batch_out = model(padded, cache=merged)
    mx.eval(batch_out)
    for c in merged:
        c.finalize()
    mx.eval([c.state for c in merged])

    single0 = model(p0)
    single1 = model(p1)
    mx.eval(single0, single1)
    b0 = batch_out[0:1, l0 - 1, :]
    b1 = batch_out[1:2, l1 - 1, :]
    d0 = float(mx.max(mx.abs(b0 - single0[0:1, l0 - 1, :])).item())
    d1 = float(mx.max(mx.abs(b1 - single1[0:1, l1 - 1, :])).item())
    print(f"batched prefill last-token diff: row0={d0:.6g} row1={d1:.6g}")
    assert d0 < 2e-5
    assert d1 < 2e-5

    next_tok = mx.array(
        [[int(mx.argmax(b0).item())], [int(mx.argmax(b1).item())]],
        dtype=mx.int32,
    )
    batch_step = model(next_tok, cache=merged)
    mx.eval(batch_step)

    c0 = model.make_cache()
    model(p0, cache=c0)
    step0 = model(next_tok[0:1], cache=c0)
    c1 = model.make_cache()
    model(p1, cache=c1)
    step1 = model(next_tok[1:2], cache=c1)
    mx.eval(step0, step1)
    s0 = float(mx.max(mx.abs(batch_step[0:1] - step0)).item())
    s1 = float(mx.max(mx.abs(batch_step[1:2] - step1)).item())
    print(f"batched decode step diff: row0={s0:.6g} row1={s1:.6g}")
    assert s0 < 2e-4
    assert s1 < 2e-4


def test_batch_generator_matches_individual():
    from mlx_lm.generate import BatchGenerator

    _, model = _build_pair()
    gen = BatchGenerator(
        model, max_tokens=3, prefill_batch_size=2, completion_batch_size=2
    )
    uids = gen.insert([[1, 2, 3, 4, 5, 6, 7], [9, 8, 7, 4]])
    out = {uid: [] for uid in uids}
    for _ in range(50):
        prompt_responses, generation_responses = gen.next()
        for response in generation_responses:
            out[response.uid].append(response.token)
        if (
            not gen._unprocessed_sequences
            and not gen._prompt_batch.uids
            and not gen._generation_batch.uids
            and not prompt_responses
            and not generation_responses
        ):
            break
    assert out[0] == _greedy_lm(model, mx.array([[1, 2, 3, 4, 5, 6, 7]]), 3)[0]
    assert out[1] == _greedy_lm(model, mx.array([[9, 8, 7, 4]]), 3)[0]


def test_sanitize_checkpoint_layout():
    args = ModelArgs(model_type="qwen4_moe", **TINY_CONFIG)
    model = Model(args)
    hidden = args.hidden_size
    moe = args.moe_intermediate_size
    n_experts = args.num_experts
    weights = {
        "vision_tower.blocks.0.attn.proj.weight": mx.zeros((2, 2)),
        "mtp.fc_embedding.weight": mx.zeros((2, 2)),
        "model.language_model.layers.0.linear_attn.conv1d.weight": mx.zeros(
            (4, 1, 3)
        ),
        "lm_head.weight": mx.zeros((args.vocab_size, hidden)),
        "model.layers.1.mlp.experts.gate_up_proj.weight": mx.ones(
            (n_experts, 2 * moe, hidden)
        ),
        "model.layers.1.mlp.experts.down_proj.weight": mx.ones(
            (n_experts, hidden, moe)
        ),
        "language_model.model.layers.1.ple.ple_embedding.ngram_embedding.shard_0.weight": mx.zeros(
            (2, 4)
        ),
        "language_model.model.layers.1.ple.ple_embedding.ngram_embedding.weight": mx.arange(
            8
        )
        .reshape(8, 1)
        .astype(mx.float32),
        "language_model.model.layers.1.ple.ple_embedding.ngram_embedding.weight_scale": mx.ones(
            ()
        ),
    }
    out = model.sanitize(weights)

    assert "vision_tower.blocks.0.attn.proj.weight" not in out
    assert "mtp.fc_embedding.weight" not in out
    assert out["language_model.lm_head.weight"].shape == (args.vocab_size, hidden)
    conv = out["language_model.model.layers.0.linear_attn.conv1d.weight"]
    assert conv.shape == (4, 3, 1)

    prefix = "language_model.model.layers.1.mlp"
    assert out[f"{prefix}.switch_mlp.gate_proj.weight"].shape == (
        n_experts,
        moe,
        hidden,
    )
    assert out[f"{prefix}.switch_mlp.up_proj.weight"].shape == (
        n_experts,
        moe,
        hidden,
    )
    assert out[f"{prefix}.switch_mlp.down_proj.weight"].shape == (
        n_experts,
        hidden,
        moe,
    )
    assert f"{prefix}.experts.gate_up_proj.weight" not in out

    ngram_prefix = (
        "language_model.model.layers.1.ple.ple_embedding.ngram_embedding"
    )
    assert f"{ngram_prefix}.shards.0.weight" in out
    assert f"{ngram_prefix}.shard_0.weight" not in out
    for index in range(args.split_ngram_parts):
        shard = out[f"{ngram_prefix}.shards.{index}.weight"]
        assert shard.shape == (8 // args.split_ngram_parts, 1)
        assert mx.array_equal(
            shard,
            mx.arange(8, dtype=mx.float32).reshape(8, 1)[
                index * 2 : (index + 1) * 2
            ],
        )
    assert f"{ngram_prefix}.weight_scale" not in out


def test_quantized_mixed_config_roundtrip(tmp_path):
    from mlx_lm.utils import load_model, quantize_model, save_model

    config = dict(TINY_CONFIG)
    config.update(
        ple_embed_dim=128,
        moe_intermediate_size=64,
        shared_expert_intermediate_size=64,
    )
    mx.random.seed(1)
    model = Model(ModelArgs(model_type="qwen4_moe", **config))
    model.eval()
    quantized, quantized_config = quantize_model(
        model, {}, group_size=32, bits=8, mode="affine"
    )
    quantization = quantized_config["quantization"]
    ngram_prefix = "language_model.model.layers.1.ple.ple_embedding.ngram_embedding"
    assert quantization[f"{ngram_prefix}.shards.0"] == {
        "group_size": 32,
        "bits": 8,
        "mode": "affine",
    }
    assert quantization["language_model.model.layers.0.mlp.gate"] == {
        "group_size": 64,
        "bits": 8,
        "mode": "affine",
    }
    mx.eval(quantized.parameters())
    reference = quantized(TOKENS)
    mx.eval(reference)

    save_model(tmp_path, quantized)
    saved_config = {
        "model_type": "qwen4_moe",
        "text_config": {"model_type": "qwen4_moe_text", **config},
        "tie_word_embeddings": False,
        "quantization": quantization,
        "quantization_config": quantization,
    }
    (Path(tmp_path) / "config.json").write_text(json.dumps(saved_config))
    loaded, _ = load_model(Path(tmp_path))
    got = loaded(TOKENS)
    mx.eval(got)
    assert mx.max(mx.abs(reference - got)).item() == 0.0

    cache = loaded.make_cache()
    parts = [loaded(TOKENS[:, :7], cache=cache)]
    for index in range(7, TOKENS.shape[1]):
        parts.append(loaded(TOKENS[:, index : index + 1], cache=cache))
    incremental = mx.concatenate(parts, axis=1)
    mx.eval(incremental)
    assert float(mx.max(mx.abs(reference - incremental)).item()) < 2e-4


def test_mlx_lm_load_dispatch_and_roundtrip(tmp_path):
    from mlx_lm.utils import _get_classes, load_model, save_model

    model_cls, args_cls = _get_classes({"model_type": "qwen4_moe"})
    assert model_cls is Model
    assert args_cls is ModelArgs

    mx.random.seed(1)
    model = Model(ModelArgs(model_type="qwen4_moe", **TINY_CONFIG))
    model.eval()
    mx.eval(model.parameters())

    save_model(tmp_path, model)
    config = {
        "model_type": "qwen4_moe",
        "text_config": {"model_type": "qwen4_moe_text", **TINY_CONFIG},
        "tie_word_embeddings": False,
    }
    (Path(tmp_path) / "config.json").write_text(json.dumps(config))

    loaded, loaded_config = load_model(Path(tmp_path))
    assert isinstance(loaded, Model)
    assert loaded_config["model_type"] == "qwen4_moe"
    ref = model(TOKENS)
    got = loaded(TOKENS)
    mx.eval(ref, got)
    assert mx.max(mx.abs(ref - got)).item() == 0.0


def _long_model():
    mx.random.seed(0)
    model = Model(ModelArgs(model_type="qwen4_moe", **TINY_CONFIG))
    mx.eval(model.parameters())
    model.eval()
    # The CPU backend has no GatherMM for bfloat16
    return _cast(model, mx.bfloat16) if mx.metal.is_available() else model


def _fast_and_dense(run):
    """`run()` once as is, counting the one-token steps that read only the selected rows, and once
    with these steps reading all rows, under a mask."""
    original = qwen4_qsa._attend_gathered
    served = []

    def counting(queries, *args, **kwargs):
        if queries.shape[2] == 1:
            served.append(1)
        return original(queries, *args, **kwargs)

    def masked(queries, cache, selection, scale):
        mask = qwen4_qsa.selection_mask(selection, cache.offset)
        keys, values = cache.keys_and_values()
        return mx.fast.scaled_dot_product_attention(
            queries, keys, values, scale=scale, mask=mask
        )

    try:
        qwen4_qsa._attend_gathered = counting
        fast = run()
        qwen4_qsa._attend_gathered = masked
        dense = run()
    finally:
        qwen4_qsa._attend_gathered = original
    assert served, "no decode step read only the selected rows"
    for a, b in zip(fast, dense):
        mx.eval(a, b)
        assert a.shape == b.shape
        assert mx.max(mx.abs(a.astype(mx.float32) - b.astype(mx.float32))).item() < 5e-2


def _ids(start, count):
    return mx.array([[(start + 7 * i) % 61 + 1 for i in range(count)]], dtype=mx.int32)


def _step(model, cache, tokens):
    return mx.concatenate(
        [model(tokens[:, i : i + 1], cache=cache) for i in range(tokens.shape[1])], axis=1
    )


def test_fast_decode_matches_dense_over_a_long_history():
    model = _long_model()

    def run():
        cache = model.make_cache()
        model(_ids(1, 45), cache=cache)
        return [_step(model, cache, _ids(3, 23))]

    _fast_and_dense(run)


def test_fast_decode_matches_dense_after_a_trim():
    model = _long_model()

    def run():
        cache = model.make_cache()
        model(_ids(1, 45), cache=cache)
        before = _step(model, cache, _ids(3, 14))
        trim_prompt_cache(cache, 9)
        return [before, _step(model, cache, _ids(11, 17))]

    _fast_and_dense(run)


def test_fast_decode_in_two_copies_of_one_cache():
    model = _long_model()

    def run():
        first = model.make_cache()
        model(_ids(1, 41), cache=first)
        _step(model, first, _ids(2, 3))
        second = copy.deepcopy(first)
        out = []
        for i in range(12):
            out.append(model(_ids(5 + i, 1), cache=first))
            out.append(model(_ids(29 + i, 1), cache=second))
        return out

    _fast_and_dense(run)


def test_fast_decode_in_a_batch():
    model = _long_model()

    def run():
        caches = [model.make_cache(), model.make_cache()]
        for start, cache in zip((1, 9), caches):
            model(_ids(start, 45), cache=cache)
        batch = _merge_caches(caches)
        return [
            _step_batch(model, batch, mx.concatenate([_ids(3, 14), _ids(17, 14)], axis=0))
        ]

    _fast_and_dense(run)


def _step_batch(model, cache, tokens):
    return mx.concatenate(
        [model(tokens[:, i : i + 1], cache=cache) for i in range(tokens.shape[1])], axis=1
    )


def test_fast_decode_across_buffer_growth(monkeypatch):
    model = _long_model()
    monkeypatch.setattr(qwen4_qsa, "_MIN_ROOM", 6)
    monkeypatch.setattr(qwen4_moe.QSAKVCache, "step", 8)

    def run():
        cache = model.make_cache()
        model(_ids(1, 30), cache=cache)
        return [_step(model, cache, _ids(3, 37))]

    _fast_and_dense(run)


def test_fast_decode_after_a_restore_like_the_servers():
    model = _long_model()

    def restored(cache):
        fresh = type(cache).__new__(type(cache))
        fresh.state = tree_map(lambda a: mx.array(a) if isinstance(a, mx.array) else a, cache.state)
        return fresh

    def run():
        cache = model.make_cache()
        model(_ids(1, 42), cache=cache)
        _step(model, cache, _ids(3, 5))  # 47 tokens: not a whole number of blocks
        copied = [restored(c) if isinstance(c, qwen4_moe.QSAKVCache) else copy.deepcopy(c) for c in cache]
        return [_step(model, copied, _ids(7, 13)), _step(model, cache, _ids(9, 13))]

    _fast_and_dense(run)


def test_a_cache_whose_index_has_another_length_is_refused():
    model = _long_model()
    cache = model.make_cache()
    model(_ids(1, 45), cache=cache)
    full = next(c for c in cache if isinstance(c, qwen4_moe.QSAKVCache))
    full.index_offset += 1
    with pytest.raises(ValueError, match="in its index"):
        model(_ids(3, 1), cache=cache)


def test_a_cache_without_an_index_is_refused():
    model = _long_model()
    cache = [KVCache() if isinstance(c, qwen4_moe.QSAKVCache) else c for c in model.make_cache()]
    with pytest.raises(TypeError, match="needs a QSA cache"):
        model(_ids(1, 5), cache=cache)


@pytest.mark.parametrize("budgets", [(3, 14), (14, 3)])
def test_fast_decode_when_one_of_a_batch_finishes(budgets):
    from mlx_lm.generate import BatchGenerator

    model = _long_model()
    prompts = [_ids(1, 30)[0].tolist(), _ids(9, 47)[0].tolist()]

    def run():
        gen = BatchGenerator(model, max_tokens=14, prefill_batch_size=2, completion_batch_size=2)
        uids = gen.insert(prompts, max_tokens=list(budgets))
        out = {uid: [] for uid in uids}
        logits = {uid: [] for uid in uids}
        finished = 0
        while finished < len(uids):
            _, generated = gen.next()
            for response in generated:
                out[response.uid].append(response.token)
                logits[response.uid].append(response.logprobs)
                finished += response.finish_reason is not None
        return [mx.stack(logits[uid]) for uid in uids]

    _fast_and_dense(run)

