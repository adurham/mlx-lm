"""Two-rank ring-backend TP parity test for qwen4_moe.

Mirrors exo's test_tp_bit_exact.py harness, but calls ``model.shard(group)``
directly because qwen4_moe is not yet in exo's strategy dispatch.

Run:

    PYTHONPATH=/Users/adam.durham/repos/mlx-lm-qwen4 \
        /Users/adam.durham/repos/exo/.venv/bin/python -m pytest \
        tests/test_qwen4_moe_tp.py -q -s
"""

import json
import multiprocessing as mp
import os
import sys
import tempfile
import traceback

import numpy as np

QWEN4_MOE_CONFIG = dict(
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

_PROMPT = [[1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14]]


def _build(dtype, quantize=False):
    import mlx.core as mx
    from mlx.utils import tree_map_with_path

    from mlx_lm.models.qwen4_moe import Model, ModelArgs

    config = dict(QWEN4_MOE_CONFIG)
    if quantize:
        config.update(
            ple_embed_dim=128,
            moe_intermediate_size=64,
            shared_expert_intermediate_size=64,
        )
    mx.random.seed(0)
    model = Model(ModelArgs(model_type="qwen4_moe", **config))
    model.eval()

    def _cast(_path, value):
        if hasattr(value, "dtype") and value.dtype in (
            mx.float16,
            mx.float32,
            mx.bfloat16,
        ):
            return value.astype(dtype)
        return value

    model.update(tree_map_with_path(_cast, model.parameters()))
    if quantize:
        from mlx_lm.utils import quantize_model

        model, _ = quantize_model(
            model, {}, group_size=32, bits=8, mode="affine"
        )
        model.eval()
    mx.eval(model.parameters())
    return mx, model


def _run(out_path, shard, dtype_name, quantize=False):
    import mlx.core as mx

    dtype = getattr(mx, dtype_name)
    if shard:
        group = mx.distributed.init(backend="ring", strict=True)
    _, model = _build(dtype, quantize=quantize)
    if shard:
        model.shard(group)
        mx.eval(model.parameters())
    tokens = mx.array(_PROMPT, dtype=mx.int32)
    logits = model(tokens)
    cache = model.make_cache()
    prefill = model(tokens, cache=cache)
    step = model(mx.array([[7]], dtype=mx.int32), cache=cache)
    mx.eval(logits, prefill, step)
    np.savez(
        out_path,
        logits=np.asarray(logits.astype(mx.float32)),
        prefill=np.asarray(prefill.astype(mx.float32)),
        step=np.asarray(step.astype(mx.float32)),
    )


def _ref_worker(out_path, dtype_name, quantize, q):
    try:
        _run(out_path, shard=False, dtype_name=dtype_name, quantize=quantize)
        q.put(True)
    except BaseException as e:  # noqa: BLE001
        q.put(f"{e}\n{traceback.format_exc()}")


def _tp_worker(rank, hf, out_path, dtype_name, quantize, q):
    os.environ["MLX_HOSTFILE"] = hf
    os.environ["MLX_RANK"] = str(rank)
    try:
        _run(out_path, shard=True, dtype_name=dtype_name, quantize=quantize)
        q.put((rank, True, None))
    except BaseException as e:  # noqa: BLE001
        q.put((rank, False, f"{e}\n{traceback.format_exc()}"))


def _run_compare(dtype_name, quantize=False, world_size=2, port_base=32410):
    d = tempfile.mkdtemp()
    ref_path = f"{d}/ref.npz"
    tp_path = f"{d}/tp.npz"
    ctx = mp.get_context("spawn")
    q = ctx.Queue()

    p = ctx.Process(
        target=_ref_worker, args=(ref_path, dtype_name, quantize, q)
    )
    p.start()
    p.join(300)
    result = q.get(timeout=10)
    assert result is True, f"ref FAIL: {str(result)[:500]}"

    hosts = [f"127.0.0.1:{port_base + i}" for i in range(world_size)]
    with tempfile.NamedTemporaryFile(
        mode="w", suffix=".json", delete=False
    ) as handle:
        json.dump(hosts, handle)
        hf = handle.name
    procs = [
        ctx.Process(
            target=_tp_worker,
            args=(rank, hf, tp_path, dtype_name, quantize, q),
        )
        for rank in range(world_size)
    ]
    for proc in procs:
        proc.start()
    results = [q.get(timeout=300) for _ in range(world_size)]
    for proc in procs:
        proc.join(60)
    for rank, ok, payload in results:
        assert ok, f"rank {rank} FAIL: {payload[:800]}"

    ref = np.load(ref_path)
    tp = np.load(tp_path)
    out = {}
    for key in ("logits", "prefill", "step"):
        diff = float(np.max(np.abs(ref[key] - tp[key])))
        out[key] = diff
        print(f"[{dtype_name} TP={world_size}] {key} max abs diff: {diff:.6g}")
        assert diff < 5e-2, f"{key} not close: max={diff}"
    return out


def test_qwen4_moe_tp_parity_fp32():
    _run_compare("float32")


def test_qwen4_moe_tp_parity_bf16():
    _run_compare("bfloat16", port_base=32430)


def test_qwen4_moe_tp_parity_fp32_quantized():
    _run_compare("float32", quantize=True, port_base=32450)


def test_qwen4_moe_shard_noop_world1():
    from mlx_lm.models.qwen4_moe import Model, ModelArgs
    import mlx.core as mx

    mx.random.seed(0)
    model = Model(ModelArgs(model_type="qwen4_moe", **QWEN4_MOE_CONFIG))
    model.eval()
    tokens = mx.array(_PROMPT, dtype=mx.int32)
    before = model(tokens)
    mx.eval(before)
    model.shard()
    after = model(tokens)
    mx.eval(after)
    assert float(mx.max(mx.abs(before - after)).item()) == 0.0


if __name__ == "__main__":
    print(_run_compare("float32"))
    print(_run_compare("bfloat16", port_base=32430))
    print(_run_compare("float32", quantize=True, port_base=32450))
