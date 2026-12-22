# Copyright © 2025 Apple Inc.

import mlx.core as mx

__all__ = [
    "sanitize",
]


def sanitize(model, weights):
    """Dequantize FP8 weights and restructure MoE experts."""
    # Validate that ModelArgs.head_dim matches the checkpoint. The
    # `args.head_dim or hidden_size // num_attention_heads` fallback in
    # MiniMaxAttention silently defaults to hidden_size//num_heads=64,
    # which sizes q_proj wrong against the released M2 checkpoint
    # (head_dim=128, so q_proj is 48×128=6144-wide, not 3072). If any
    # config sanitizer strips the head_dim field we want the load to
    # fail loudly with this message instead of a cryptic shape error.
    q_key = "model.layers.0.self_attn.q_proj.weight"
    if q_key in weights:
        args = model.args
        effective_head_dim = (
            args.head_dim or args.hidden_size // args.num_attention_heads
        )
        expected_out = effective_head_dim * args.num_attention_heads
        actual_out = weights[q_key].shape[0]
        if actual_out != expected_out:
            raise ValueError(
                f"MiniMax q_proj weight shape mismatch: expected "
                f"out_dim={expected_out} from head_dim="
                f"{effective_head_dim} × num_heads="
                f"{args.num_attention_heads}, but checkpoint has "
                f"out_dim={actual_out}. Set head_dim explicitly in "
                f"config.json to match the checkpoint."
            )

    def dequant(weight, scale_inv):
        dtype = mx.bfloat16
        weight = mx.from_fp8(weight, dtype=mx.bfloat16)
        bs = 128  # block size
        m, n = weight.shape
        pad_bottom = (-m) % bs
        pad_side = (-n) % bs
        weight = mx.pad(weight, ((0, pad_bottom), (0, pad_side)))
        weight = weight.reshape(((m + pad_bottom) // bs, bs, (n + pad_side) // bs, bs))
        weight = (weight * scale_inv[:, None, :, None]).reshape(
            m + pad_bottom, n + pad_side
        )
        return weight[:m, :n].astype(dtype)

    # Dequantize
    new_weights = {}
    for k, v in weights.items():
        if "weight_scale_inv" in k:
            scale_inv = v
            wk = k.replace("_scale_inv", "")
            weight = weights[wk]
            weight = dequant(weight, scale_inv)
            new_weights[wk] = weight
        elif k not in new_weights:
            new_weights[k] = v
    weights = new_weights

    # Step 2: Handle MoE expert weights restructuring
    if "model.layers.0.block_sparse_moe.experts.0.w1.weight" not in weights:
        return weights

    for l in range(model.args.num_hidden_layers):
        prefix = f"model.layers.{l}"
        mapping = {"w1": "gate_proj", "w2": "down_proj", "w3": "up_proj"}
        for orig_name, new_name in mapping.items():
            if f"{prefix}.block_sparse_moe.experts.0.{orig_name}.weight" in weights:
                to_join = [
                    weights.pop(
                        f"{prefix}.block_sparse_moe.experts.{e}.{orig_name}.weight"
                    )
                    for e in range(model.args.num_local_experts)
                ]
                weights[f"{prefix}.block_sparse_moe.switch_mlp.{new_name}.weight"] = (
                    mx.stack(to_join)
                )

    return weights
