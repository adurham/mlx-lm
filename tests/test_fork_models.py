# Copyright © 2026 Apple Inc.

"""The models only this fork has: they must resolve through the model registry."""

import importlib
import json
import tempfile
import unittest
from pathlib import Path

import mlx.core as mx
from mlx.utils import tree_flatten
from test_qwen4_moe import TINY_CONFIG, TOKENS

from mlx_lm.models import model_package
from mlx_lm.plugins.discovery import MODELS
from mlx_lm.utils import _get_classes, load_model, quantize_model, save_model

# The model type in config.json, and the module that must serve it.
FORK_MODELS = {
    "deepseek_v4": "mlx_lm.models.deepseek_v4",
    "deepseek_v41": "mlx_lm.models.deepseek_v41",
    "deepseek_v41_text": "mlx_lm.models.deepseek_v41",
    "qwen4_exp_mtp": "mlx_lm.models.qwen4_exp_mtp",
    "qwen4_moe": "mlx_lm.models.qwen4_moe",
}


class TestForkModels(unittest.TestCase):
    def test_registry_gives_the_fork_module(self) -> None:
        for model_type, name in FORK_MODELS.items():
            with self.subTest(model_type=model_type):
                module = importlib.import_module(name)
                package = model_package({"model_type": model_type})
                self.assertIs(MODELS.builtin_module(package), module)

                model, args = _get_classes({"model_type": model_type})
                self.assertIs(model, module.Model)
                self.assertIs(args, module.ModelArgs)

    def test_qwen4_moe_is_not_upstream_qwen4_exp(self) -> None:
        # Two architectures: neither may be remapped to the other.
        config = {
            "model_type": "qwen4_moe",
            "architectures": ["Qwen4MoeForConditionalGeneration"],
        }
        self.assertEqual(model_package(config), "qwen4_moe")
        self.assertEqual(model_package({"model_type": "qwen4_exp"}), "qwen4_exp")
        self.assertIsNot(MODELS.load("qwen4_moe"), MODELS.load("qwen4_exp"))

    def test_qwen4_moe_keeps_the_checkpoint_module_paths(self) -> None:
        # The served checkpoint keys its per-tensor quantization by these paths.
        model, args = _get_classes({"model_type": "qwen4_moe"})
        tiny = model(args(model_type="qwen4_moe", **TINY_CONFIG))
        names = {k for k, _ in tree_flatten(tiny.parameters())}
        for name in (
            "language_model.model.layers.0.linear_attn.in_proj_z.weight",
            "language_model.model.layers.0.mlp.shared_expert.down_proj.weight",
            "language_model.model.layers.0.mlp.switch_mlp.gate_proj.weight",
        ):
            self.assertIn(name, names)

    def test_qwen4_moe_loads_mixed_quantization(self) -> None:
        # As the served checkpoint: 8 bits in groups of 64, some tensors in
        # groups of 128, and the text configuration nested.
        config = dict(TINY_CONFIG, hidden_size=128, head_dim=64)
        wide = "language_model.model.layers.0.mlp.shared_expert.down_proj"
        config.update(moe_intermediate_size=128, shared_expert_intermediate_size=128)
        model, args = _get_classes({"model_type": "qwen4_moe"})
        mx.random.seed(2)
        source = model(args(model_type="qwen4_moe", **config))
        source.eval()

        def predicate(path, module):
            if path == wide:
                return {"group_size": 128, "bits": 8}
            return path.startswith("language_model.model.layers.0.")

        source, saved = quantize_model(
            source, {}, group_size=64, bits=8, quant_predicate=predicate
        )
        want = source(TOKENS)
        mx.eval(source.parameters(), want)

        with tempfile.TemporaryDirectory() as folder:
            save_model(folder, source)
            saved = {
                "model_type": "qwen4_moe",
                "architectures": ["Qwen4MoeForConditionalGeneration"],
                "text_config": {"model_type": "qwen4_moe_text", **config},
                "quantization": saved["quantization"],
                "quantization_config": saved["quantization"],
            }
            (Path(folder) / "config.json").write_text(json.dumps(saved))
            loaded, _ = load_model(Path(folder))

        self.assertIsInstance(loaded, model)
        layer = loaded.language_model.model.layers[0]
        self.assertEqual(layer.mlp.shared_expert.down_proj.group_size, 128)
        self.assertEqual(layer.mlp.shared_expert.up_proj.group_size, 64)
        self.assertTrue(mx.array_equal(loaded(TOKENS), want))


if __name__ == "__main__":
    unittest.main()
