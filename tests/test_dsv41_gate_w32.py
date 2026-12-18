"""Gate: the F16 router matrix is converted to fp32 once, not on every call (bit-identical scores / routing)."""
import unittest

import mlx.core as mx
import numpy as np

from mlx_lm.models.deepseek_v41 import moe as M
from mlx_lm.models.deepseek_v41.config import ModelArgs


def _args() -> ModelArgs:
    return ModelArgs(dim=256, n_routed_experts=64, n_activated_experts=6, score_func="sqrtsoftplus", norm_topk_prob=True, route_scale=2.5)


def _gate(dtype) -> M.Gate:
    args = _args()
    g = M.Gate(args)
    rng = np.random.default_rng(3)
    g.weight = mx.array(rng.normal(size=(64, 256)).astype(np.float32) * 0.05).astype(dtype)
    g.bias = mx.array(rng.normal(size=(64,)).astype(np.float32) * 0.01)
    mx.eval(g.weight, g.bias)
    return g


def _reference(g: M.Gate, w16: mx.array, x: mx.array):
    """The pre-change expression: cast the stored matrix on every call."""
    scores = (x.astype(mx.float32) @ w16.astype(mx.float32).T) / g.gate_temp
    import mlx.nn as nn
    scores = mx.sqrt(nn.softplus(scores))
    biased = scores + g.bias
    idx = mx.argpartition(-biased, g.topk - 1, axis=-1)[..., :g.topk]
    w = mx.take_along_axis(scores, idx, axis=-1)
    w = w / (mx.sum(w, axis=-1, keepdims=True) + 1e-20)
    return w * g.route_scale, idx


class GateW32(unittest.TestCase):
    def setUp(self):
        self._saved = M._GATE_W32

    def tearDown(self):
        M._GATE_W32 = self._saved

    def _x(self, n):
        mx.random.seed(5)
        return mx.random.normal((n, 256)).astype(mx.bfloat16)

    def test_the_matrix_is_converted_once_and_the_routing_is_bit_identical(self):
        M._GATE_W32 = True
        g = _gate(mx.float16)
        w16 = g.weight
        self.assertEqual(g.weight.dtype, mx.float16)
        x = self._x(4)
        for call in range(3):
            w, i = g(x)
            rw, ri = _reference(g, w16, x)
            mx.eval(w, i, rw, ri)
            self.assertTrue(np.array_equal(np.array(w), np.array(rw)), call)
            self.assertTrue(np.array_equal(np.array(i), np.array(ri)), call)
            self.assertEqual(g.weight.dtype, mx.float32)             # converted on the first call, kept
        self.assertTrue(np.array_equal(np.array(g.weight), np.array(w16.astype(mx.float32))))

    def test_gate_w32_off_keeps_the_stored_dtype(self):
        M._GATE_W32 = False
        g = _gate(mx.float16)
        x = self._x(4)
        w, i = g(x)
        rw, ri = _reference(g, g.weight, x)
        mx.eval(w, i, rw, ri)
        self.assertEqual(g.weight.dtype, mx.float16)
        self.assertTrue(np.array_equal(np.array(w), np.array(rw)))

    def test_an_fp32_matrix_is_left_alone(self):
        M._GATE_W32 = True
        g = _gate(mx.float32)
        before = g.weight
        g(self._x(2))
        self.assertIs(g.weight, before)


if __name__ == "__main__":
    unittest.main()
