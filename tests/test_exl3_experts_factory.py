"""The EXPERTS_FACTORY hook of deepseek_v41.exl3_build (exo's streaming lane builds a layer's routed experts through it).

Default: a layer's experts are the stock stacked ``EXL3SwitchGLU`` from ``load_experts``. With a factory set, the factory builds them instead, once per layer, and
``Exl3Experts`` wraps whatever it returns with the same ``__call__(x, indices)`` convention.
"""

import unittest

from mlx_lm.models.deepseek_v41 import exl3_build as b


class _Fake:
    """Stands in for an EXL3SwitchGLU: records the (x, indices) it is called with."""

    def __init__(self):
        self.calls = []

    def __call__(self, x, indices):
        import mlx.core as mx

        self.calls.append((x, indices))
        return mx.zeros((x.shape[0], x.shape[1], indices.shape[-1], x.shape[-1]), dtype=mx.float16)


class ExpertsFactoryTest(unittest.TestCase):
    def setUp(self):
        self._saved = (b.EXPERTS_FACTORY, b.load_experts)

    def tearDown(self):
        b.EXPERTS_FACTORY, b.load_experts = self._saved

    def test_default_is_the_stock_stack(self):
        seen = []

        def stock(ck, layer, *, rank, world):
            seen.append((ck, layer, rank, world))
            return "stack"

        b.load_experts = stock
        b.EXPERTS_FACTORY = None
        self.assertEqual(b._build_experts("ck", 7, 1, 2), "stack")
        self.assertEqual(seen, [("ck", 7, 1, 2)])

    def test_a_factory_replaces_the_stock_path(self):
        def boom(*a, **k):
            raise AssertionError("the stock loader ran although a factory was set")

        seen = []

        def factory(ck, layer, rank, world):
            seen.append((ck, layer, rank, world))
            return "pooled"

        b.load_experts = boom
        b.EXPERTS_FACTORY = factory
        self.assertEqual(b._build_experts("ck", 3, 0, 2), "pooled")
        self.assertEqual(seen, [("ck", 3, 0, 2)])

    def test_the_wrapper_passes_through_to_whatever_was_built(self):
        import mlx.core as mx

        fake = _Fake()
        ex = b.Exl3Experts(fake)
        x = mx.zeros((4, 8), dtype=mx.float32)
        idx = mx.zeros((4, 6), dtype=mx.int32)
        y = ex(x, idx)  # 2-D inputs are lifted to (1, T, .) for the module and the batch axis is dropped again on the way out
        self.assertEqual(y.shape, (4, 6, 8))
        ((got_x, got_idx),) = fake.calls
        self.assertEqual(got_x.shape, (1, 4, 8))
        self.assertEqual(got_x.dtype, mx.float16)
        self.assertEqual(got_idx.shape, (1, 4, 6))


if __name__ == "__main__":
    unittest.main()
