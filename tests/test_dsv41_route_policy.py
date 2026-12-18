# Copyright © 2026 Adam Durham (hermes-gw)
"""Verify-row routing policy (``moe.RoutePolicy`` / ``route_scope``) and the routing log.

Pins, through the REAL ``Gate`` / ``MoE`` of the DSv4.1 port:

1. IDENTITY -- no policy, an inactive scope, a policy with k >= top-k and ``nocut`` layers all give the unchanged routing (bit-identical weights and ids).
2. SELECTION -- uniform k keeps exactly the k heaviest experts of the original top-6 (by weight; by biased score with ``bias``), renormalised to ``route_scale`` or, with
   ``norenorm``, keeping the original sum-over-six normalisation.
3. MASK MODE -- a non-uniform taper (``rows=6/4/3/3``) keeps the shape [T, 6] and zeroes the dropped slots; uniform + ``mask`` equals the real [T, k] cut in the final MoE output.
4. SCOPE -- the policy only applies inside ``route_scope``, the draft head's gate never sees it, and the scope restores the previous state (also nested / on error).
5. LOG -- ``DSV41_ROUTE_LOG`` records (layer, ids, weights) for <= 16 rows only and drains.
6. PARSE -- grammar, canonical id, errors.
"""

from __future__ import annotations

import unittest

import numpy as np
import mlx.core as mx

from mlx_lm.models.deepseek_v41 import moe as M
from mlx_lm.models.deepseek_v41.config import ModelArgs


def _args(**over):
    base = dict(dim=64, n_layers=2, n_heads=4, head_dim=64, rope_head_dim=16, q_lora_rank=32, o_lora_rank=32, o_groups=4, window_size=8,
                compress_ratios=(0, 0), kv_source_layers=(0,), index_source_layers=(0,), index_n_heads=8, index_head_dim=32, index_topk=16,
                max_seq_len=4096, n_routed_experts=32, n_activated_experts=6, moe_inter_dim=64)
    base.update(over)
    return ModelArgs(**base)


def _gate(args=None, seed=0):
    args = args or _args()
    mx.random.seed(seed)
    g = M.Gate(args)
    g.weight = mx.random.normal(g.weight.shape) * 0.5
    g.bias = mx.random.normal(g.bias.shape) * 0.6        # strong enough to reorder experts vs their raw score
    mx.eval(g.weight, g.bias)
    return g


def _x(T, dim=64, seed=1):
    mx.random.seed(seed)
    x = mx.random.normal((T, dim))
    mx.eval(x)
    return x


def _np(*a):
    mx.eval(*a)
    return [np.array(v) for v in a]


class IdentityTest(unittest.TestCase):
    def test_no_policy_and_inactive_cases_are_bit_identical(self) -> None:
        g, x = _gate(), _x(4)
        w0, i0 = _np(*g(x))
        cases = {
            "k>=topk": M.RoutePolicy.parse("k=6"),
            "k>topk": M.RoutePolicy.parse("k=8"),
            "nocut layer": M.RoutePolicy.parse("k=3,nocut=5"),
        }
        for name, pol in cases.items():
            w, i = _np(*g(x, None, pol, 5))
            self.assertTrue(np.array_equal(w, w0) and np.array_equal(i, i0), name)

    def test_taper_with_full_rows_is_identical(self) -> None:
        g, x = _gate(), _x(4)
        w0, i0 = _np(*g(x))
        w, i = _np(*g(x, None, M.RoutePolicy.parse("rows=6/6/6/6"), 3))
        self.assertTrue(np.array_equal(w, w0) and np.array_equal(i, i0))


class SelectionTest(unittest.TestCase):
    def setUp(self) -> None:
        self.g, self.x = _gate(), _x(4)
        self.w6, self.i6 = _np(*self.g(self.x))                        # full routing: weights sum to route_scale
        self.scale = self.g.route_scale

    def _kept(self, spec: str):
        w, i = _np(*self.g(self.x, None, M.RoutePolicy.parse(spec), 7))
        return w, i

    def test_uniform_k_keeps_the_heaviest_and_renormalises(self) -> None:
        for k in (5, 4, 3, 2, 1):
            w, i = self._kept(f"k={k}")
            self.assertEqual(w.shape, (4, k))
            for r in range(4):
                order = np.argsort(-self.w6[r])[:k]
                self.assertEqual(set(i[r]), set(self.i6[r][order]), (k, r))
                self.assertAlmostEqual(float(w[r].sum()), self.scale, places=5)
                expect = self.w6[r][order] / self.w6[r][order].sum() * self.scale
                got = {int(e): float(v) for e, v in zip(i[r], w[r])}
                for e, v in zip(self.i6[r][order], expect):
                    self.assertAlmostEqual(got[int(e)], float(v), places=5)

    def test_norenorm_keeps_the_original_normalisation(self) -> None:
        w, i = self._kept("k=4,norenorm")
        for r in range(4):
            order = np.argsort(-self.w6[r])[:4]
            # kept weights equal the full-routing weights of the same experts (dropped mass is lost)
            got = {int(e): float(v) for e, v in zip(i[r], w[r])}
            for e, v in zip(self.i6[r][order], self.w6[r][order]):
                self.assertAlmostEqual(got[int(e)], float(v), places=5)
            self.assertLess(float(w[r].sum()), self.scale)

    def test_bias_ranking_differs_from_weight_ranking(self) -> None:
        """With a strong selection bias the heaviest-by-weight set and the best-by-biased-score set differ somewhere."""
        wb, ib = self._kept("k=3,bias")
        ww, iw = self._kept("k=3")
        self.assertTrue(any(set(ib[r]) != set(iw[r]) for r in range(4)), "bias must be able to change the kept set")
        # and the bias variant keeps the 3 best BIASED experts of the original six
        scores = None
        xf = self.x.astype(mx.float32)
        sc = mx.sqrt(M.nn.softplus((xf @ self.g.weight.astype(mx.float32).T) / self.g.gate_temp))
        biased = np.array(sc + self.g.bias)
        for r in range(4):
            six = self.i6[r]
            best = six[np.argsort(-biased[r][six])[:3]]
            self.assertEqual(set(ib[r]), set(best))


class MaskModeTest(unittest.TestCase):
    def test_taper_zeroes_dropped_slots_and_keeps_the_shape(self) -> None:
        g, x = _gate(), _x(4)
        w6, i6 = _np(*g(x))
        w, i = _np(*g(x, None, M.RoutePolicy.parse("rows=6/4/3/3"), 2))
        self.assertEqual(w.shape, (4, 6))
        self.assertTrue(np.array_equal(i, i6))                          # slots keep their ids
        for r, k in enumerate((6, 4, 3, 3)):
            self.assertEqual(int((w[r] > 0).sum()), k, r)
            self.assertAlmostEqual(float(w[r].sum()), g.route_scale, places=5)
            keep = np.argsort(-w6[r])[:k]
            self.assertTrue(np.all(w[r][keep] > 0))

    def test_mask_equals_shape_cut_in_the_moe_output(self) -> None:
        args = _args()
        mx.random.seed(3)
        moe = M.MoE(args)
        moe.gate.weight = mx.random.normal(moe.gate.weight.shape) * 0.5
        moe.gate.bias = mx.random.normal(moe.gate.bias.shape) * 0.3
        moe.layer_id = 4
        mx.eval(moe.parameters())
        x = _x(4)
        outs = {}
        for spec in ("k=4", "k=4,mask"):
            with M.route_scope(M.RoutePolicy.parse(spec)):
                y = moe(x)
            mx.eval(y)
            outs[spec] = np.array(y)
        self.assertTrue(np.allclose(outs["k=4"], outs["k=4,mask"], atol=1e-5), float(np.abs(outs["k=4"] - outs["k=4,mask"]).max()))
        y_full = np.array(moe(x))
        self.assertGreater(float(np.abs(outs["k=4"] - y_full).max()), 1e-4, "the cut must change the output (non-vacuous)")


class ScopeAndLogTest(unittest.TestCase):
    def test_scope_applies_restores_and_nests(self) -> None:
        self.assertIsNone(M._ACTIVE_POLICY)
        a, b = M.RoutePolicy.parse("k=4"), M.RoutePolicy.parse("k=3")
        with M.route_scope(a):
            self.assertIs(M._ACTIVE_POLICY, a)
            self.assertEqual(M.policy_key(), "k=4")
            with M.route_scope(b):
                self.assertIs(M._ACTIVE_POLICY, b)
            self.assertIs(M._ACTIVE_POLICY, a)
            with M.route_scope(None):
                self.assertIsNone(M._ACTIVE_POLICY)
        self.assertIsNone(M._ACTIVE_POLICY)
        with self.assertRaises(RuntimeError):
            with M.route_scope(a):
                raise RuntimeError("x")
        self.assertIsNone(M._ACTIVE_POLICY)
        self.assertIsNone(M.policy_key())

    def test_moe_uses_the_scope_only_inside_it_and_only_for_small_n(self) -> None:
        args = _args()
        mx.random.seed(5)
        moe = M.MoE(args)
        moe.gate.weight = mx.random.normal(moe.gate.weight.shape) * 0.5
        moe.layer_id = 1
        mx.eval(moe.parameters())
        x4, x40 = _x(4, seed=2), _x(40, seed=3)
        base4, base40 = np.array(moe(x4)), np.array(moe(x40))
        with M.route_scope(M.RoutePolicy.parse("k=3")):
            in4, in40 = np.array(moe(x4)), np.array(moe(x40))
        self.assertFalse(np.allclose(in4, base4, atol=1e-5), "inside the scope a 4-row call is cut")
        self.assertTrue(np.array_equal(in40, base40), "a prefill-sized call (> 16 rows) is never cut")
        self.assertTrue(np.array_equal(np.array(moe(x4)), base4), "outside the scope nothing changes")

    def test_log_records_small_calls_and_drains(self) -> None:
        args = _args()
        mx.random.seed(6)
        moe = M.MoE(args)
        moe.gate.weight = mx.random.normal(moe.gate.weight.shape) * 0.5
        moe.layer_id = 9
        mx.eval(moe.parameters())
        old = M._ROUTE_LOG_ON
        M._ROUTE_LOG_ON = True
        try:
            M.route_log_drain()
            mx.eval(moe(_x(4)), moe(_x(40, seed=9)))
            rec = M.route_log_drain()
            self.assertEqual(len(rec), 1)
            lid, idx, w = rec[0]
            self.assertEqual(lid, 9)
            self.assertEqual(tuple(idx.shape), (4, 6))
            self.assertEqual(tuple(w.shape), (4, 6))
            self.assertEqual(M.route_log_drain(), [])
        finally:
            M._ROUTE_LOG_ON = old
            M.route_log_drain()

    def test_draft_gate_ignores_a_policy_it_is_never_given(self) -> None:
        args = _args(dspark_topk=3)
        g = M.Gate(args, n_experts=16, topk=3)
        mx.random.seed(7)
        g.weight = mx.random.normal(g.weight.shape)
        x = _x(4)
        with M.route_scope(M.RoutePolicy.parse("k=2")):
            w, i = _np(*g(x))                                           # the DraftMoE call convention: no policy argument
        self.assertEqual(w.shape, (4, 3))


class AblationTest(unittest.TestCase):
    """PROFILING-ONLY ``abl=`` tokens: the forward drops a component so its wall time shows what the component costs."""

    def _moe(self):
        args = _args()
        mx.random.seed(11)
        moe = M.MoE(args)
        moe.gate.weight = mx.random.normal(moe.gate.weight.shape) * 0.5
        moe.layer_id = 2
        mx.eval(moe.parameters())
        return moe

    def test_grammar_and_identity(self) -> None:
        p = M.RoutePolicy.parse("k=6,abl=experts/shared")
        self.assertEqual(sorted(p.ablate), ["experts", "shared"])
        self.assertEqual(p.id, "k=6,abl=experts/shared")
        self.assertEqual(M.RoutePolicy.parse(p.id).id, p.id)
        self.assertFalse(p.applies(3, 6), "k=6 keeps every expert: an ablation spec must not also cut")
        self.assertEqual(M.RoutePolicy.parse("k=4").ablate, frozenset())

    def test_ablated_experts_leave_only_the_shared_expert(self) -> None:
        moe, x = self._moe(), _x(4)
        shared_only = np.array(moe.shared_experts(x).astype(mx.float32).astype(x.dtype))
        with M.route_scope(M.RoutePolicy.parse("k=6,abl=experts")):
            got = np.array(moe(x))
        self.assertTrue(np.allclose(got, shared_only, atol=1e-5))
        full = np.array(moe(x))
        self.assertGreater(float(np.abs(full - got).max()), 1e-4, "non-vacuous: the routed experts contribute")

    def test_ablated_shared_leaves_only_the_routed_experts(self) -> None:
        moe, x = self._moe(), _x(4)
        full = np.array(moe(x))
        with M.route_scope(M.RoutePolicy.parse("k=6,abl=shared")):
            no_shared = np.array(moe(x))
        shared = np.array(moe.shared_experts(x).astype(mx.float32))
        self.assertTrue(np.allclose(full - no_shared, shared, atol=1e-4))

    def test_dup_variants_are_numerically_identical(self) -> None:
        """abl=dup_*: the component runs twice and the copy is folded in with weight 0.0 -- same routing, same output, more work."""
        moe, x = self._moe(), _x(4)
        base = np.array(moe(x))
        for name in ("dup_experts", "dup_shared", "dup_moe_allsum"):
            with M.route_scope(M.RoutePolicy.parse(f"k=6,abl={name}")):
                got = np.array(moe(x))
            self.assertTrue(np.array_equal(got, base), name)
        with M.route_scope(M.RoutePolicy.parse("k=6,abl=dup_experts/dup_shared/dup_moe_allsum")):
            self.assertTrue(np.array_equal(np.array(moe(x)), base))

    def test_prefill_sized_calls_are_never_ablated(self) -> None:
        moe, x = self._moe(), _x(40, seed=4)
        base = np.array(moe(x))
        with M.route_scope(M.RoutePolicy.parse("k=6,abl=experts/shared")):
            self.assertTrue(np.array_equal(np.array(moe(x)), base))


class ParseTest(unittest.TestCase):
    def test_grammar_and_id(self) -> None:
        p = M.RoutePolicy.parse("k=4")
        self.assertEqual((p.rows, p.renorm, p.by_bias, p.id), ((4,), True, False, "k=4"))
        p = M.RoutePolicy.parse("rows=6/4/3/3,norenorm,bias,nocut=0-2/9")
        self.assertEqual(p.rows, (6, 4, 3, 3))
        self.assertFalse(p.renorm)
        self.assertTrue(p.by_bias)
        self.assertEqual(sorted(p.nocut), [0, 1, 2, 9])
        self.assertEqual(M.RoutePolicy.parse(p.id).id, p.id)           # canonical round trip
        self.assertEqual(p.row_k(6, 6), [6, 4, 3, 3, 3, 3])
        self.assertFalse(M.RoutePolicy.parse("k=3,mask").uniform())
        self.assertTrue(M.RoutePolicy.parse("k=3").uniform())

    def test_errors(self) -> None:
        for bad in ("", "norenorm", "k=0", "foo=1", "rows=4/0"):
            with self.assertRaises(ValueError, msg=bad):
                M.RoutePolicy.parse(bad)


if __name__ == "__main__":
    unittest.main()