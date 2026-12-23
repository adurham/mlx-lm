# Copyright © 2024 Apple Inc.

import threading
import unittest

import mlx.core as mx

from mlx_lm.sample_utils import (
    _top_candidates,
    apply_min_p,
    apply_top_k,
    apply_top_p,
    apply_xtc,
    make_frequency_penalty,
    make_logits_processors,
    make_presence_penalty,
    make_sampler,
)


class TestSampleUtils(unittest.TestCase):
    def test_apply_top_p(self):
        probs = mx.array([0.9, 0.0, 0.0, 0.1])[None]
        logits = mx.log(probs)

        new_logits = apply_top_p(logits, 0.3)
        actual_probs = mx.softmax(new_logits.squeeze())
        self.assertEqual(actual_probs.tolist(), [1.0, 0.0, 0.0, 0.0])

        new_logits = apply_top_p(logits, 0.95)
        actual_probs = mx.softmax(new_logits.squeeze())
        self.assertTrue(mx.allclose(probs.squeeze(), actual_probs))

        probs = mx.array([0.0, 0.5, 0.4, 0.1])[None]
        logits = mx.log(probs)
        new_logits = apply_top_p(logits, 0.4)
        actual_probs = mx.softmax(new_logits.squeeze())
        self.assertEqual(actual_probs.tolist(), [0.0, 1.0, 0.0, 0.0])

        new_logits = apply_top_p(logits, 0.6)
        actual_probs = mx.softmax(new_logits.squeeze())
        self.assertEqual(
            [round(p, 4) for p in actual_probs.tolist()], [0.0, 0.5556, 0.4444, 0.0]
        )

        new_logits = apply_top_p(logits, 0.95)
        actual_probs = mx.softmax(new_logits.squeeze())
        actual_rounded = [round(p, 4) for p in actual_probs.tolist()]
        expected_rounded = [0.0, 0.5, 0.4, 0.1]
        self.assertEqual(actual_rounded, expected_rounded)
        self.assertAlmostEqual(sum(actual_probs.tolist()), 1.0)

        # Batch mode works
        probs = mx.array([[0.9, 0.0, 0.0, 0.1], [0.0, 0.8, 0.1, 0.1]])
        logits = mx.log(probs)
        new_logits = apply_top_p(logits, 0.5)
        actual_probs = mx.softmax(new_logits, axis=-1)
        self.assertEqual(
            actual_probs.tolist(), [[1.0, 0.0, 0.0, 0.0], [0.0, 1.0, 0.0, 0.0]]
        )

    def test_apply_top_p_keeps_top_token_at_tiny_thresholds(self):
        probs = mx.array([0.9, 0.0, 0.0, 0.1])[None]
        logits = mx.log(probs)
        for top_p in (1e-8, 1e-6, 1e-4):
            actual_probs = mx.softmax(apply_top_p(logits, top_p).squeeze())
            self.assertEqual(actual_probs.tolist(), [1.0, 0.0, 0.0, 0.0])

        mx.random.seed(0)
        logits = mx.random.normal((2, 4096)) * 3
        logprobs = logits - mx.logsumexp(logits, axis=-1, keepdims=True)
        for dtype in (mx.float32, mx.float16, mx.bfloat16):
            x = logprobs.astype(dtype)
            for top_p in (1e-8, 1e-4, 1e-3):
                filtered = apply_top_p(x, top_p)
                kept = (filtered > -float("inf")).sum(axis=-1)
                self.assertTrue((kept > 0).all().item())
                self.assertEqual(
                    filtered.max(axis=-1).tolist(), x.max(axis=-1).tolist()
                )

    def test_apply_min_p(self):
        probs = mx.array([0.9, 0.0, 0.0, 0.1])[None]
        logits = mx.log(probs)
        new_logits = apply_min_p(logits, 0.8)
        actual_probs = mx.softmax(new_logits.squeeze())
        self.assertEqual(actual_probs.tolist(), [1.0, 0.0, 0.0, 0.0])

        probs = mx.array([0.9, 0.0, 0.0, 0.1])[None]
        logits = mx.log(probs)
        new_logits = apply_min_p(logits, 0.05)
        actual_probs = mx.softmax(new_logits.squeeze())
        self.assertTrue(mx.allclose(actual_probs, mx.squeeze(probs)))

        # Batch mode works
        probs = mx.array([[0.9, 0.0, 0.0, 0.1], [0.0, 0.8, 0.0, 0.1]])
        logits = mx.log(probs)
        new_logits = apply_min_p(logits, 0.7)
        actual_probs = mx.softmax(new_logits, axis=-1)
        self.assertEqual(
            actual_probs.tolist(), [[1.0, 0.0, 0.0, 0.0], [0.0, 1.0, 0.0, 0.0]]
        )

    def test_apply_min_p_min_tokens_to_keep(self):
        # min_tokens_to_keep > 1 must execute (regression: bare Python
        # False passed to mx.put_along_axis raised TypeError) and must
        # keep exactly that many candidates under an aggressive filter.
        probs = mx.array([0.7, 0.2, 0.05, 0.05])[None]
        logits = mx.log(probs)
        new_logits = apply_min_p(logits, 0.9, min_tokens_to_keep=2)
        kept = (new_logits > -float("inf")).sum().item()
        self.assertEqual(kept, 2)

        # Batch mode
        probs = mx.array([[0.9, 0.05, 0.03, 0.02], [0.4, 0.3, 0.2, 0.1]])
        logits = mx.log(probs)
        new_logits = apply_min_p(logits, 0.99, min_tokens_to_keep=3)
        kept_per_row = (new_logits > -float("inf")).sum(axis=-1).tolist()
        self.assertEqual(kept_per_row, [3, 3])

    def test_apply_top_k(self):
        probs = mx.array([0.9, 0.0, 0.0, 0.1])[None]
        logits = mx.log(probs)

        new_logits = apply_top_k(logits, 1)
        actual_probs = mx.softmax(new_logits.squeeze())
        self.assertEqual(actual_probs.tolist(), [1.0, 0.0, 0.0, 0.0])

        probs = mx.array([0.6, 0.0, 0.1, 0.3])[None]
        logits = mx.log(probs)
        new_logits = apply_top_k(logits, 2)
        actual_probs = mx.softmax(new_logits.squeeze())
        self.assertEqual(
            [round(p, 4) for p in actual_probs.tolist()], [0.6667, 0.0, 0.0, 0.3333]
        )

        # Batch mode works
        probs = mx.array([[0.9, 0.0, 0.0, 0.1], [0.0, 0.8, 0.0, 0.1]])
        logits = mx.log(probs)

        new_logits = apply_top_k(logits, 1)
        actual_probs = mx.softmax(new_logits, axis=-1)
        self.assertEqual(
            actual_probs.tolist(), [[1.0, 0.0, 0.0, 0.0], [0.0, 1.0, 0.0, 0.0]]
        )

    def test_apply_xtc(self):
        # Test the threshold
        probs = mx.array([[0.4, 0.3, 0.15, 0.15]])
        new_probs = mx.softmax(apply_xtc(mx.log(probs), 1, 0.2, []), -1)
        expected = mx.array([[0, 0.5, 0.25, 0.25]])
        self.assertTrue(mx.allclose(new_probs, expected))
        probs = mx.array([[0.4, 0.3, 0.15, 0.15]])
        new_probs = mx.softmax(apply_xtc(mx.log(probs), 1, 0.1, []), -1)
        expected = mx.array([[0, 0.0, 0.5, 0.5]])
        self.assertTrue(mx.allclose(new_probs, expected))

        # Test the special tokens
        probs = mx.array([[0.4, 0.3, 0.15, 0.15]])
        new_probs = mx.softmax(apply_xtc(mx.log(probs), 1, 0.1, [0]), -1)
        expected = mx.array([[4 / 7, 0.0, 1.5 / 7, 1.5 / 7]])
        self.assertTrue(mx.allclose(new_probs, expected))

        # Test that with probability 0 the probs don't change
        probs = mx.array([[0.4, 0.3, 0.15, 0.15]])
        new_probs = mx.softmax(apply_xtc(mx.log(probs), 0, 0.1, [0]), -1)
        self.assertTrue(mx.allclose(new_probs, probs))

        # Test that the threshold is computed per row in a batch
        probs = mx.array([[0.6, 0.25, 0.1, 0.05], [0.9, 0.05, 0.03, 0.02]])
        batched = mx.softmax(apply_xtc(mx.log(probs), 1, 0.2, []), -1)
        for i in range(probs.shape[0]):
            alone = mx.softmax(apply_xtc(mx.log(probs[i : i + 1]), 1, 0.2, []), -1)
            self.assertTrue(mx.allclose(batched[i : i + 1], alone))

        # Test that each row in a batch draws its own probability
        logits = mx.log(mx.array([[0.5, 0.3, 0.2]] * 64))
        masked = mx.isinf(apply_xtc(logits, 0.5, 0.1, [])[:, 0])
        self.assertTrue(0 < masked.sum().item() < 64)

    def test_presence_penalty(self):
        # Token appears multiple times - penalty applied once
        tokens = mx.array([0, 0, 0, 1, 1])
        logits = mx.zeros((1, 4))
        processor = make_presence_penalty(0.5, context_size=5)
        result = processor(tokens, logits)
        # Token 0 appears 3 times, token 1 appears 2 times - both penalized once
        self.assertAlmostEqual(result[0, 0].item(), -0.5)
        self.assertAlmostEqual(result[0, 1].item(), -0.5)
        # Tokens not in context not penalized
        self.assertAlmostEqual(result[0, 2].item(), 0.0)
        self.assertAlmostEqual(result[0, 3].item(), 0.0)

    def test_frequency_penalty(self):
        # Token appears multiple times - penalty applied proportionally
        tokens = mx.array([0, 0, 0, 1, 1])
        logits = mx.zeros((1, 4))
        processor = make_frequency_penalty(0.5, context_size=5)
        result = processor(tokens, logits)
        # Token 0 appears 3 times -> 3 * 0.5 = 1.5 penalty
        self.assertAlmostEqual(result[0, 0].item(), -1.5)
        # Token 1 appears 2 times -> 2 * 0.5 = 1.0 penalty
        self.assertAlmostEqual(result[0, 1].item(), -1.0)
        # Tokens not in context not penalized
        self.assertAlmostEqual(result[0, 2].item(), 0.0)
        self.assertAlmostEqual(result[0, 3].item(), 0.0)

    def test_repetition_penalty_count_aware(self):
        from mlx_lm.sample_utils import make_repetition_penalty

        penalty = 1.5
        # Token 0 appears 3x (positive logit), token 1 appears 2x (negative
        # logit). The count-aware penalty applies ``penalty ** count`` — a token
        # dominating the window is penalized geometrically harder. This is the
        # fix for decode-loop degeneration: the old presence-based version
        # applied the penalty ONCE regardless of repeat count, so it could not
        # break a tight loop.
        tokens = mx.array([0, 0, 0, 1, 1])
        logits = mx.array([[2.0, -2.0, 0.0, 4.0]])
        processor = make_repetition_penalty(penalty, context_size=5)
        result = processor(tokens, logits)
        # Token 0 (positive, 3x): 2.0 / 1.5**3
        self.assertAlmostEqual(result[0, 0].item(), 2.0 / (penalty**3), places=4)
        # Token 1 (negative, 2x): -2.0 * 1.5**2
        self.assertAlmostEqual(result[0, 1].item(), -2.0 * (penalty**2), places=4)
        # Token 2 absent: untouched
        self.assertAlmostEqual(result[0, 2].item(), 0.0, places=4)
        # Token 3 absent: untouched
        self.assertAlmostEqual(result[0, 3].item(), 4.0, places=4)

    def test_repetition_penalty_count_one_backward_compat(self):
        from mlx_lm.sample_utils import make_repetition_penalty

        penalty = 1.5
        # Every token appears exactly once: count-aware factor == penalty, i.e.
        # identical to the original single-application behaviour. Guards against
        # regressing normal (non-looping) generation.
        tokens = mx.array([0, 1, 2, 3])
        logits = mx.array([[2.0, -2.0, 5.0, -0.5]])
        processor = make_repetition_penalty(penalty, context_size=64)
        result = processor(tokens, logits)
        self.assertAlmostEqual(result[0, 0].item(), 2.0 / penalty, places=4)
        self.assertAlmostEqual(result[0, 1].item(), -2.0 * penalty, places=4)
        self.assertAlmostEqual(result[0, 2].item(), 5.0 / penalty, places=4)
        self.assertAlmostEqual(result[0, 3].item(), -0.5 * penalty, places=4)

    def test_make_logits_processors(self):
        # Create processors with all three penalty types
        tokens = mx.array([0, 0, 0, 1, 1])
        # Use non-zero logits so repetition penalty has effect
        logits = mx.array([[1.0, 0.5, 0.0, -0.5]])
        processors = make_logits_processors(
            repetition_penalty=1.5,
            repetition_context_size=5,
            presence_penalty=0.5,
            presence_context_size=5,
            frequency_penalty=0.25,
            frequency_context_size=5,
        )
        # Apply all processors
        for processor in processors:
            logits = processor(tokens, logits)
        # Repetition penalty is now COUNT-AWARE (penalty ** count):
        # Token 0 (appears 3x): 1.0/1.5**3 - 0.5 - 3*0.25 = 0.2963 - 0.5 - 0.75
        # Token 1 (appears 2x): 0.5/1.5**2 - 0.5 - 2*0.25 = 0.2222 - 0.5 - 0.5
        # Token 2 (not in context): 0.0 (no penalty)
        # Token 3 (not in context): -0.5 (no penalty)
        self.assertAlmostEqual(logits[0, 0].item(), -0.9537, places=4)
        self.assertAlmostEqual(logits[0, 1].item(), -0.7778, places=4)
        self.assertAlmostEqual(logits[0, 2].item(), 0.0, places=4)
        self.assertAlmostEqual(logits[0, 3].item(), -0.5, places=4)

    def test_top_k_shortcut_has_the_distribution_of_the_chain(self):
        for seed, vocab in enumerate((128, 5_000, 248_320)):
            key = mx.random.key(seed)
            logits = mx.random.normal((3, vocab), key=key) * mx.array([[0.5], [2], [6]])
            logprobs = logits - mx.logsumexp(logits, axis=-1, keepdims=True)
            for top_k in (1, 20, 100):
                for top_p in (0.0, 0.01, 0.5, 0.95, 1.0):
                    for min_p in (0.0, 0.1):
                        x = logprobs
                        if 0 < top_p < 1:
                            x = apply_top_p(x, top_p)
                        if min_p:
                            x = apply_min_p(x, min_p)
                        chain = apply_top_k(x, top_k)
                        ids, kept = _top_candidates(logprobs, top_k, top_p, min_p)
                        got = mx.full(chain.shape, -mx.inf)
                        got = mx.put_along_axis(got, ids, kept, axis=-1)
                        self.assertTrue(mx.array_equal(got, chain))

    def test_top_k_shortcut_samples(self):
        probs = mx.array([[0.4, 0.3, 0.2, 0.06, 0.04]])
        sampler = make_sampler(temp=1.0, top_p=0.85, top_k=4)
        mx.random.seed(0)
        tokens = sampler(mx.repeat(mx.log(probs), 20_000, axis=0))
        self.assertEqual(tokens.shape, (20_000,))
        for token, want in enumerate((4 / 9, 3 / 9, 2 / 9, 0, 0)):
            share = (tokens == token).astype(mx.float32).mean().item()
            self.assertAlmostEqual(share, want, delta=0.02)
        cold = make_sampler(temp=0.01, top_k=3)
        self.assertEqual(cold(mx.log(probs)).tolist(), [0])
        self.assertEqual(cold(mx.log(probs)[0]).shape, ())

    def test_sampler_prng_across_threads(self):
        sampler = make_sampler(temp=1.0)
        logits = mx.random.normal((1, 128))
        mx.eval(logits)

        results = {}

        def worker():
            tokens = [sampler(logits).item() for _ in range(16)]
            results["tokens_differ"] = len(set(tokens)) > 1

            mx.random.seed(1234)
            a = sampler(logits).item()
            mx.random.seed(1234)
            b = sampler(logits).item()
            results["seed_reproducible"] = a == b

            mx.clear_streams()

        t = threading.Thread(target=worker)
        t.start()
        t.join()

        self.assertTrue(results["tokens_differ"])
        self.assertTrue(results["seed_reproducible"])


if __name__ == "__main__":
    unittest.main()
