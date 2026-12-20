# Copyright © 2026 Adam Durham (hermes-gw)
"""The DSpark draft head shares the body's memoized position arrays (cos / sin of a position range, ring slots).

``attention.py`` / ``cache.py`` / ``spec.py`` already build every per-position array once per round and share it between layers (``cos_sin_rows``, ``ring_slots``, ``shared_rope_freqs``). ``mtp.py`` never did: its three
draft stages rebuilt the same [n, 32] cos / sin three to six times per round and the same ring slots twice per stage. These tests pin that the memoized path returns EXACTLY what the old expressions returned, so the
draft's values (and with them its tokens) are unchanged, and that the three stages really share one array.

Run (mlx-lm worktree root):

    PYTHONPATH=$PWD <venv>/bin/python -m pytest tests/test_dsv41_draft_memo.py -x -q
"""

import unittest

import mlx.core as mx
import numpy as np

from mlx_lm.models.deepseek_v41 import layers as L
from mlx_lm.models.deepseek_v41 import mtp

ROPE = (64, 0, 10000.0, 1.0, 32, 1)          # (rope_head_dim, original_seq_len=0 (YaRN off), theta, factor, beta_fast, beta_slow): the draft attention's own parameter tuple shape


class RopeMemoTest(unittest.TestCase):
    def test_memoized_cos_sin_equal_the_old_expression_bit_for_bit(self):
        fv_old = L.rope_freqs(*ROPE)
        fv = L.shared_rope_freqs(*ROPE)
        for start, end in ((0, 3), (491245, 491248), (491245, 491250), (7, 7 + 16), (100, 100 + 17), (3, 2051)):     # decode, draft block, memo limit, just over it, a prefill chunk
            c0, s0 = L.cos_sin_at(fv_old, mx.arange(start, end))
            c1, s1 = L.cos_sin_rows(fv, start, end)
            mx.eval(c0, s0, c1, s1)
            self.assertTrue(bool(mx.array_equal(c0, c1)) and bool(mx.array_equal(s0, s1)), (start, end))

    def test_every_stage_gets_the_same_array_for_the_same_positions(self):
        a = L.shared_rope_freqs(*ROPE)
        b = L.shared_rope_freqs(*ROPE)
        self.assertIs(a, b)
        c1 = L.cos_sin_rows(a, 500, 503)
        c2 = L.cos_sin_rows(b, 500, 503)
        self.assertIs(c1[0], c2[0])
        self.assertIs(c1[1], c2[1])

    def test_the_draft_attention_uses_the_shared_vector(self):
        src = open(mtp.__file__).read()
        self.assertIn("shared_rope_freqs(*self._rope)", src)
        self.assertNotIn("cos_sin_at(", src)


class RingSlotsTest(unittest.TestCase):
    def _old_append(self, win, n_ctx, kv):
        l = kv.shape[1]
        keep = min(l, win.shape[1])
        slots = (n_ctx + l - keep + mx.arange(keep)) % win.shape[1]
        win[:, slots] = kv[:, l - keep:]
        return win, n_ctx + l

    def _old_chrono(self, win, n_ctx):
        window = win.shape[1]
        wp = min(n_ctx, window)
        if wp == 0:
            return win[:, :0]
        return win[:, (n_ctx - wp + mx.arange(wp)) % window]

    def test_window_append_and_chrono_equal_the_old_expressions_through_a_wrap(self):
        rng = np.random.default_rng(4)
        window, hd = 16, 8
        dw = mtp.DraftWindow(1, window, hd)
        ref = mx.zeros((1, window, hd), dtype=mx.float32)
        n_ctx = 0
        for step, l in enumerate((3, 1, 4, 2, 5, 3, 40, 1, 2, 3)):                         # accepted+1 rows per round, then a prefill-sized chunk longer than the window
            kv = mx.array(rng.standard_normal((1, l, hd)).astype(np.float32))
            dw.append(kv)
            ref, n_ctx = self._old_append(ref, n_ctx, kv.astype(mx.float32))
            mx.eval(dw.win_kv, ref)
            self.assertTrue(bool(mx.array_equal(dw.win_kv, ref)), step)
            got, want = dw.chrono(), self._old_chrono(ref, n_ctx)
            mx.eval(got, want)
            self.assertTrue(bool(mx.array_equal(got, want)), step)
            self.assertEqual(dw.n_ctx, n_ctx)

    def test_three_stage_windows_at_one_position_share_their_slot_arrays(self):
        stages = [mtp.DraftWindow(1, 128, 8) for _ in range(3)]
        kv = mx.zeros((1, 4, 8), dtype=mx.float32)
        for s in stages:
            s.append(kv)
        seen = []
        orig = L.pos_memo

        def spy(key, fn):
            v = orig(key, fn)
            seen.append((key, id(v)))
            return v

        L.pos_memo = spy                                                                   # ring_slots / cos_sin_rows resolve pos_memo at call time
        try:
            for s in stages:
                s.chrono()
        finally:
            L.pos_memo = orig
        ids = {i for _k, i in seen}
        self.assertEqual(len(seen), 3)
        self.assertEqual(len(ids), 1, "the three stages' ring-slot arrays are one array")


if __name__ == "__main__":
    unittest.main()
