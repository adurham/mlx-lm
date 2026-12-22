# Copyright © 2024 Apple Inc.

import tempfile
import unittest
from pathlib import Path

from tokenizers import Tokenizer
from tokenizers.models import WordLevel
from transformers import PreTrainedTokenizerFast

from mlx_lm import tokenizer_utils
from mlx_lm.chat_templates import deepseek_v32
from mlx_lm.tokenizer_utils import (
    BPEStreamingDetokenizer,
    NaiveStreamingDetokenizer,
    SPMStreamingDetokenizer,
    TokenizerWrapper,
)
from mlx_lm.tool_parsers import pythonic
from mlx_lm.utils import load_tokenizer


def make_tokenizer(tokens, chat_template=None):
    """A word-level tokenizer with the given vocab and chat template."""
    vocab = {t: i for i, t in enumerate(["<unk>", *tokens])}
    backend = Tokenizer(WordLevel(vocab, unk_token="<unk>"))
    tokenizer = PreTrainedTokenizerFast(tokenizer_object=backend, unk_token="<unk>")
    tokenizer.chat_template = chat_template
    return TokenizerWrapper(tokenizer)


class TestTokenizers(unittest.TestCase):

    def check_tokenizer(self, tokenizer):
        def check(tokens):
            expected_text = tokenizer.decode(tokens)
            detokenizer = tokenizer.detokenizer
            detokenizer.reset()
            text = ""
            for e, t in enumerate(tokens):
                detokenizer.add_token(t)
                seg = detokenizer.last_segment
                text += seg
                self.assertEqual(detokenizer.tokens, tokens[: e + 1])
            detokenizer.finalize()
            text += detokenizer.last_segment
            self.assertEqual(text, expected_text)

        tokens = tokenizer.encode("こんにちは！私の名前はAI")
        check(tokens)

        tokens = tokenizer.encode("⊕ ⊻ ∧ ¬")
        check(tokens)

        tokens = tokenizer.encode("a ,b")
        check(tokens)

        tokens = tokenizer.encode('{"why_its_funny" :"a_joke_explainer" ,"rating":3.5}')
        check(tokens)

        tokens = tokenizer.encode("3 3")
        check(tokens)

        tokens = tokenizer.encode("import 'package:flutter/material.dart';")
        check(tokens)

        tokens = tokenizer.encode("hello\nworld")
        check(tokens)

    def test_tokenizers(self):
        tokenizer_repos = [
            ("mlx-community/Qwen1.5-0.5B-Chat-4bit", BPEStreamingDetokenizer),
            ("mlx-community/Mistral-7B-v0.2-4bit", SPMStreamingDetokenizer),
            ("mlx-community/Phi-3.5-mini-instruct-4bit", SPMStreamingDetokenizer),
            ("mlx-community/Mistral-7B-Instruct-v0.3", SPMStreamingDetokenizer),
            ("mlx-community/Llama-3.2-1B-Instruct-4bit", BPEStreamingDetokenizer),
            ("mlx-community/Falcon3-7B-Instruct-4bit", BPEStreamingDetokenizer),
        ]
        for tokenizer_repo, expected_detokenizer in tokenizer_repos:
            with self.subTest(tokenizer=tokenizer_repo):
                tokenizer = load_tokenizer(tokenizer_repo)
                tokenizer.decode([0, 1, 2])
                self.assertTrue(isinstance(tokenizer.detokenizer, expected_detokenizer))
                self.check_tokenizer(tokenizer)

        # Try one with a naive detokenizer
        tokenizer = load_tokenizer("mlx-community/Llama-3.2-1B-Instruct-4bit")
        tokenizer = TokenizerWrapper(
            tokenizer._tokenizer, detokenizer_class=NaiveStreamingDetokenizer
        )
        self.assertIsInstance(tokenizer.detokenizer, NaiveStreamingDetokenizer)
        self.check_tokenizer(tokenizer)

    def test_bpe_multibyte_split_across_tokens(self):
        """A multi-byte UTF-8 char whose bytes span two BPE tokens, followed by
        an unrelated complete token, must NOT corrupt to U+FFFD.

        Regression for the DSv4 narrow-no-break-space (U+202F) bug: the model
        emits U+202F as two byte-level tokens ('âĢ' = e2,80 then '¯' = af). When
        the incomplete 'âĢ' half was buffered and the next word token arrived,
        the old add_token flushed the still-incomplete prefix as '�'
        (rendering 'Chain, or' as 'Chain,�or'). The detokenizer must instead
        retain the incomplete trailing bytes and only flush complete UTF-8.
        """
        from mlx_lm.tokenizer_utils import BPEStreamingDetokenizer, _byte_decoder

        # Build a minimal fake HF-like tokenizer exposing just what the
        # BPEStreamingDetokenizer __init__ needs: vocab (id->char) + the
        # clean_up flag. We map ids to the byte-level BPE chars for the three
        # bytes of U+202F (e2,80,af) plus a couple of ASCII chars.
        inv = {b: c for c, b in _byte_decoder().items()}
        ch_e2, ch_80, ch_af = inv[0xE2], inv[0x80], inv[0xAF]
        # token 0 -> 'âĢ' (e2,80), token 1 -> '¯' (af), 2 -> 'o', 3 -> 'r', 4 -> ','
        vocab = {
            ch_e2 + ch_80: 0,
            ch_af: 1,
            "o": 2,
            "r": 3,
            ",": 4,
        }

        class _FakeTok:
            def __init__(self, vocab):
                self.vocab = vocab
                self.clean_up_tokenization_spaces = False

            def __len__(self):
                return max(self.vocab.values()) + 1

            def convert_ids_to_tokens(self, ids):
                inv = {v: k for k, v in self.vocab.items()}
                return [inv.get(i, "") for i in ids]

        det = BPEStreamingDetokenizer(_FakeTok(vocab))

        # Stream: ',' then U+202F (two tokens) then 'o','r' -> ",\u202for"
        det.reset()
        out = ""
        for tid in [4, 0, 1, 2, 3]:
            det.add_token(tid)
            out += det.last_segment
        det.finalize()
        out += det.last_segment

        self.assertNotIn("\ufffd", out)
        self.assertEqual(out, ",\u202for")

        # The incomplete-half must be held back (empty segment), not flushed.
        det.reset()
        det.add_token(0)  # 'âĢ' — incomplete e2,80
        self.assertEqual(det.last_segment, "")
        det.add_token(1)  # '¯' — completes U+202F
        self.assertEqual(det.last_segment, "\u202f")

    def test_detokenizers_are_independent(self):
        # The batched server keeps one detokenizer per in-flight request.
        tokenizer = load_tokenizer("mlx-community/Llama-3.2-1B-Instruct-4bit")
        a = tokenizer.encode("over 40 years", add_special_tokens=False)
        b = tokenizer.encode("disengage, allowing now", add_special_tokens=False)
        n = min(len(a), len(b))
        a, b = a[:n], b[:n]

        da, db = tokenizer.detokenizer, tokenizer.detokenizer
        self.assertIsNot(da, db)

        text_a = text_b = ""
        for ta, tb in zip(a, b):
            da.add_token(ta)
            text_a += da.last_segment
            db.add_token(tb)
            text_b += db.last_segment
        da.finalize()
        text_a += da.last_segment
        db.finalize()
        text_b += db.last_segment

        self.assertEqual(text_a, tokenizer.decode(a))
        self.assertEqual(text_b, tokenizer.decode(b))

    def test_naive_detokenizer_holds_back_partial_characters(self):
        tokenizer = load_tokenizer("mlx-community/Qwen1.5-0.5B-Chat-4bit")
        tokenizer = TokenizerWrapper(
            tokenizer._tokenizer, detokenizer_class=NaiveStreamingDetokenizer
        )
        # Half of a multi-byte character.
        partial = 3219
        self.assertEqual(tokenizer.decode([partial]).count("�"), 2)

        detokenizer = tokenizer.detokenizer
        detokenizer.add_token(partial)
        self.assertEqual(detokenizer.last_segment, "")

    def test_special_tokens(self):
        tokenizer_repo = "mlx-community/DeepSeek-Coder-V2-Lite-Instruct-4bit-mlx"
        tokenizer = load_tokenizer(tokenizer_repo)

        detokenizer = tokenizer.detokenizer
        detokenizer.reset()
        detokenizer.add_token(tokenizer.eos_token_id)
        detokenizer.finalize()

        self.assertEqual(detokenizer.last_segment, tokenizer.eos_token)

    def test_tool_calling(self):
        tokenizer_repo = "mlx-community/Qwen3-4B-4bit"
        tokenizer = load_tokenizer(tokenizer_repo)
        self.assertTrue(tokenizer.has_tool_calling)
        self.assertEqual(tokenizer.tool_call_start, "<tool_call>")
        self.assertEqual(tokenizer.tool_call_end, "</tool_call>")

        tokenizer_repo = "mlx-community/Llama-3.2-1B-Instruct-4bit"
        tokenizer = load_tokenizer(tokenizer_repo)
        self.assertFalse(tokenizer.has_tool_calling)

        tokenizer_repo = "LiquidAI/LFM2.5-1.2B-Instruct-MLX-8bit"
        tokenizer = load_tokenizer(tokenizer_repo)
        self.assertTrue(tokenizer.has_tool_calling)
        self.assertEqual(tokenizer.tool_call_start, "<|tool_call_start|>")
        self.assertEqual(tokenizer.tool_call_end, "<|tool_call_end|>")
        self.assertEqual(tokenizer.tool_parser, pythonic.parse_tool_call)

    def test_thinking(self):
        tokenizer_repo = "mlx-community/Qwen3-4B-4bit"
        tokenizer = load_tokenizer(tokenizer_repo)
        self.assertTrue(tokenizer.has_thinking)
        self.assertEqual(tokenizer.think_start, "<think>")
        self.assertEqual(tokenizer.think_end, "</think>")

        tokenizer_repo = "mlx-community/Llama-3.2-1B-Instruct-4bit"
        tokenizer = load_tokenizer(tokenizer_repo)
        self.assertFalse(tokenizer.has_thinking)
        self.assertIsNone(tokenizer.think_start)
        self.assertIsNone(tokenizer.think_end)
        self.assertIsNone(tokenizer.think_start_id)
        self.assertIsNone(tokenizer.think_end_id)

    def test_thinking_from_vocab_or_template(self):
        tokenizer = make_tokenizer(["[THINK]", "[/THINK]"])
        self.assertEqual(tokenizer.think_start, "[THINK]")
        self.assertEqual(tokenizer.think_end, "[/THINK]")

        # The chat template writes the markers as text.
        tokenizer = make_tokenizer([], chat_template="{{ '<think>' }}")
        self.assertEqual(tokenizer.think_start, "<think>")
        self.assertEqual(tokenizer.think_end, "</think>")

    def test_thinking_markers_from_config(self):
        markers = {"think_start": "[THINK]\n", "think_end": "[/THINK]"}
        with tempfile.TemporaryDirectory() as path:
            vocab = ["<think>", "</think>", "[THINK]", "[/THINK]"]
            make_tokenizer(vocab).save_pretrained(path)
            # The defaults win over the vocab, and the marker tokens drop the newline.
            tokenizer = tokenizer_utils.load(Path(path), defaults=markers)
            self.assertEqual(tokenizer.think_start, "[THINK]\n")
            self.assertEqual(tokenizer.think_start_tokens, (3,))

            config = {"think_start": "<think>", "think_end": "</think>"}
            tokenizer = tokenizer_utils.load(Path(path), config, defaults=markers)
            self.assertEqual(tokenizer.think_start, "<think>")

            for bad in ({"think_start": "[THINK]"}, {**markers, "think_start": " "}):
                with self.assertRaises(ValueError):
                    tokenizer_utils.load(Path(path), defaults=bad)

    def test_thinking_kwarg_from_template(self):
        messages = [{"role": "user", "content": "hi"}]
        tokenizer = make_tokenizer(
            ["<think>", "</think>"],
            chat_template="{% if thinking is defined and thinking %}<think>{% endif %}",
        )
        self.assertEqual(
            tokenizer.apply_chat_template(messages, tokenize=False), "<think>"
        )
        self.assertEqual(
            tokenizer.apply_chat_template(
                messages, tokenize=False, enable_thinking=False
            ),
            "",
        )

    def test_find_token(self):
        # Check that _find returns a valid index when
        # searching for a think token in short system prompts
        HI, THINK_START, THINK_END = 200, 100, 101
        find = TokenizerWrapper._find
        prompt = [HI]
        start = len(prompt) - 11
        self.assertEqual(find(prompt, [THINK_START], start=start), -1)
        self.assertEqual(find(prompt, [THINK_START], start=start, reverse=True), -1)
        prompt = [HI, THINK_START, THINK_END, THINK_START]
        self.assertEqual(find(prompt, [THINK_START], start=0), 1)
        self.assertEqual(find(prompt, [THINK_START], start=0, reverse=True), 3)

    def test_deepseek_v32_dict_arguments(self):
        call = {"name": "f", "arguments": {"a": 1}}
        expected = deepseek_v32.encode_arguments_to_dsml(
            {**call, "arguments": '{"a": 1}'}
        )
        self.assertEqual(deepseek_v32.encode_arguments_to_dsml(call), expected)

    def test_deepseek_v32_unused_kwargs(self):
        messages = [{"role": "user", "content": "Hi"}]
        expected = deepseek_v32.apply_chat_template(
            messages, add_generation_prompt=True
        )
        # E.g. reasoning_effort, which other templates read.
        out = deepseek_v32.apply_chat_template(
            messages, add_generation_prompt=True, reasoning_effort="low"
        )
        self.assertEqual(out, expected)


if __name__ == "__main__":
    unittest.main()
