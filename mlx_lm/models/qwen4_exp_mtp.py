# Copyright © 2026 Apple Inc.

"""Qwen4-MoE native Multi-Token-Prediction (MTP) drafter.

Port of ``mlx_vlm.speculative.drafters.qwen4_exp_mtp`` for the text-only
``mlx_lm`` Qwen4-MoE model.  The released Qwen4 checkpoints ship one native
hyper-connection MTP head (``mtp.*`` weights):

* two RMS norms + two projections fuse the target pre-mixer hyper-connection
  hidden state ``[B, L, hc_count * hidden_size]`` with the next token's
  embedding,
* one Qwen4 decoder layer (QSA attention + MoE MLP),
* the shared hyper-connection mixer produces the draft hidden state, and the
  *target's* ``lm_head`` maps it to logits.

The released head is trained with one MTP layer; the runtime chains the same
head autoregressively and defaults to three speculative draft tokens per
verify round (``block_size == 4`` including the pending bonus token), matching
the mlx-vlm fork's ``default_runtime_block_size = 4`` / ``qwen4_exp_mtp``
``draft block size 3`` configuration.

Everything here is opt-in: importing this module or loading a normal
``qwen4_moe`` checkpoint does not change plain generation.

Model directory layout
----------------------
This module is registered as model type ``qwen4_exp_mtp`` so
``mlx_lm.utils.load_model(Path(drafter_dir))`` loads an extracted MTP drafter
folder (config.json with ``text_config`` + model.safetensors), such as
``~/.exo/models/qwen4-35b-a3b-oQ8e-mtp-drafter``.
"""

from __future__ import annotations

from dataclasses import dataclass, replace
from typing import Any, Dict, List, Optional, Sequence, Tuple

import mlx.core as mx
import mlx.nn as nn
from .cache import KVCache
from .mtp_base import AutoregressiveMTPDraftModel
from .qwen4_moe import (
    BatchQSAKVCache,
    ModelArgs as Qwen4MoeModelArgs,
    QSAKVCache,
    Qwen4DecoderLayer,
    Qwen4GatedResidual,
    Qwen4RMSNorm,
    _create_qwen4_exp_attention_mask,
    _move_expert_projection,
    _split_expert_projection,
    _stack_expert_projection,
)
from .speculative_cache import commit_speculative_round, start_speculative_cache

MTP_PREFIXES = ("language_model.mtp.", "model.mtp.", "mtp.")
MTP_EXPERT_PROJECTIONS = {
    "layers.0.mlp.experts.gate_up_proj": (
        "layers.0.mlp.switch_mlp.gate_proj",
        "layers.0.mlp.switch_mlp.up_proj",
    ),
    "layers.0.mlp.experts.down_proj": ("layers.0.mlp.switch_mlp.down_proj",),
}

# Total tokens in one draft block, including the pending bonus token.  The
# fork's ``qwen4_exp_mtp`` sets ``default_runtime_block_size = 4`` (three
# speculative tokens per round).  The checkpoint's own ``block_size`` field
# records ``mtp_num_hidden_layers + 1`` (2 for a single native layer); the
# runtime ceiling here is what the reference uses.
DEFAULT_DRAFT_BLOCK_SIZE = 4


@dataclass
class ModelArgs(Qwen4MoeModelArgs):
    """Text config of the target checkpoint plus the runtime draft block size."""

    model_type: str = "qwen4_exp_mtp"
    # Total draft-block size including the bonus token (4 => 3 drafts).
    block_size: int = DEFAULT_DRAFT_BLOCK_SIZE

    @classmethod
    def from_dict(cls, params):
        params = dict(params)
        runtime_block = params.pop("draft_block_size", None)
        checkpoint_block = params.get("block_size")
        if runtime_block is not None:
            block_size = int(runtime_block)
        elif checkpoint_block is not None and int(checkpoint_block) > 2:
            block_size = int(checkpoint_block)
        else:
            # Checkpoint block_size is mtp_num_hidden_layers + 1; chain the
            # shared head autoregressively like the reference runtime.
            block_size = DEFAULT_DRAFT_BLOCK_SIZE
        params["block_size"] = max(2, block_size)
        return super().from_dict(params)


class Qwen4ExpMTPDraftModel(AutoregressiveMTPDraftModel):
    """Standalone runtime for Qwen4's native hyper-connection MTP head.

    Ported from mlx_vlm.speculative.drafters.qwen4_exp_mtp.Qwen4ExpMTPDraftModel
    and its AutoregressiveMTPDraftModel base.  Exo's prefill hooks
    (``reset_cache``/``predict``) and the temp/probs ``draft_tokens`` helper used
    by the non-greedy exo path are kept alongside the fork API.
    """

    # Reuse the released next-token head autoregressively with the shared
    # adaptive policy, using three drafts as the runtime ceiling.
    default_runtime_block_size = 4
    prefer_requested_block_size = False

    def __init__(self, args: ModelArgs):
        super().__init__(args)
        self.args = args
        hidden_size = args.hidden_size
        hc_hidden_size = args.hc_count * hidden_size

        self.pre_fc_norm_embedding = Qwen4RMSNorm(hidden_size, eps=args.rms_norm_eps)
        # The released head applies one global RMS normalization across all
        # hyper-connection streams before projecting them independently.
        self.pre_fc_norm_hidden = Qwen4RMSNorm(
            hc_hidden_size, eps=args.rms_norm_eps
        )
        self.fc_embedding = nn.Linear(hidden_size, hidden_size, bias=False)
        self.fc_hidden = nn.Linear(hidden_size, hidden_size, bias=False)

        layer_config = replace(
            args,
            model_type="qwen4_moe",
            num_hidden_layers=1,
            layer_types=["qwen_sparse_attention"],
            full_attention_interval=1,
            ple_layer_ids=[],
        )
        self.layers = [Qwen4DecoderLayer(layer_config, layer_idx=0)]
        self.hyper_connection_mixer = Qwen4GatedResidual(
            layer_config, use_combine=False
        )
        self._seed_prob = None

    # ------------------------------------------------------------------
    # Loading / compatibility helpers
    # ------------------------------------------------------------------

    @property
    def quant_predicate(self):
        def predicate(path, _):
            return not path.endswith("mlp.gate")

        return predicate

    @property
    def cast_predicate(self):
        return lambda _path: True

    def validate_target_compatibility(self, target_model) -> None:
        target = getattr(target_model, "language_model", target_model)
        args = getattr(target, "args", None)
        model_type = getattr(args, "model_type", "")
        if not str(model_type).startswith("qwen4"):
            raise ValueError(
                "Qwen4 MTP requires a Qwen4 target model, got "
                f"model_type={model_type!r}."
            )
        if getattr(args, "hc_count", None) != self.args.hc_count:
            raise ValueError("Qwen4 target and MTP hc_count do not match.")

    def sanitize(self, weights: Dict[str, mx.array]) -> Dict[str, mx.array]:
        stripped: Dict[str, mx.array] = {}
        for key, value in weights.items():
            for prefix in MTP_PREFIXES:
                if key.startswith(prefix):
                    key = key[len(prefix) :]
                    break
            stripped[key] = value

        # Stack per-expert layout if a full checkpoint ships experts.N.*.
        expert_keys = []
        for key in stripped:
            parts = key.split(".")
            if (
                len(parts) > 4
                and key.startswith("layers.0.mlp.experts.")
                and parts[4].isdigit()
            ):
                expert_keys.append(key)
        if expert_keys:
            for name in ("gate_proj", "up_proj", "down_proj"):
                _stack_expert_projection(
                    stripped,
                    "layers.0.mlp.experts",
                    name,
                    f"layers.0.mlp.switch_mlp.{name}",
                    self.args.num_experts,
                )

        for source, targets in MTP_EXPERT_PROJECTIONS.items():
            if len(targets) == 1:
                _move_expert_projection(stripped, source, targets[0])
            else:
                _split_expert_projection(stripped, source, targets)
        return stripped

    # ------------------------------------------------------------------
    # Target binding / state
    # ------------------------------------------------------------------

    def make_cache(self) -> List[QSAKVCache]:
        return [QSAKVCache() for _ in self.layers]

    def reset(self, target_model):
        cache = super().reset(target_model)
        self._seed_prob = None
        return cache

    def reset_cache(self) -> None:
        """Reset drafter state without rebinding the target (exo prefill hook)."""
        self._cache = self.make_cache()
        self._seed_token = None
        self._seed_hidden = None
        self._seed_prob = None
        self._next_position = 0
        self._round_appended = 0

    def _require_bound(self) -> None:
        if self._input_embed is None or self._lm_head_fn is None:
            raise RuntimeError(
                "bind(target_model) must be called before drafting so the "
                "drafter can use the target embeddings and LM head."
            )

    # ------------------------------------------------------------------
    # Forward (fork model layout)
    # ------------------------------------------------------------------

    def _target_hidden(self, hidden: mx.array) -> mx.array:
        expected = self.args.hc_count * self.args.hidden_size
        if hidden.ndim == 4:
            hidden = hidden.reshape(*hidden.shape[:-2], expected)
        if hidden.ndim != 3 or hidden.shape[-1] != expected:
            raise ValueError(
                "Qwen4 MTP expects target hidden shape "
                "[batch, tokens, hc_count * hidden_size]."
            )
        return hidden

    def fuse_inputs(self, token_embed: mx.array, hidden: mx.array) -> mx.array:
        hidden = self._target_hidden(hidden)
        projected_embedding = self.fc_embedding(
            self.pre_fc_norm_embedding(token_embed)
        )
        hidden_streams = self.pre_fc_norm_hidden(hidden).reshape(
            *hidden.shape[:-1], self.args.hc_count, self.args.hidden_size
        )
        projected_hidden = self.fc_hidden(hidden_streams)
        return (projected_embedding[..., None, :] + projected_hidden).reshape(
            hidden.shape
        )

    def _forward_hidden(
        self,
        token_embed: mx.array,
        hidden: mx.array,
        tokens: mx.array,
        cache: Optional[List[QSAKVCache]],
    ) -> Tuple[mx.array, mx.array]:
        hidden = self.fuse_inputs(token_embed, hidden)
        if cache is None:
            cache = [None] * len(self.layers)
        position_ids = self._position_ids(length=tokens.shape[1])
        mask = _create_qwen4_exp_attention_mask(hidden, cache[0])
        for layer, layer_cache in zip(self.layers, cache):
            hidden = layer(
                hidden,
                tokens,
                mask=mask,
                cache=layer_cache,
                position_ids=position_ids,
            )
        return self.hyper_connection_mixer(hidden), hidden

    # ------------------------------------------------------------------
    # Sampling helpers (temp-based compatibility API)
    # ------------------------------------------------------------------

    def _sample_from_logits(
        self, logits: mx.array, temp: float
    ) -> Tuple[mx.array, Optional[mx.array]]:
        logits = logits[:, -1, :] if logits.ndim == 3 else logits
        if temp <= 0:
            token = mx.argmax(logits, axis=-1)
            return token, None
        q = mx.softmax(logits.astype(mx.float32) / temp, axis=-1)
        token = mx.random.categorical(logits.astype(mx.float32) / temp)
        return token, q

    def _temp_sampler(self, temp: float):
        if temp <= 0:
            return None
        return lambda logits: mx.random.categorical(
            (logits[:, -1, :] if logits.ndim == 3 else logits).astype(mx.float32)
            / temp
        )

    def _set_seed_from_hidden_compat(self, logits_hidden: mx.array, temp: float) -> None:
        logits = self._lm_head_fn(logits_hidden[:, -1:, :])
        token, q = self._sample_from_logits(logits, temp)
        self._seed_token = token.reshape(-1, 1)
        self._seed_prob = q

    def prefill_from_target_hidden(
        self,
        input_ids: mx.array,
        hidden: mx.array,
        bonus_token,
        sampler=None,
        token_dtype: mx.Dtype = mx.int32,
        greedy: bool = True,
        temp: Optional[float] = None,
    ) -> None:
        if temp is not None:
            greedy = temp <= 0
            sampler = self._temp_sampler(temp)
        super().prefill_from_target_hidden(
            input_ids, hidden, bonus_token, sampler, token_dtype, greedy
        )
        self._seed_prob = None

    def predict(
        self,
        hidden: mx.array,
        tokens: mx.array,
        token_dtype: mx.Dtype = mx.int32,
    ) -> mx.array:
        """Append ``(hidden_i, tokens_i)`` pairs to the draft cache."""
        tokens = mx.asarray(tokens).astype(token_dtype)
        if tokens.ndim == 1:
            tokens = tokens[None, :]
        logits_hidden, _ = self._forward_tokens(tokens, hidden, token_dtype)
        return logits_hidden

    # ------------------------------------------------------------------
    # Drafting / accepting
    # ------------------------------------------------------------------

    def draft_tokens(
        self,
        hidden: mx.array,
        first_token_arr,
        gamma: int,
        temp: float = 0.0,
        token_dtype: mx.Dtype = mx.int32,
        greedy: Optional[bool] = None,
    ) -> Tuple[List[mx.array], List[Optional[mx.array]]]:
        """Chain ``gamma`` draft tokens (temp/probs compatibility API)."""
        self._require_bound()
        if greedy is None:
            greedy = temp <= 0
        if greedy:
            temp = 0.0
        gamma = int(gamma)
        if gamma <= 0:
            return [], []

        draft_ids: List[mx.array] = []
        draft_probs: List[Optional[mx.array]] = []
        self._round_appended = 0

        if self._seed_token is not None and self._seed_hidden is not None:
            tok = self._seed_token.astype(token_dtype)
            h_prev = self._seed_hidden
            draft_ids.append(tok.reshape(-1))
            draft_probs.append(self._seed_prob)
            self._seed_token = None
            self._seed_hidden = None
            self._seed_prob = None
        else:
            if isinstance(first_token_arr, int):
                tok = mx.array([[first_token_arr]], dtype=token_dtype)
            else:
                tok = first_token_arr.reshape(-1, 1).astype(token_dtype)
            logits_hidden, h_prev = self._forward_tokens(
                tok, hidden, token_dtype
            )
            token, q = self._sample_from_logits(
                self._lm_head_fn(logits_hidden[:, -1:, :]), temp
            )
            draft_ids.append(token.reshape(-1))
            draft_probs.append(q)

        while len(draft_ids) < gamma:
            tok = draft_ids[-1].reshape(-1, 1)
            logits_hidden, h_prev = self._forward_tokens(
                tok, h_prev, token_dtype
            )
            self._round_appended += 1
            token, q = self._sample_from_logits(
                self._lm_head_fn(logits_hidden[:, -1:, :]), temp
            )
            draft_ids.append(token.reshape(-1))
            draft_probs.append(q)

        self.draft_lens.append(gamma)
        return draft_ids, draft_probs

    def draft_block(
        self,
        last_bonus,
        hidden: mx.array,
        cache=None,
        block_size: int = DEFAULT_DRAFT_BLOCK_SIZE,
        sampler=None,
        token_dtype: mx.Dtype = mx.int32,
        greedy: bool = True,
        temp: Optional[float] = None,
    ) -> mx.array:
        if temp is not None:
            greedy = temp <= 0
            sampler = self._temp_sampler(temp)
        if greedy:
            # Use the temp/probs helper shared with exo's non-greedy path.
            draft_ids, _ = self.draft_tokens(
                hidden,
                last_bonus,
                int(block_size) - 1,
                temp=0.0,
                token_dtype=token_dtype,
                greedy=True,
            )
            self._draft_round += 1
            if not draft_ids:
                return mx.zeros((hidden.shape[0], 0), dtype=token_dtype)
            return mx.concatenate([d.reshape(-1, 1) for d in draft_ids], axis=1)
        return super().draft_block(
            last_bonus, hidden, cache, block_size, sampler, token_dtype, greedy
        )

    def accept_verified_tokens(
        self,
        verify_hidden: mx.array,
        draft_tokens: mx.array,
        accepted: int,
        new_tokens: Sequence[int],
        sampler=None,
        token_dtype: mx.Dtype = mx.int32,
        greedy: bool = True,
        temp: Optional[float] = None,
    ) -> None:
        if temp is not None:
            greedy = temp <= 0
            sampler = self._temp_sampler(temp)
        super().accept_verified_tokens(
            verify_hidden,
            draft_tokens,
            accepted,
            new_tokens,
            sampler,
            token_dtype,
            greedy,
        )
        self.accept_lens.append(int(accepted))
        self._seed_prob = None


# Registered name expected by mlx_lm.utils._get_classes.
Model = Qwen4ExpMTPDraftModel


# ---------------------------------------------------------------------------
# Target hidden capture + speculative verification transaction
# ---------------------------------------------------------------------------


class _CapturingMixer:
    def __init__(self, inner, capture: "Qwen4HiddenCapture"):
        self.inner = inner
        self._capture = capture

    def __call__(self, x: mx.array) -> mx.array:
        self._capture._record(x)
        return self.inner(x)

    def __getattr__(self, name: str):
        return getattr(self.inner, name)


class Qwen4HiddenCapture:
    """Capture the target's pre-mixer hyper-connection hidden state.

    The native MTP head consumes the target ``hidden_states`` that feed the
    final ``hyper_connection_mixer`` (shape [B, L, hc_count * hidden_size]).
    Wrapping the mixer records that tensor on every forward without modifying
    the target model's code path or outputs.
    """

    def __init__(self, model, sink: Optional[dict] = None):
        inner = getattr(model, "model", None)
        if inner is None or not hasattr(inner, "hyper_connection_mixer"):
            raise ValueError(
                "Qwen4 hidden capture requires a model with "
                "model.hyper_connection_mixer"
            )
        self._inner = inner
        self._original = inner.hyper_connection_mixer
        self._sink = sink
        self._wrapper = _CapturingMixer(self._original, self)
        self._installed = False
        self.last: Optional[mx.array] = None

    def _record(self, x: mx.array) -> None:
        self.last = x
        if self._sink is not None:
            self._sink["pre_norm"] = x
            if x.ndim >= 2 and x.shape[1] > 1:
                self._sink["prompt_pre_norm"] = x

    @property
    def installed(self) -> bool:
        return self._installed

    def install(self) -> "Qwen4HiddenCapture":
        if not self._installed:
            self._inner.hyper_connection_mixer = self._wrapper
            self._installed = True
        return self

    def restore(self) -> None:
        if self._installed:
            self._inner.hyper_connection_mixer = self._original
            self._installed = False

    def __enter__(self) -> "Qwen4HiddenCapture":
        return self.install()

    def __exit__(self, *_exc) -> None:
        self.restore()


def forward_with_hidden(
    model,
    tokens: mx.array,
    cache,
    capture: Optional[Qwen4HiddenCapture] = None,
):
    """Run the target and return ``(logits, pre_mixer_hidden)``."""
    if capture is None:
        capture = Qwen4HiddenCapture(model)
        capture.install()
        try:
            logits = model(tokens, cache=cache)
            return logits, capture.last
        finally:
            capture.restore()
    logits = model(tokens, cache=cache)
    return logits, capture.last


def load_qwen4_mtp_drafter(path, target_model=None, strict: bool = True):
    """Load an extracted Qwen4 MTP drafter directory with ``mlx_lm``."""
    from pathlib import Path

    from ..utils import load_model

    drafter, config = load_model(Path(path), strict=strict)
    if not isinstance(drafter, Qwen4ExpMTPDraftModel):
        raise ValueError(
            f"{path} loaded as {type(drafter).__name__}, expected the Qwen4 MTP "
            "drafter (model_type qwen4_exp_mtp)."
        )
    if target_model is not None:
        drafter.validate_target_compatibility(target_model)
        drafter.bind(target_model)
    return drafter, config


def speculative_generate_greedy(
    model,
    drafter: Qwen4ExpMTPDraftModel,
    prompt,
    max_tokens: int,
    gamma: int = DEFAULT_DRAFT_BLOCK_SIZE - 1,
    eos_token_id: Optional[int] = None,
) -> Tuple[List[int], Dict[str, Any]]:
    """Greedy speculative decode with the Qwen4 MTP drafter.

    Follows the mlx_vlm MTP driver flow (``_mtp_rounds``): prefill the drafter
    from target hidden states, draft a block, run the target verifier without
    materialising logits, accept in one host sync, advance the drafter, then
    commit the cache transaction.  Used by the tiny-model tests.
    """
    if isinstance(prompt, (list, tuple)):
        prompt = mx.array([list(prompt)], dtype=mx.int32)
    elif prompt.ndim == 1:
        prompt = prompt[None, :]
    gamma = int(gamma)
    if gamma <= 0:
        raise ValueError("gamma must be >= 1")
    lm = getattr(model, "language_model", model)
    drafter.reset(model)
    capture = Qwen4HiddenCapture(model)
    capture.install()
    cache = model.make_cache()
    stats: Dict[str, Any] = {
        "rounds": 0,
        "proposed": 0,
        "accepted": 0,
        "tokens_per_round": [],
    }
    try:
        logits, hidden = forward_with_hidden(model, prompt, cache, capture)
        mx.eval(logits, hidden)
        y = int(mx.argmax(logits[:, -1, :], axis=-1).item())
        drafter.prefill_from_target_hidden(prompt, hidden, y, greedy=True)
        out: List[int] = []
        if eos_token_id is not None and y == eos_token_id:
            return out, stats
        out.append(y)

        while len(out) < max_tokens:
            remaining = max_tokens - len(out)
            use_gamma = min(gamma, max(1, remaining))
            block_size = use_gamma + 1
            draft_tensor = drafter.draft_block(
                y,
                hidden[:, -1:, :],
                None,
                block_size,
                None,
                mx.int32,
                greedy=True,
            )
            verify_input = mx.concatenate(
                [mx.array([[y]], dtype=mx.int32), draft_tensor], axis=1
            )
            verify_hidden, _, tx = lm.speculative_verify_hidden(verify_input, cache)
            target_tokens = lm.speculative_argmax_from_hidden(verify_hidden)
            mx.async_eval(target_tokens, verify_hidden)
            draft_list = [int(v) for v in draft_tensor.reshape(-1).tolist()]
            target_list = [int(v) for v in target_tokens.reshape(-1).tolist()]
            accepted = 0
            for i in range(use_gamma):
                if target_list[i] == draft_list[i]:
                    accepted += 1
                else:
                    break
            bonus = target_list[accepted]
            new_tokens = draft_list[:accepted] + [bonus]
            drafter.accept_verified_tokens(
                verify_hidden,
                draft_tensor,
                accepted,
                new_tokens,
                None,
                mx.int32,
                greedy=True,
            )
            commit_speculative_round(lm, cache, tx, accepted, block_size)
            stats["rounds"] += 1
            stats["proposed"] += use_gamma
            stats["accepted"] += accepted
            stats["tokens_per_round"].append(accepted + 1)
            for token in new_tokens:
                if len(out) >= max_tokens:
                    break
                if eos_token_id is not None and token == eos_token_id:
                    return out, stats
                out.append(token)
            y = bonus
            hidden = verify_hidden[:, accepted : accepted + 1, :]
        return out, stats
    finally:
        capture.restore()
