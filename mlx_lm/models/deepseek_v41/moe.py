# Vendored from PipeNetwork/deepseek-v41-mlx (Apache-2.0), upstream a9567ae plus the
# node-local MTP/DSpark port edits (exo docs phase 3). See README.md here.
"""V4.1 MoE: sqrt-softplus scored routing over 384 experts, top-6, one shared expert.

Hash routing is gone (a V4 feature); every MoE layer scores. What remains
non-standard:

* ``sqrt(softplus(x))`` scoring;
* **the selection bias does not reach the routing weights** — scores are read
  before the bias is added; the bias only reorders the top-k. The checkpoint
  carries a second bias, ``gate.bias_vl``, selected for tokens inside image
  spans (training's ``noaux_tc_for_vl``). Rows flagged by ``image_mask``
  select experts with ``bias_vl``; every other row (all of text, decode and
  the draft head) uses ``gate.bias``;
* top-k weights are normalized by ``sum + 1e-20`` (not ``norm_eps``) and scaled
  by ``routed_scaling_factor`` 1.5;
* clamped SwiGLU (limit 10): ``up`` clamped two-sided, ``gate`` upper-only.

Routing weights are applied after ``down_proj`` instead of before (one scalar per
token — linear, so identical), which lets the batched SwitchGLU gather-matmul
replace the reference's per-expert Python loop.
"""

from __future__ import annotations

import contextlib
import logging
import os

import mlx.core as mx

from . import collective as _coll
from . import donation_probe as _donation
from . import moe_combine as _combine
from . import subprof as _sp
import mlx.nn as nn
from mlx_lm.models.switch_layers import SwitchGLU

from .config import ModelArgs
from ...profiler import span

logger = logging.getLogger(__name__)
#: DSV41_GATE_W32=0 keeps the router matrix F16 and casts it on every call (the old behaviour).
_GATE_W32 = os.environ.get("DSV41_GATE_W32", "1") == "1"

#: MoE tail collective payload dtype. The routed-expert partial is computed in
#: fp32 (the top-k combine is a weighted sum over fp32 gate weights) and shipped
#: to the peer rank as fp32: [1, 2048, 5120] x 4 B = 41.94 MB per call, 40 calls
#: per 2048-row chunk. bf16 halves the wire payload; the cost is an fp32 -> bf16
#: rounding of each rank's partial BEFORE the cross-rank sum (~2^-8 relative),
#: i.e. a real numerics change. PROMOTED DEFAULT-ON 2026-10-07: A/B fresh median
#: 274.0 vs 265.8 (merge-only) = +3.1%; +4.1% vs next9 263.3 -- the largest
#: single lever found on the shallow floor; live quality battery PASSED on the
#: bf16 arm (2026-10-07, recorded in PERFORMANCE_HISTORY). The v4 model has the
#: same downcast; v41's combine_argmax token-id path is NOT affected (only the
#: weighted-sum partial, never an argmax, is rounded). =0 restores exact fp32.
_MOE_ALLSUM_BF16 = os.environ.get("DSV41_MOE_ALLSUM_BF16", "1") == "1"
#: DSV41_MOE_ALLSUM_SPLIT=P (default 1 = off): with the sharded shared expert a PREFILL FFN tail (>= DSV41_MOE_ALLSUM_SPLIT_MIN_ROWS rows) adds the shared expert and all-sums in P row chunks, so the CPU-stream collective
#: of chunk i overlaps the GPU's shared-expert GEMMs of chunk i+1 (only the last chunk's 1/P of the payload is exposed). Rows are independent in the GEMMs and in the element-wise sum: bit-identical.
_MOE_ALLSUM_SPLIT = int(os.environ.get("DSV41_MOE_ALLSUM_SPLIT", "1") or 1)
_MOE_ALLSUM_SPLIT_MIN_ROWS = int(os.environ.get("DSV41_MOE_ALLSUM_SPLIT_MIN_ROWS", "512") or 512)
#: DSV41_MOE_COMBINE_KERNEL=1 (default OFF): the top-k combine of a PREFILL tail (>= 128 rows) runs in one kernel (``moe_combine``: reads the 16-bit expert outputs once) instead of the
#: cast / multiply / sum chain over [rows, k, dim] fp32 intermediates. Same per-element arithmetic in the same order (verified bit-identical by depth/moe_combine_bench.py).
_MOE_COMBINE_KERNEL = os.environ.get("DSV41_MOE_COMBINE_KERNEL", "0") == "1"
logger.info("[DSV41] moe.all_sum payload: %s",
            "bf16 (halved)" if _MOE_ALLSUM_BF16 else "fp32 (exact)")


# ---------------------------------------------------------------------------
# Verify-row routing control and routing telemetry (default OFF, both).
#
# DSV41_ROUTE_LOG=1   record (layer, expert ids, weights) of every body-MoE call of <= 16 rows
#                     (decode / verify) for the engine's routing statistics. The arrays are the
#                     gate's own lazy outputs: reading them after the round's eval costs a host copy,
#                     no extra GPU work and no sync inside the forward.
# DSV41_VERIFY_CUT    a RoutePolicy spec (see RoutePolicy.parse) applied only inside ``route_scope``,
#                     which the engine enters around the speculative VERIFY forward. Prefill, the
#                     DSpark draft head (its own gate) and every forward outside the scope keep the
#                     full top-k routing. The engine reads this env and passes the parsed policy to
#                     ``route_scope``; this module never enters a scope by itself.
# ---------------------------------------------------------------------------
_ROUTE_LOG_ON = os.environ.get("DSV41_ROUTE_LOG", "0") == "1"
_ROUTE_LOG: list = []
_ROUTE_LOG_MAX_ROWS = 16


def route_log_enabled() -> bool:
    return _ROUTE_LOG_ON


def route_log_drain() -> list:
    """Return and clear the recorded ``(layer_id, indices [T, k], weights [T, k])`` calls."""
    out = list(_ROUTE_LOG)
    _ROUTE_LOG.clear()
    return out


class RoutePolicy:
    """Which of the gate's top-k experts each ROW of a forward keeps.

    spec grammar -- comma separated tokens::

        k=4                 every row keeps its 4 heaviest experts (uniform -> the expert call
                            really gets [rows, 4] slots, the saving is real)
        rows=6/4/3/3        row i keeps ``rows[min(i, len-1)]`` experts (a taper); non-uniform ->
                            MASK mode: dropped slots keep their ids but get weight 0 (numerically
                            identical to dropping them, no compute saved -- diagnostics)
        norenorm            keep the original sum-over-all-k normalisation (the dropped weight mass
                            is lost) instead of renormalising over the kept experts
        bias                rank the experts by the gate's biased score instead of by weight
        mask                force MASK mode for a uniform k (shadow / equivalence checks)
        nocut=0-3/38-39     layers that keep their full routing (layer ids, ranges with ``-``)
        abl=experts/shared  PROFILING ONLY: remove components from the forward so its wall time shows what each costs in situ (outputs are garbage). Names:
                            experts (routed experts -> zeros), shared (shared expert), moe_allsum, attn_allsum, sdpa (sparse attention core), indexer (top-k selection),
                            oproj (attention output projections). Both TP ranks must run the same ablation.
        abl=dup_experts/dup_shared/dup_moe_allsum/dup_attn_allsum/dup_sdpa/dup_oproj/dup_indexer/dup_qkv/dup_kvwin/dup_hc/dup_gate/dup_engram/dup_head
                            PROFILING ONLY, numerically IDENTICAL: the component is executed a second time and its result folded in with weight 0.0, so the forward wall time
                            grows by that component's marginal cost with the SAME routing (the removal ablations above change the hidden states and with them the routing).

    ``id`` is the canonical spec (also the warm-up key of the forward).
    """

    __slots__ = ("rows", "renorm", "by_bias", "force_mask", "nocut", "ablate", "id")

    def __init__(self, rows, renorm=True, by_bias=False, force_mask=False, nocut=(), ablate=()):
        self.rows = tuple(int(r) for r in rows)
        self.renorm = bool(renorm)
        self.by_bias = bool(by_bias)
        self.force_mask = bool(force_mask)
        self.nocut = frozenset(int(i) for i in nocut)
        self.ablate = frozenset(str(a) for a in ablate)
        parts = (["rows=" + "/".join(str(r) for r in self.rows)] if len(set(self.rows)) > 1 or len(self.rows) > 1
                 else [f"k={self.rows[0]}"])
        if not self.renorm:
            parts.append("norenorm")
        if self.by_bias:
            parts.append("bias")
        if self.force_mask:
            parts.append("mask")
        if self.nocut:
            parts.append("nocut=" + "/".join(str(i) for i in sorted(self.nocut)))
        if self.ablate:
            parts.append("abl=" + "/".join(sorted(self.ablate)))
        self.id = ",".join(parts)

    @staticmethod
    def parse(spec: str) -> "RoutePolicy":
        rows, renorm, by_bias, force_mask, nocut, ablate = None, True, False, False, [], []
        for tok in (t.strip() for t in spec.split(",")):
            if not tok:
                continue
            if tok.startswith("k="):
                rows = [int(tok[2:])]
            elif tok.startswith("rows="):
                rows = [int(x) for x in tok[5:].split("/")]
            elif tok == "norenorm":
                renorm = False
            elif tok == "bias":
                by_bias = True
            elif tok == "mask":
                force_mask = True
            elif tok.startswith("abl="):
                ablate.extend(a for a in tok[4:].split("/") if a)
            elif tok.startswith("nocut="):
                for r in tok[6:].split("/"):
                    lo, _, hi = r.partition("-")
                    nocut.extend(range(int(lo), int(hi or lo) + 1))
            else:
                raise ValueError(f"RoutePolicy: unknown token {tok!r} in {spec!r}")
        if not rows or min(rows) < 1:
            raise ValueError(f"RoutePolicy: no usable k in {spec!r}")
        return RoutePolicy(rows, renorm, by_bias, force_mask, nocut, ablate)

    def applies(self, layer_id: int, topk: int) -> bool:
        return layer_id not in self.nocut and min(self.rows) < topk

    def uniform(self) -> bool:
        return len(set(self.rows)) == 1 and not self.force_mask

    def row_k(self, n_rows: int, topk: int) -> list:
        return [min(self.rows[min(i, len(self.rows) - 1)], topk) for i in range(n_rows)]


_ACTIVE_POLICY: "RoutePolicy | None" = None


@contextlib.contextmanager
def route_scope(policy: "RoutePolicy | None"):
    """Apply ``policy`` to every body-MoE call made inside the block (None = no-op)."""
    global _ACTIVE_POLICY
    prev = _ACTIVE_POLICY
    _ACTIVE_POLICY = policy
    try:
        yield
    finally:
        _ACTIVE_POLICY = prev


def policy_key():
    """Identity of the active policy, for the forward's warm-up key (None when off)."""
    return None if _ACTIVE_POLICY is None else _ACTIVE_POLICY.id


def _all_sum_tail(y: mx.array, group: mx.distributed.Group | None) -> mx.array:
    """The MoE tail collective, payload dtype per the ``DSV41_MOE_ALLSUM_BF16``
    gate. The bf16 arm rounds each rank's fp32 partial before the sum and
    upcasts the result back to fp32 (exact); the shared-expert add and the
    final cast to ``x.dtype`` are unchanged either way."""
    if _MOE_ALLSUM_BF16:
        return _coll.all_sum(y.astype(mx.bfloat16), group=group).astype(mx.float32)
    return _coll.all_sum(y, group=group)


def _rows_pipelined_tail(y: mx.array, xf: mx.array, shared, group, parts: int) -> mx.array:
    """``_all_sum_tail(y + shared(xf))`` in ``parts`` contiguous row chunks (y [rows, dim] fp32, xf [rows, dim]), concatenated back."""
    n = int(y.shape[0])
    bounds = [(i * n) // parts for i in range(parts + 1)]
    outs = [_all_sum_tail(y[a:b] + shared(xf[a:b]).astype(mx.float32), group) for a, b in zip(bounds, bounds[1:]) if b > a]
    return outs[0] if len(outs) == 1 else mx.concatenate(outs, axis=0)


class ClampedSwiGLU(nn.Module):
    """Called by SwitchGLU as activation(x_up, x_gate)."""

    def __init__(self, limit: float = 0.0):
        super().__init__()
        self.limit = limit

    def __call__(self, x, gate):
        # MLX's gather_qmm drops to a ~10x slower path when the activation dtype
        # does not match the quantized weight's scales dtype. `x` here is the
        # output of up_proj, so its dtype is the dtype the MoE linears expect --
        # do the activation math in fp32 (unchanged accuracy) but hand the
        # result back in that dtype so down_proj stays on the fast path.
        out_dtype = x.dtype
        x = x.astype(mx.float32)
        gate = gate.astype(mx.float32)
        if self.limit > 0:
            x = mx.clip(x, -self.limit, self.limit)
            gate = mx.minimum(gate, self.limit)
        return (nn.silu(gate) * x).astype(out_dtype)


_GATE_COMPILE = os.environ.get("DSV41_GATE_COMPILE", "0") == "1"


def _gate_scores(logits, temp, bias):
    s = mx.sqrt(nn.softplus(logits / temp))
    return s, -(s + bias)


_gate_scores_c = mx.compile(_gate_scores)
_GATE_SEEN = [False]


class Gate(nn.Module):
    def __init__(self, args: ModelArgs, n_experts: int | None = None,
                 topk: int | None = None):
        # The DSpark draft MoE is 128 experts / top-3 while the body is
        # 384 / top-6, so the sizes must be overridable.
        super().__init__()
        n_experts = n_experts or args.n_routed_experts
        self.topk = topk or args.n_activated_experts
        self.score_func = args.score_func
        self.gate_temp = args.gate_temp
        self.norm_topk_prob = args.norm_topk_prob
        self.route_scale = args.route_scale
        self.weight = mx.zeros((n_experts, args.dim))
        self.bias = mx.zeros((n_experts,), dtype=mx.float32)
        self.bias_vl = mx.zeros((n_experts,), dtype=mx.float32)

    def _weight32(self) -> mx.array:
        """The router matrix in fp32, converted ONCE. The release stores it as F16 and the forward used to run ``weight.astype(float32)`` on every call: a 3.9 MB read + 7.9 MB write
        + the matmul's 7.9 MB re-read per layer per forward (~0.8 GB, ~2 ms at 491K decode). The fp32 values are identical, so the scores are bit-identical; the F16 original is freed once
        this first graph is evaluated (+4 MB per layer net)."""
        w = self.weight
        if w.dtype != mx.float32 and _GATE_W32:
            w = w.astype(mx.float32)
            self.weight = w
        return w if w.dtype == mx.float32 else w.astype(mx.float32)

    def __call__(self, x: mx.array, image_mask: mx.array | None = None,
                 policy: "RoutePolicy | None" = None, layer_id: int = -1):
        """x [tokens, dim]; image_mask [tokens] bool, True inside image spans
        (selects ``bias_vl``, reference ``Gate.forward``). ``policy`` (body gate only,
        see ``RoutePolicy``) reduces the experts each row keeps."""
        if _GATE_COMPILE and self.score_func not in ("softmax", "sigmoid") and image_mask is None:
            # DSV41_GATE_COMPILE=1 (default OFF, bit-exact): divide -> softplus -> sqrt -> + bias -> negate is five dependent elementwise launches on every MoE layer's critical path, right before the top-k;
            # ONE compiled kernel returns both the scores and the negated biased scores (the same ops in the same order, so the same bits; tests/test_dsv41_gate_compile.py).
            if not _GATE_SEEN[0]:                    # engagement proof for a lane arm: printed once per process, the first time the compiled router really runs
                _GATE_SEEN[0] = True
                import sys
                print("[DSV41] router gate compile ACTIVE (DSV41_GATE_COMPILE=1): score -> bias -> negate in one kernel", file=sys.stderr, flush=True)
            scores, neg_biased = _gate_scores_c(x.astype(mx.float32) @ self._weight32().T, self.gate_temp, self.bias)
            indices = mx.argpartition(neg_biased, self.topk - 1, axis=-1)[..., :self.topk]
            weights = mx.take_along_axis(scores, indices, axis=-1)
            if policy is not None and policy.applies(layer_id, self.topk) and self.norm_topk_prob and self.topk > 1:
                return self._cut(policy, weights, indices, scores + self.bias)
            if self.norm_topk_prob and self.topk > 1:
                weights = weights / (mx.sum(weights, axis=-1, keepdims=True) + 1e-20)
            weights = weights * self.route_scale
            return weights, indices
        scores = (x.astype(mx.float32) @ self._weight32().T) / self.gate_temp
        if self.score_func == "softmax":
            scores = mx.softmax(scores, axis=-1)
        elif self.score_func == "sigmoid":
            scores = mx.sigmoid(scores)
        else:  # sqrtsoftplus
            scores = mx.sqrt(nn.softplus(scores))

        # the bias picks experts but does not scale them
        bias = self.bias
        if image_mask is not None:
            bias = mx.where(image_mask[:, None], self.bias_vl, bias)
        biased = scores + bias
        indices = mx.argpartition(-biased, self.topk - 1, axis=-1)[..., :self.topk]
        weights = mx.take_along_axis(scores, indices, axis=-1)
        if policy is not None and policy.applies(layer_id, self.topk) and self.norm_topk_prob and self.topk > 1:
            return self._cut(policy, weights, indices, biased)
        if self.norm_topk_prob and self.topk > 1:
            weights = weights / (mx.sum(weights, axis=-1, keepdims=True) + 1e-20)
        weights = weights * self.route_scale
        return weights, indices

    def _cut(self, policy: "RoutePolicy", raw: mx.array, indices: mx.array, biased: mx.array):
        """Reduced routing. ``raw`` [T, topk] are the selected experts' unnormalised scores.

        The ranking key is the weight (the expert's actual contribution) unless ``policy.by_bias``.
        Uniform k: select columns (the expert call really gets [T, k] slots). Otherwise MASK mode:
        same [T, topk] slots, dropped ones get weight 0 -- bit-for-bit what dropping them
        computes (a zero-weight partial adds exactly 0), without the saving."""
        T = int(raw.shape[0])
        total = mx.sum(raw, axis=-1, keepdims=True)
        key = mx.take_along_axis(biased, indices, axis=-1) if policy.by_bias else raw
        if policy.uniform():
            k = min(policy.rows[0], self.topk)
            order = mx.argpartition(-key, k - 1, axis=-1)[..., :k]
            idx_k = mx.take_along_axis(indices, order, axis=-1)
            raw_k = mx.take_along_axis(raw, order, axis=-1)
            denom = mx.sum(raw_k, axis=-1, keepdims=True) if policy.renorm else total
            return raw_k / (denom + 1e-20) * self.route_scale, idx_k
        rank = mx.argsort(mx.argsort(-key, axis=-1), axis=-1)               # 0 = heaviest
        row_k = mx.array(policy.row_k(T, self.topk), dtype=rank.dtype)[:, None]
        keep = rank < row_k
        kept = mx.where(keep, raw, 0.0)
        denom = mx.sum(kept, axis=-1, keepdims=True) if policy.renorm else total
        return kept / (denom + 1e-20) * self.route_scale, indices


class SharedExpert(nn.Module):
    def __init__(self, dim: int, inter_dim: int, limit: float = 0.0):
        super().__init__()
        self.w1 = nn.Linear(dim, inter_dim, bias=False)
        self.w2 = nn.Linear(inter_dim, dim, bias=False)
        self.w3 = nn.Linear(dim, inter_dim, bias=False)
        self.limit = limit

    def __call__(self, x: mx.array) -> mx.array:
        dtype = x.dtype
        gate = self.w1(x).astype(mx.float32)
        up = self.w3(x).astype(mx.float32)
        if self.limit > 0:
            up = mx.clip(up, -self.limit, self.limit)
            gate = mx.minimum(gate, self.limit)
        h = nn.silu(gate) * up
        return self.w2(h.astype(dtype))


class MoE(nn.Module):
    def __init__(self, args: ModelArgs):
        super().__init__()
        self.dim = args.dim
        self.gate = Gate(args)
        self.experts = SwitchGLU(args.dim, args.moe_inter_dim, args.n_routed_experts,
                                 activation=ClampedSwiGLU(args.swiglu_limit), bias=False)
        self.shared_experts = SharedExpert(args.dim, args.moe_inter_dim, args.swiglu_limit)
        # Tensor-parallel group. Set when the routed experts hold one rank's
        # intermediate-width slice; the shared expert stays replicated.
        self.group = None
        self.shared_sharded = False
        self.layer_id = -1            # set by Block (the routing policy / telemetry are per layer)

    def __call__(self, x: mx.array, image_mask: mx.array | None = None) -> mx.array:
        shape = x.shape
        xf = x.reshape(-1, self.dim)
        with span("moe.gate"):
            weights, indices = self.gate(
                xf, None if image_mask is None else image_mask.reshape(-1),
                _ACTIVE_POLICY if xf.shape[0] <= _ROUTE_LOG_MAX_ROWS else None, self.layer_id)
        if _ACTIVE_POLICY is not None and "dup_gate" in _ACTIVE_POLICY.ablate and xf.shape[0] <= _ROUTE_LOG_MAX_ROWS:       # PROFILING ONLY
            w2, i2 = self.gate(xf, None if image_mask is None else image_mask.reshape(-1), None, self.layer_id)
            weights = weights + 0.0 * w2
            indices = indices + 0 * i2
        _sp.fence(self.layer_id, "gate", xf.shape[0], weights, indices)
        _bis = _donation.LAYERS and xf.shape[0] <= 16          # DIAGNOSTIC (DSV41_DONATION_PROBE=layers): forced eval between FFN stages
        if _bis:
            _donation.seg("n=%d L%d f1 gate" % (xf.shape[0], self.layer_id), weights, indices)
        if _ROUTE_LOG_ON and xf.shape[0] <= _ROUTE_LOG_MAX_ROWS:
            _ROUTE_LOG.append((self.layer_id, indices, weights))
        abl = _ACTIVE_POLICY.ablate if (_ACTIVE_POLICY is not None and _ACTIVE_POLICY.ablate and xf.shape[0] <= _ROUTE_LOG_MAX_ROWS) else frozenset()
        with span("moe.switch_mlp"):
            if "experts" in abl:
                y = mx.zeros((xf.shape[0], indices.shape[-1], self.dim), dtype=mx.float16)
            else:
                y = self.experts(xf, indices)                    # [tokens, topk, dim]
                if "dup_experts" in abl:
                    y = y + 0.0 * self.experts(xf, indices)
        _sp.fence(self.layer_id, "experts", xf.shape[0], y)
        # Attribution spans only (zero wall cost): the tail below was previously
        # charged to the enclosing block span because its work drains at the
        # block's exit eval. Naming it here is what makes the per-op share
        # legible in the sync-span profile (design note: the 2026-10-06 MoE
        # re-span -- v4 kept these spans, v41 dropped them).
        if _bis:
            _donation.seg("n=%d L%d f2 experts" % (xf.shape[0], self.layer_id), y)
        with span("moe.post_combine"):
            if _MOE_COMBINE_KERNEL and xf.shape[0] >= 128 and _combine.supported(y, weights):
                y = _combine.combine(y, weights)
            else:
                y = mx.sum(y.astype(mx.float32) * weights[..., None], axis=-2)
        _sp.fence(self.layer_id, "t.comb", xf.shape[0], y)       # split2 profile only: the top-k combine
        if _bis:
            _donation.seg("n=%d L%d f3 combine" % (xf.shape[0], self.layer_id), y)
        # Order preserved exactly from the pre-span version: the sharded case
        # adds the shared expert BEFORE the collective; the replicated case
        # collects first, then adds. (Do not "simplify" this -- it is the
        # correctness-neutral attribution pass, and the operand order of the
        # add vs collective is load-bearing.)
        def _shared():
            sh = self.shared_experts(xf).astype(mx.float32)
            if "dup_shared" in abl:
                sh = sh + 0.0 * self.shared_experts(xf).astype(mx.float32)
            if _bis:
                _donation.seg("n=%d L%d f4 shared" % (xf.shape[0], self.layer_id), sh)
            return sh

        def _allsum(v):
            r = _all_sum_tail(v, self.group)
            if "dup_moe_allsum" in abl:
                r = r + 0.0 * _all_sum_tail(v, self.group)
            if _bis:
                _donation.seg("n=%d L%d f5 allsum" % (xf.shape[0], self.layer_id), r)
            return r

        if (self.group is not None and self.shared_sharded and not abl and not _bis and _MOE_ALLSUM_SPLIT > 1
                and xf.shape[0] >= _MOE_ALLSUM_SPLIT_MIN_ROWS):
            with span("moe.all_sum"):
                y = _rows_pipelined_tail(y, xf, self.shared_experts, self.group, _MOE_ALLSUM_SPLIT)
        elif self.group is not None and self.shared_sharded:
            if "shared" not in abl:
                with span("moe.shared_experts"):
                    y = y + _shared()
            _sp.fence(self.layer_id, "t.sh", xf.shape[0], y)       # split2 profile only: combine + shared expert (sharded)
            if "moe_allsum" not in abl:
                with span("moe.all_sum"):
                    y = _allsum(y)
        elif self.group is not None:
            if "moe_allsum" not in abl:
                with span("moe.all_sum"):
                    y = _allsum(y)
            if "shared" not in abl:
                with span("moe.shared_experts"):
                    y = y + _shared()
        else:
            if "shared" not in abl:
                with span("moe.shared_experts"):
                    y = y + _shared()
        _sp.fence(self.layer_id, "tail", xf.shape[0], y)
        return y.reshape(shape).astype(x.dtype)