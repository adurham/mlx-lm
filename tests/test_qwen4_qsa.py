# Copyright © 2026 Apple Inc.

"""Qwen4 sparse attention against its definition, and its caches against single runs."""

import copy

import mlx.core as mx
import numpy as np
import pytest
from mlx.utils import tree_map

from mlx_lm.generate import BatchGenerator, _merge_caches
from mlx_lm.models import qwen4_qsa as qsa
from mlx_lm.models.qwen4_moe import (
    BatchQSAKVCache,
    Model,
    ModelArgs,
    QSAKVCache,
    QSAQuantizedKVCache,
    Qwen4Attention,
)

RATIO, TOPK = 4, 3
CONFIG = dict(
    model_type="qwen4_moe",
    hidden_size=64,
    num_hidden_layers=4,
    num_attention_heads=4,
    num_key_value_heads=2,
    head_dim=64,
    linear_num_value_heads=4,
    linear_num_key_heads=2,
    linear_key_head_dim=32,
    linear_value_head_dim=32,
    num_experts=4,
    num_experts_per_tok=2,
    shared_expert_intermediate_size=16,
    moe_intermediate_size=16,
    vocab_size=64,
    hc_lowrank=8,
    full_attention_interval=2,
    ple_layer_ids=[1],
    ple_embed_dim=32,
    heads_per_ngram=2,
    ngram_vocab_size_base=64,
    make_ngram_vocab_size_divisible_by=16,
    split_ngram_parts=4,
    indexer_n_heads=4,
    indexer_head_dim=32,
    indexer_budget=RATIO * TOPK,
    indexer_compress_ratio=RATIO,
    eos_token_id=5,
    rope_parameters={
        "type": "default",
        "mrope_section": [3, 3, 2],
        "rope_theta": 10000,
        "partial_rotary_factor": 0.25,
    },
)
# On Metal, bfloat16 takes the kernels and float32 the plain ops.
DTYPES = [mx.float32, mx.bfloat16]


def _cast(module, dtype):
    module.update(
        tree_map(
            lambda p: p.astype(dtype) if mx.issubdtype(p.dtype, mx.floating) else p,
            module.parameters(),
        )
    )
    module.eval()
    mx.eval(module.parameters())
    return module


def _attention(dtype=mx.float32, seed=0, **overrides):
    mx.random.seed(seed)
    return _cast(Qwen4Attention(ModelArgs(**{**CONFIG, **overrides})), dtype)


def _model(dtype=mx.float32, seed=0):
    mx.random.seed(seed)
    return _cast(Model(ModelArgs(**CONFIG)), dtype)


def _hidden(length, dtype=mx.float32, batch=1, seed=7):
    return mx.random.normal((batch, length, 64), key=mx.random.key(seed)).astype(dtype)


def _np(x):
    return np.array(x.astype(mx.float32))


def _close(a, b, dtype=mx.float32):
    a, b = _np(a), _np(b)
    assert a.shape == b.shape
    limit = (3e-5 if dtype == mx.float32 else 2e-2) * max(1.0, np.abs(b).max())
    assert np.abs(a - b).max() < limit


def _definition(attn, x):
    """QSA as it is defined: one query at a time, from the full input, without a cache."""
    _, n, _ = x.shape
    heads, kv_heads = attn.num_attention_heads, attn.num_key_value_heads
    index, rope = attn.indexer, attn.rotary_emb
    ratio, topk = index.compress_ratio, index.block_topk

    q, gate = mx.split(attn.q_proj(x).reshape(1, n, heads, -1), 2, axis=-1)
    q = rope.rotate(attn.q_norm(q).transpose(0, 2, 1, 3), 0)
    k = attn.k_norm(attn.k_proj(x).reshape(1, n, kv_heads, -1))
    k = rope.rotate(k.transpose(0, 2, 1, 3), 0)
    v = attn.v_proj(x).reshape(1, n, kv_heads, -1).transpose(0, 2, 1, 3)
    index_q, raw = index.project(x)
    index_q = rope.rotate(index_q, 0)
    blocks = n // ratio
    pooled = raw[:, : blocks * ratio].reshape(1, blocks, ratio, index.head_dim)
    pooled = pooled.astype(mx.float32)
    pooled = index.k_layernorm(pooled.mean(axis=2).astype(raw.dtype))
    pooled = rope.rotate(pooled[:, None], 0, step=ratio)[:, 0]
    q, k, v, index_q, pooled = (_np(a)[0] for a in (q, k, v, index_q, pooled))

    out = np.zeros((n, heads, attn.head_dim), np.float32)
    for t in range(n):
        complete = (t + 1) // ratio
        rows = np.arange(t + 1)
        if complete > topk:
            scores = np.maximum(index_q[:, t] @ pooled[:complete].T, 0).sum(axis=0)
            order = np.argsort(-scores)
            assert (
                scores[order[topk - 1]] > scores[order[topk]]
            ), "a tie: change the seed"
            picked = [np.arange(b * ratio, (b + 1) * ratio) for b in order[:topk]]
            rows = np.concatenate([*picked, np.arange(complete * ratio, t + 1)])
        for h in range(heads):
            kv = h * kv_heads // heads
            w = (k[kv][rows] @ q[h, t]).astype(np.float64) * attn.scale
            w = np.exp(w - w.max())
            out[t, h] = (w / w.sum()) @ v[kv][rows]
    out = mx.array(out.reshape(1, n, -1)).astype(x.dtype)
    return attn.o_proj(out * mx.sigmoid(gate.reshape(1, n, -1)))


def _run(attn, x, chunks, cache=None):
    """The outputs for `x`, read in chunks of these sizes, and the cache."""
    cache = QSAKVCache() if cache is None else cache
    outs, at = [], 0
    for size in chunks:
        part = x[:, at : at + size]
        mask = None if part.shape[1] == 1 else "causal"
        outs.append(attn(part, mask=mask, cache=cache))
        mx.eval(outs[-1])
        at += size
    assert at == x.shape[1]
    return mx.concatenate(outs, axis=1), cache


# Selection and attention


@pytest.mark.parametrize("dtype", DTYPES)
@pytest.mark.parametrize("length", [1, 11, 12, 13, 15, 16, 17, 19, 20, 33, 90])
def test_all_ways_to_read_a_prompt_match_the_definition(length, dtype):
    attn = _attention(dtype)
    x = _hidden(length, dtype, seed=3)
    want = _definition(attn, x)
    _close(_run(attn, x, [length])[0], want, dtype)
    _close(_run(attn, x, [1] * length)[0], want, dtype)
    for size in (2, 3, 7, 18):
        full, rest = divmod(length, size)
        chunks = [size] * full + [rest] * bool(rest)
        _close(_run(attn, x, chunks)[0], want, dtype)
    if length > 14:
        _close(_run(attn, x, [length - 14, *[1] * 14])[0], want, dtype)


@pytest.mark.parametrize("dtype", DTYPES)
def test_many_blocks_are_scored_in_parts(dtype, monkeypatch):
    attn = _attention(dtype)
    x = _hidden(150, dtype)
    want = _definition(attn, x)
    monkeypatch.setattr(qsa, "_BLOCKS_AT_A_TIME", 5)
    _close(_run(attn, x, [150])[0], want, dtype)
    _close(_run(attn, x, [50, 100])[0], want, dtype)


@pytest.mark.parametrize("dtype", DTYPES)
def test_block_scores(dtype):
    queries = mx.random.normal((2, 4, 3, 32), key=mx.random.key(0)).astype(dtype)
    keys = mx.random.normal((2, 40, 32), key=mx.random.key(1)).astype(dtype)
    want = np.einsum("bhld,bkd->bhlk", _np(queries), _np(keys)[:, :37])
    got = _np(qsa.block_scores(queries, keys, 37))
    assert np.abs(got - np.maximum(want, 0).sum(axis=1)).max() < 1e-4


def test_explicit_text_positions_and_masks_change_nothing():
    attn = _attention()
    x = _hidden(40)
    want = _run(attn, x, [40])[0]
    ids = mx.arange(40, dtype=mx.int32)[None]
    for positions in (ids, mx.broadcast_to(ids[None], (3, 1, 40))):
        cache = QSAKVCache()
        outs = [
            attn(x[:, :25], "causal", cache, positions[..., :25]),
            attn(x[:, 25:26], None, cache, positions[..., 25:26]),
            # positions may come and go: the cache fills in the text positions
            attn(x[:, 26:], "causal", cache, None),
        ]
        _close(mx.concatenate(outs, axis=1), want)

    causal = mx.tril(mx.ones((40, 40), dtype=mx.bool_))[None, None]
    _close(attn(x, mask=causal, cache=QSAKVCache()), want)
    added = mx.where(causal, 0.0, -mx.inf)
    _close(attn(x, mask=added, cache=QSAKVCache()), want)


def test_image_positions_move_the_blocks():
    """MRoPE positions reach the queries, the keys and the pooled index keys."""
    attn = _attention()
    x = _hidden(40)
    ids = mx.broadcast_to(mx.arange(40, dtype=mx.int32), (3, 1, 40))
    ids = mx.concatenate([ids[:1], ids[1:] // 3], axis=0)
    want = attn(x, "causal", QSAKVCache(), ids)
    assert np.abs(_np(want) - _np(_run(attn, x, [40])[0])).max() > 1e-3
    cache = QSAKVCache()
    outs = [attn(x[:, :30], "causal", cache, ids[..., :30])]
    for i in range(30, 40):
        outs.append(attn(x[:, i : i + 1], None, cache, ids[..., i : i + 1]))
    _close(mx.concatenate(outs, axis=1), want)


# One cache


@pytest.mark.parametrize("dtype", DTYPES)
@pytest.mark.parametrize("trim", [1, 2, 4, 5, 30, 41])
def test_trim_then_continue(trim, dtype):
    attn = _attention(dtype)
    x, other = _hidden(41, dtype), _hidden(20, dtype, seed=8)
    _, cache = _run(attn, x, [30, *[1] * 11])
    assert cache.trim(trim) == trim
    assert cache.offset == cache.index_offset == 41 - trim
    new = mx.concatenate([x[:, : 41 - trim], other], axis=1)
    want = _definition(attn, new)[:, 41 - trim :]
    _close(_run(attn, other, [6, *[1] * 14], cache)[0], want, dtype)


def test_trim_is_limited_to_the_history():
    cache = _run(_attention(), _hidden(5), [5])[1]
    assert cache.trim(9) == 5
    assert cache.empty() and cache.index_offset == 0


@pytest.mark.parametrize("how", ["share", "copy", "deepcopy", "extract"])
def test_a_snapshot_shares_the_rows_until_the_two_differ(how):
    attn = _attention()
    x, a, b = _hidden(37), _hidden(9, seed=8), _hidden(9, seed=9)
    _, live = _run(attn, x, [37])
    snapshot = {
        "share": lambda: live.share(),
        "copy": lambda: copy.copy(live),
        "deepcopy": lambda: copy.deepcopy(live),
        "extract": lambda: live.extract(0),
    }[how]()
    assert snapshot.history is live.history

    want_a = _definition(attn, mx.concatenate([x, a], axis=1))[:, 37:]
    want_b = _definition(attn, mx.concatenate([x, b], axis=1))[:, 37:]
    _close(_run(attn, a[:, :5], [1] * 5, live)[0], want_a[:, :5])
    # The live cache only added rows, so the snapshot still shares them.
    assert snapshot.history is live.history and snapshot.offset == 37

    fork = snapshot.share()
    _close(_run(attn, b, [4, *[1] * 5], fork)[0], want_b)
    assert fork.history is not live.history
    # The snapshot goes with the copy, so the old buffers belong to `live` alone.
    assert snapshot.history is fork.history
    assert set(live.history.users) == {live}
    _close(_run(attn, a[:, 5:], [1] * 4, live)[0], want_a[:, 5:])


def test_the_next_turn_does_not_copy_the_prompt():
    attn = _attention()
    x, answer, turn = _hidden(37), _hidden(6, seed=8), _hidden(6, seed=9)
    _, live = _run(attn, x, [37])
    snapshot = live.share()
    _run(attn, answer, [1] * 6, live)
    history = live.history
    del live  # the request is finished
    cache = snapshot.share()
    want = _definition(attn, mx.concatenate([x, turn], axis=1))[:, 37:]
    _close(_run(attn, turn, [6], cache)[0], want)
    assert cache.history is history


def test_a_step_does_not_copy_the_history():
    attn = _attention()
    cache = QSAKVCache()
    rows = 60_000
    shape = (1, 2, rows, 64)
    cache.append(mx.random.normal(shape), mx.random.normal(shape))
    cache.update_indexer(mx.random.normal((1, rows, 32)))
    _run(attn, _hidden(9), [1] * 9, cache)  # makes the pooled keys, starts a new block
    buffers = cache.history.kv[0].nbytes
    assert buffers > 30e6
    mx.reset_peak_memory()
    before = mx.get_active_memory()
    _run(attn, _hidden(8, seed=8), [1] * 8, cache)
    assert mx.get_peak_memory() - before < buffers / 4


@pytest.mark.parametrize("kind", ["plain", "quantized"])
@pytest.mark.parametrize("length", [3, 38])
def test_state_round_trip(kind, length):
    attn = _attention()
    x, more = _hidden(length), _hidden(9, seed=8)
    _, cache = _run(attn, x, [length])
    if kind == "quantized":
        cache = cache.to_quantized(group_size=64, bits=8)
    copied = type(cache).from_state(cache.state)
    # an older state has no pooled keys (and no size, if it is quantized)
    keys, values, *_, index, positions, _, _ = cache.state
    older = type(cache).from_state((keys, values, index, positions))
    if kind == "quantized":
        older.group_size, older.bits = cache.group_size, cache.bits
    want = _run(attn, more, [4, *[1] * 5], cache)[0]
    for restored in (copied, older):
        assert restored.offset == restored.index_offset == length
        _close(_run(attn, more, [4, *[1] * 5], restored)[0], want)


@pytest.mark.parametrize("dtype", DTYPES)
def test_quantized_rows(dtype):
    """All steps read the same quantized rows, by the kernels or by a dense mask."""
    attn = _attention(dtype)
    x, more = _hidden(38, dtype), _hidden(9, dtype, seed=8)
    _, exact = _run(attn, x, [38])
    cache = exact.to_quantized(group_size=64, bits=8)
    assert isinstance(cache, QSAQuantizedKVCache) and cache.history is not exact.history
    keys = cache.keys_and_values()[0]
    assert np.abs(_np(keys) - _np(exact.keys_and_values()[0])).max() < 0.05

    dense = cache.share()
    outs, at = [], 38
    for size in (4, 1, 1, 1, 2):
        part = more[:, at - 38 : at - 38 + size]
        rows = mx.arange(at, at + size)[:, None] >= mx.arange(at + size)
        outs.append(attn(part, mask=rows[None, None], cache=dense))
        at += size
    got = _run(attn, more, [4, 1, 1, 1, 2], cache)[0]
    _close(got, mx.concatenate(outs, axis=1), dtype)
    want = _definition(attn, mx.concatenate([x, more], axis=1))[:, 38:]
    assert np.abs(_np(got) - _np(want)).max() < 0.1


# Batches


def test_sequences_of_equal_length_in_one_cache():
    attn = _attention()
    x = _hidden(30, batch=3)
    outs, cache = _run(attn, x, [20, *[1] * 10])
    for row in range(3):
        want = _definition(attn, x[row : row + 1])
        _close(outs[row : row + 1], want)
    more = _hidden(9, seed=8)
    want = _definition(attn, mx.concatenate([x[1:2], more], axis=1))[:, 30:]
    _close(_run(attn, more, [4, *[1] * 5], cache.extract(1))[0], want)
    cache.filter([2, 1])
    assert cache.keys.shape[0] == 2 and cache.offset == 30
    got = _run(attn, mx.concatenate([more, more]), [4, *[1] * 5], cache)[0]
    _close(got[1:], want)


@pytest.mark.parametrize("dtype", DTYPES)
def test_batch_of_unequal_lengths_joins_and_leaves(dtype):
    attn = _attention(dtype)
    lengths = [41, 6, 22]
    prompts = [_hidden(n, dtype, seed=n) for n in lengths]
    more = [_hidden(12, dtype, seed=100 + n) for n in lengths]
    wants = [
        _definition(attn, mx.concatenate([p, m], axis=1))[:, p.shape[1] :]
        for p, m in zip(prompts, more)
    ]
    caches = [_run(attn, p, [p.shape[1]])[1] for p in prompts]

    batch = QSAKVCache.merge(caches[:2])
    assert batch.offset.tolist() == lengths[:2]
    # nothing is copied when a sequence joins
    assert all(r.history is c.history for r, c in zip(batch.rows, caches))

    def step(rows, columns):
        x = [more[r][:, c : c + 1] for r, c in zip(rows, columns)]
        out = attn(mx.concatenate(x, axis=0), mask=None, cache=batch)
        for i, (r, c) in enumerate(zip(rows, columns)):
            _close(out[i : i + 1], wants[r][:, c : c + 1], dtype)

    for i in range(3):
        step([0, 1], [i, i])
    batch.extend(QSAKVCache.merge(caches[2:]))
    for i in range(3):
        step([0, 1, 2], [3 + i, 3 + i, i])
    batch.filter([2, 0])
    for i in range(3):
        step([2, 0], [3 + i, 6 + i])
    single = batch.extract(1)
    assert isinstance(single, QSAKVCache) and single.offset == 41 + 9
    _close(_run(attn, more[0][:, 9:], [1] * 3, single)[0], wants[0][:, 9:], dtype)
    batch.filter(mx.array([], mx.int32))
    assert batch.rows == []


def test_batch_trim_state_and_snapshot():
    attn = _attention()
    prompts = [_hidden(25, seed=1), _hidden(14, seed=2)]
    batch = QSAKVCache.merge([_run(attn, p, [p.shape[1]])[1] for p in prompts])
    more = _hidden(6, batch=2, seed=3)
    snapshot = batch.share()
    want = _run(attn, more, [1] * 6, batch)[0]
    assert batch.trim(4) == 4 and batch.offset.tolist() == [27, 16]
    _close(_run(attn, more[:, 2:], [2, 2], batch)[0], want[:, 2:])
    copied = BatchQSAKVCache.from_state(snapshot.state)
    _close(_run(attn, more, [6], copied)[0], want)
    batch.assign(snapshot)
    assert batch.offset.tolist() == [25, 14]
    _close(_run(attn, more, [3, 1, 2], batch)[0], want)


# The full model


def _greedy(model, prompt, steps, cache=None):
    cache = model.make_cache() if cache is None else cache
    tokens, x = [], mx.array([prompt])
    for _ in range(steps):
        x = mx.argmax(model(x, cache=cache)[:, -1:], axis=-1)
        tokens.append(x.item())
    return tokens


def _prompt(length, seed):
    return np.random.default_rng(seed).integers(6, 64, length).tolist()


@pytest.mark.parametrize("side", ["right", "left"])
@pytest.mark.parametrize("chunk", [64, 7])
def test_padded_prompts_match_single_prompts(side, chunk):
    model = _model()
    prompts = [_prompt(33, 1), _prompt(5, 2), _prompt(20, 3)]
    width = max(map(len, prompts))
    pads = [width - len(p) for p in prompts]
    batch = _merge_caches([model.make_cache() for _ in prompts])
    if side == "right":
        rows = [p + [0] * pad for p, pad in zip(prompts, pads)]
        for c in batch:
            c.prepare(lengths=list(map(len, prompts)), right_padding=pads)
    else:
        rows = [[0] * pad + p for p, pad in zip(prompts, pads)]
        for c in batch:
            if isinstance(c, BatchQSAKVCache):
                c.prepare(left_padding=pads)
            else:
                c.left_padding = mx.array(pads)
    tokens = mx.array(rows)
    parts = [
        model(tokens[:, i : i + chunk], cache=batch) for i in range(0, width, chunk)
    ]
    logits = mx.concatenate(parts, axis=1)
    for c in batch:
        c.finalize()
    step = mx.array([[7], [8], [9]])
    after = model(step, cache=batch)

    for row, prompt in enumerate(prompts):
        first = pads[row] if side == "left" else 0
        cache = model.make_cache()
        want = model(mx.array([prompt]), cache=cache)
        _close(logits[row : row + 1, first : first + len(prompt)], want)
        _close(after[row : row + 1], model(step[row : row + 1], cache=cache))


def test_batch_generator_matches_single_runs():
    model = _model()
    prompts = [_prompt(40, 1), _prompt(3, 2), _prompt(17, 3), _prompt(29, 4)]
    steps = [9, 14, 5, 11]
    wants = [_greedy(model, p, n) for p, n in zip(prompts, steps)]
    # Two at a time, so that rows join a running batch and leave it.
    gen = BatchGenerator(
        model, prefill_batch_size=2, completion_batch_size=3, prefill_step_size=8
    )
    uids = gen.insert(prompts, max_tokens=steps)
    got = {uid: [] for uid in uids}
    for _ in range(200):
        _, responses = gen.next()
        for r in responses:
            got[r.uid].append(r.token)
        if all(len(got[u]) == n for u, n in zip(uids, steps)):
            break
    assert [got[u] for u in uids] == wants


def test_a_prompt_cache_is_reused_for_two_answers():
    model = _model()
    prompt, a, b = _prompt(35, 1), _prompt(4, 2), _prompt(6, 3)
    cache = model.make_cache()
    mx.eval(model(mx.array([prompt]), cache=cache))
    stored = [copy.deepcopy(c) for c in cache]
    for turn in (a, b, a):
        reused = _greedy(model, turn, 8, [copy.deepcopy(c) for c in stored])
        assert reused == _greedy(model, prompt + turn, 8)


def test_early_evaluation_changes_nothing(monkeypatch):
    from mlx_lm.models import qwen4_moe

    model = _model()
    prompt = _prompt(30, 1)
    wants = _greedy(model, prompt, 12)
    for every in (0, 1, 2):
        monkeypatch.setattr(qwen4_moe, "_EVAL_EVERY", every)
        assert _greedy(model, prompt, 12) == wants
