"""EXL3 segmented MoE GEMM, v19f (BN = 128 columns per threadgroup): source generation only (the kernel itself is timed and bit-compared against v19d on a Studio by depth/moe_prefill_bench.py).

Pins that the v19d / v19e sources the lane runs are untouched by the new variant and that the wide source is well formed: 128 threads, C[4][8] accumulators, 8 B fragments per k step, 128-column decode and
store, the dead-row guard, and the same decode body as v19d.
"""
import pytest

from mlx_lm.models.exl3 import gemv_metal as G


@pytest.mark.parametrize("k", [2, 3, 4])
@pytest.mark.parametrize("cb", list(G.CodebookMode))
def test_wide_source_is_well_formed(k, cb):
    w = G._mm_seg_source_wide(k, cb)
    assert w.count("{") == w.count("}")
    for marker in ("simdgroup_float8x8 C[4][8];", "colb * 8u", "sgc * 64u", "lt < 8u", "wblk[32u * 136u]", "rlive == 4u", "bf7", "cb0 = colb * 128u + sgc * 64u"):
        assert marker in w, marker
    assert w.count("simdgroup_multiply_accumulate") == 2 * 4 * 8            # full-block path + the four guarded row fragments, 8 column fragments each
    narrow = G._mm_seg_source(k, cb)
    decode_body = G.decode_bs(G._decode_expr(cb, cw_in="cw"))
    assert decode_body in narrow and decode_body in w                       # same codeword decode as v19d


def test_narrow_variants_do_not_mention_the_wide_tile():
    for cb in G.CodebookMode:
        src = G._mm_seg_hoisted(G._mm_seg_source(3, cb))
        assert "C[4][8]" not in src and "136u" not in src
    assert G._MM_BN == 64 and G._MM_BN_WIDE == 128 and G._MM_SEG_VERSION in ("v19c", "v19d", "v19e", "v19f")


@pytest.mark.parametrize("k", [2, 3, 4])
@pytest.mark.parametrize("cb", list(G.CodebookMode))
def test_quarter_source_is_well_formed_and_keeps_the_v19d_path(k, cb):
    base = G._mm_seg_source(k, cb)
    q = G._mm_seg_quarter(base)
    assert q.count("{") == q.count("}")
    for marker in ("bool small_blk = blk_len <= 32u;", "simdgroup_float8x8 D[4][2];", "xrow0", "wblk[k2 * 8u * 72u + sgid * 16u]", "uint cbq = colb * 64u + sgid * 16u;", "if (rl > 3u)", "D[3][1]"):
        assert marker in q, marker
    # the long-block branch is exactly the v19d guarded MMA, and the epilogue of v19d is still there once
    assert G._MMA_GUARDED in q
    assert q.count("rlive == 4u") == 1
    # quarter MMA: 4 live-row guards x 2 column fragments
    assert q.count("simdgroup_multiply_accumulate(D[") == 8
    # v19d / v19e sources do not mention the quarter mapping
    for src in (G._mm_seg_guarded(base), G._mm_seg_hoisted(base)):
        assert "small_blk" not in src and "D[4][2]" not in src


def test_ablation_flags_only_rewrite_when_asked(monkeypatch):
    cb = list(G.CodebookMode)[0]
    q = G._mm_seg_quarter(G._mm_seg_source(3, cb))
    monkeypatch.delenv("EXL3_MM_ABL", raising=False)
    assert G._ablate(q) == q
    monkeypatch.setenv("EXL3_MM_ABL", "noa")
    a = G._ablate(q)
    assert "make_filled_simdgroup_matrix<half, 8, 8>(half(1.0))" in a and "words[i0_[j]]" in a
    monkeypatch.setenv("EXL3_MM_ABL", "notload")
    b = G._ablate(q)
    assert "words[i0_[j]]" not in b and "xrow0 +" in b


@pytest.mark.parametrize("k", [2, 3, 4])
@pytest.mark.parametrize("cb", list(G.CodebookMode))
def test_quarter_a_staged_source(k, cb):
    base = G._mm_seg_source(k, cb)
    q = G._mm_seg_quarter_a(base)
    assert q.count("{") == q.count("}")
    assert "threadgroup half4 ablk4[32u * 10u];" in q and "ablk4[ar * 10u + aq * 2u + 1u] = asrc[1];" in q
    assert q.count("simdgroup_load(qa, ablk + ") == 4 and "simdgroup_load(qa, xrow0" not in q       # the short-block A fragments come from threadgroup memory
    assert q.index("ablk4[ar * 10u + aq * 2u]") < q.index("simdgroup_half8x8 qb0;")                    # staged before the barrier that precedes the MMA phase
    assert G._MMA_GUARDED in q                                                                          # long blocks still run v19d


@pytest.mark.parametrize("k", [2, 3, 4])
@pytest.mark.parametrize("cb", list(G.CodebookMode))
def test_deep_and_pingpong_sources(k, cb):
    base = G._mm_seg_guarded(G._mm_seg_source(k, cb))
    d = G._mm_seg_deep(base)
    assert d.count("{") == d.count("}") and "wblk[64u * 72u]" in d and "uint stages = in_tiles / 4u;" in d and "tk = ks * 4u + it2" in d
    assert d.count("k2 < 8u") == 5 and d.count("ks * 64u") == 5 and "k2 < 4u" not in d
    p = G._mm_seg_pingpong(base)
    assert p.count("{") == p.count("}") and "wblk[2u * 32u * 72u]" in p
    assert p.count("threadgroup_barrier") == 2                                     # the prologue's and the stage loop's single one
    assert p.count("wbuf * 2304u") == 2 and p.count("cbuf * 2304u") == 5
    assert p.index("const uint cbuf = ks & 1u;") < p.index("if (ks + 1u < stages)") < p.index("if (rlive == 4u)")


@pytest.mark.parametrize("cb", list(G.CodebookMode))
def test_v29_is_the_128_deep_form(cb):
    base = G._mm_seg_guarded(G._mm_seg_source(3, cb))
    d = G._mm_seg_deep(base, 8)
    assert d.count("{") == d.count("}") and "wblk[128u * 72u]" in d and "uint stages = in_tiles / 8u;" in d and "tk = ks * 8u + it2" in d
    assert d.count("k2 < 16u") == 5 and d.count("ks * 128u") == 5
    assert "wblk[64u * 72u]" in G._mm_seg_deep(base, 4)


@pytest.mark.parametrize("k", [2, 3, 4])
@pytest.mark.parametrize("cb", list(G.CodebookMode))
def test_shuffle_decode_sources(k, cb):
    base = G._mm_seg_guarded(G._mm_seg_source(k, cb))
    for src in (G._mm_seg_shuffle(base), G._mm_seg_shuffle(G._mm_seg_deep(base))):
        assert src.count("{") == src.count("}")
        assert "const uint wreg = (lane < PACKED_U32) ? words[lane] : 0u;" in src
        assert src.count("simd_shuffle(wreg, (ushort)i0_[j])") == 1 and "words[i0_[j]]" not in src
    assert G._mm_seg_shuffle(G._mm_seg_deep(base)).count("tk = ks * 4u + it2") == 1
