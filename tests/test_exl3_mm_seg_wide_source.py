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
