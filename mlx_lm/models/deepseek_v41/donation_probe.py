# LOCAL ADDITION. Diagnostic only (DSV41_DONATION_PROBE=1); zero cost when off.
"""Did an in-place pool write DONATE the pool buffer, or copy the whole pool?

``lc.comp_kv[:, g0:g0+g] = latents`` / ``cache.index_k[...] = k`` are ``slice_update`` nodes. MLX donates the input buffer to the output only when nothing else holds the input; any second
owner (a lazy view, a snapshot, a retained array) makes it copy the WHOLE pool (``capacity`` rows: 95-760 MB per layer here) and keep the old buffer alive until that owner dies.

``check`` forces the write to evaluate and measures the extra memory it needed: a donated write needs ~nothing above the pre-eval live set (the latents' own temporaries, MBs); a copy needs
a full pool more (old + new alive together, visible as the peak since ``reset_peak_memory``), and when the other owner outlives the eval the live set grows by a pool as well.
One stderr line per write above the threshold (the runner's stderr is surfaced in exo.log).
"""
import os
import sys

import mlx.core as mx

ENABLED = os.environ.get("DSV41_DONATION_PROBE", "0") == "1"
_THRESH = int(float(os.environ.get("DSV41_DONATION_PROBE_MB", "40")) * 1e6)
_seq = 0


def check(tag: str, pool: mx.array, rows: int, layer: int = -1, pos: int = -1) -> None:
    global _seq
    _seq += 1
    base = mx.get_active_memory()
    mx.reset_peak_memory()
    mx.eval(pool)
    peak = mx.get_peak_memory()
    after = mx.get_active_memory()
    d_peak, d_act = peak - base, after - base
    if d_peak >= _THRESH or abs(d_act) >= _THRESH:
        verdict = "COPY" if d_peak >= 0.8 * pool.nbytes else ("grew" if d_act >= _THRESH else "big-temp")
        print("[DONATION] #%d %s layer=%d pos=%d rows=%d pool=%.0fMB d_peak=%+.0fMB d_active=%+.0fMB -> %s"
              % (_seq, tag, layer, pos, rows, pool.nbytes / 1e6, d_peak / 1e6, d_act / 1e6, verdict), file=sys.stderr, flush=True)
