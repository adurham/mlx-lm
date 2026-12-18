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

_MODE = os.environ.get("DSV41_DONATION_PROBE", "0")
ENABLED = _MODE == "1"
LAYERS = _MODE == "layers"   # per-layer peak bisect: force-evaluate after every layer and print the layers whose evaluation needed a big temporary
WHO = _MODE == "who"          # no forced evals: just scan the Python heap for big arrays at decode start / turn end (who holds a second reference to a pool?)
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
        # d_active (the old buffer is still alive after the eval) is what proves a copy with a second owner; a big d_peak with d_active ~ 0 is a temporary of the upstream graph that this eval pulled in.
        verdict = "COPY" if d_act >= 0.8 * pool.nbytes else ("big-temp" if d_peak >= _THRESH else "grew")
        print("[DONATION] #%d %s layer=%d pos=%d rows=%d pool=%.0fMB d_peak=%+.0fMB d_active=%+.0fMB -> %s"
              % (_seq, tag, layer, pos, rows, pool.nbytes / 1e6, d_peak / 1e6, d_act / 1e6, verdict), file=sys.stderr, flush=True)

def who(tag: str, min_mb: float = 60.0) -> None:
    """Scan the Python heap (dict / list / tuple values) for arrays of at least ``min_mb`` and print every holder: a pool array referenced from a second place (a Snapshot, a session
    store, a cached view) shows up as a second distinct array object of the pool's shape. One stderr block per call."""
    import gc
    seen = {}
    for o in gc.get_objects():
        try:
            if isinstance(o, dict):
                items = list(o.items())
            elif isinstance(o, (list, tuple)):
                items = list(enumerate(o))
            else:
                d = getattr(o, "__dict__", None)          # instance attributes (3.13 inline values are not separate dict objects in the gc list)
                if not isinstance(d, dict):
                    continue
                items = [(".%s" % k, v) for k, v in d.items()]
                o = (type(o).__name__, o)
        except Exception:  # noqa: BLE001
            continue
        for k, v in items:
            # cache-shaped arrays only ([1, rows, d] activations / latents): the quantized weights (uint16 trellis, embeddings) would fill the list
            if isinstance(v, mx.array) and v.nbytes >= min_mb * 1e6 and v.ndim == 3 and v.shape[0] == 1 and v.dtype in (mx.bfloat16, mx.float16, mx.float32):
                key = id(v)
                oname, oid = (o[0], id(o[1])) if isinstance(o, tuple) and len(o) == 2 and isinstance(o[0], str) else (type(o).__name__, id(o))
                seen.setdefault(key, [v, []])[1].append((oname, str(k)[:40], oid))
    print("[DONATION who] %s: %d big arrays (>= %.0f MB) reachable from dicts/lists/tuples" % (tag, len(seen), min_mb), file=sys.stderr, flush=True)
    for key, (v, holders) in sorted(seen.items(), key=lambda kv: -kv[1][0].nbytes)[:60]:
        print("[DONATION who]   %7.0f MB %s %s holders=%s" % (v.nbytes / 1e6, tuple(v.shape), str(v.dtype).replace("mlx.core.", ""), holders[:4]), file=sys.stderr, flush=True)

_seg_n = 0


_SEG_MB = float(os.environ.get("DSV41_SEG_MB", "60"))


def seg(tag: str, *arrs, min_mb: float = -1.0) -> None:
    """Evaluate ``arrs`` and print how much transient memory that took above the live set beforehand (a big temporary inside this segment of the graph)."""
    global _seg_n
    _seg_n += 1
    if min_mb < 0:
        min_mb = _SEG_MB
    base = mx.get_active_memory()
    mx.reset_peak_memory()
    mx.eval(*arrs)
    d_peak = mx.get_peak_memory() - base
    d_act = mx.get_active_memory() - base
    if d_peak >= min_mb * 1e6 or abs(d_act) >= min_mb * 1e6:
        print("[DONATION seg] #%d %s d_peak=%+.0fMB d_active=%+.0fMB" % (_seg_n, tag, d_peak / 1e6, d_act / 1e6), file=sys.stderr, flush=True)