# LOCAL ADDITION. Sub-half profiling fences (EXO_PREFILL_LAYER_PROF=split2; profiling only, inert otherwise).
"""``fence(layer, part, rows, *arrays)``: when a hook is installed (the engine's layer profiler in ``split2`` mode) and the forward is prefill-sized, evaluate ``arrays`` and tell the hook which part of the layer just
finished (``qkv``, ``comp``, ``idx``, ``sdpa``, ``oproj`` inside the attention half; ``gate``, ``experts``, ``tail`` inside the MoE half), so the profiler can print GPU-busy time per part instead of per half. With no
hook the cost is one global read per call; the forward is never altered (the evaluation only forces what the next op needs anyway).
"""

import mlx.core as mx

HOOK = None
CUR = [-1]                            # layer id of the attention call in flight (set by Attention.__call__), for fences inside modules that do not know their layer (the hierarchical indexer)


def set_hook(fn) -> None:
    global HOOK
    HOOK = fn


def fence(layer_id: int, part: str, rows: int, *arrays) -> None:
    if HOOK is not None and rows > 16:
        mx.eval(*arrays)
        HOOK(layer_id, part)
