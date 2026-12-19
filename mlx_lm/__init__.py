# Copyright © 2023 Apple Inc.

import os

from ._version import __version__

if os.environ.get("DSV41_COMPILE_TRACE") == "1":          # LOCAL: wrap mx.compile BEFORE any model module compiles anything (see compile_trace.py)
    from . import compile_trace as _compile_trace  # noqa: F401  (import installs the wrapper)

os.environ["TRANSFORMERS_NO_ADVISORY_WARNINGS"] = "1"

from .convert import convert
from .generate import batch_generate, generate, stream_generate
from .utils import load

__all__ = [
    "__version__",
    "convert",
    "batch_generate",
    "generate",
    "stream_generate",
    "load",
]
