# Copyright © 2026 Apple Inc.

"""Put tests/ on sys.path, as `python -m unittest discover tests` does.

tests/ is a package, so pytest adds only the repository root, but some tests
import their neighbours by the bare module name.
"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))
