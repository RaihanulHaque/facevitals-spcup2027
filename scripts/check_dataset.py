#!/usr/bin/env python
"""Check a new dataset before using it. Prints totals only.

    python scripts/check_dataset.py <name> /path/to/data
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from fv2.check import show  # noqa: E402

if len(sys.argv) != 3:
    sys.exit(__doc__)
print(show(*sys.argv[1:]))
