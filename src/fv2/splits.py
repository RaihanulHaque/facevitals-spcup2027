"""Who is trained on and who is tested on. Everybody on the team must use these two functions, and nobody may
change them: results are only comparable, and the test only fair, if the split is the same for all of us."""
from __future__ import annotations

import hashlib

PROTOCOL = "v1"  # change only if the rules below change; results of different protocols are never compared


def _number(text, n):
    return int(hashlib.sha256(text.encode()).hexdigest(), 16) % n


def split_of(dataset, person, role=None):
    """train / val / test from a hash of the person, about 60 / 20 / 20. It never changes when more data is
    added, so nobody can move from test into training."""
    if role == "test":
        return "test"
    h = _number(f"{dataset}/{person}", 10)
    return "test" if h < 2 else "val" if h < 4 else "train"


def fold_of(person):
    """Group 0-4 for cross-checking. `person` is 'dataset/code'."""
    return _number(f"fold/{person}", 5)
