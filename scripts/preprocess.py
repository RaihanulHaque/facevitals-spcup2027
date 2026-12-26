#!/usr/bin/env python
"""Turn extracted signals into the files the whole team trains on. Only one person runs this.

    python scripts/preprocess.py                       all datasets found in cache/
    python scripts/preprocess.py hospital              one dataset

Writes shared/<dataset>.npz. These files are private: share the folder through a private Kaggle dataset, not Git."""
import argparse
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from fv2.data import MIN_MBPS, SHARED, build, save  # noqa: E402

if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("datasets", nargs="*")
    ap.add_argument("--min-mbps", type=float, default=MIN_MBPS, help="leave out more compressed videos")
    ap.add_argument("--cache", default=str(ROOT / "cache"))
    ap.add_argument("--out", default=str(SHARED))
    a = ap.parse_args()
    for name in a.datasets or sorted(p.name for p in Path(a.cache).iterdir() if p.is_dir() and p.name != "scamps"):
        v, left = build(a.cache, name, a.min_mbps)
        print(f"\n{name}: {len(v)} videos kept, {len({d['person'] for d in v})} people")
        for why, n in left.items():
            print(f"  left out: {n} {why}")
        if not v:
            continue
        q = [d["quality"] for d in v]
        if any(q):
            print(f"  quality: {q.count('high')} high (8 Mbps or more), {q.count('medium')} medium (5 to 8)")
        o2 = np.array([np.nanmean(d["spo2"]) if np.isfinite(d["spo2"]).any() else np.nan for d in v])
        split = [d["split"] for d in v]
        print("  " + ", ".join(f"{s}: {split.count(s)}" for s in ("train", "val", "test")))
        print(f"  with heart rate: {sum(np.isfinite(d['hr']).any() for d in v)}, with oxygen: {int(np.isfinite(o2).sum())}, oxygen below 95%: {int((o2 < 95).sum())}")
        print(f"  readings: {sum(d['one_reading'] for d in v)} videos with one value (repeated), {sum(not d['one_reading'] for d in v)} interpolated")
        path = save(v, name, a.out)
        print(f"  saved {path} ({path.stat().st_size / 1e6:.0f} MB)")
