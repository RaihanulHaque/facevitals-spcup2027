#!/usr/bin/env python
"""HR and SpO2 baselines on extracted signals. Prints group results only, never per-person rows.

    python scripts/baselines.py cache/ubfc1
"""
import argparse
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from fv2.baselines import HR_METHODS, RATIOS, group_guess, leave_one_person_out, per_video, windows  # noqa: E402
from fv2.extract import MASKS, load, region_trace  # noqa: E402
from fv2.metrics import evaluate, pearson, table  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("cache", nargs="+", help="folders of .npz files")
    ap.add_argument("--mask", choices=MASKS, nargs="+", default=list(MASKS))
    ap.add_argument("--win", type=float, default=10.0)
    a = ap.parse_args()
    files = sorted(f for c in a.cache for f in Path(c).glob("*.npz") if not f.name.endswith(".tmp.npz"))
    if not files:
        sys.exit("no .npz files found")
    data = [load(f) for f in files]
    for mask in a.mask:
        rows, person, video, group = [], [], [], []
        for d in data:
            m = d["meta"]
            w = windows(d["t"], region_trace(d, mask), d, a.win)
            rows += w
            person += [f"{m['dataset']}/{m['person']}"] * len(w)
            video += [f"{m['dataset']}/{m['video']}"] * len(w)
            group += ["abnormal" if m.get("abnormal") else "normal"] * len(w)
        person, group, unit = np.array(person), np.array(group), "windows"
        if rows and all(d["meta"].get("spot") for d in data):
            rows, first = per_video(rows, video)
            person, group, unit = person[first], group[first], "videos with a usable signal"
        col = lambda k: np.array([r[k] for r in rows], float)
        print(f"\n=== mask: {mask} | {len(files)} videos, {len(rows)} {unit} ===")
        if not rows:
            print("no usable windows")
            continue
        ref = col("ref_hr")
        if np.isfinite(ref).any():
            print("HR (bpm)\n" + table({k: evaluate(col(k), ref, person) for k in HR_METHODS}))
        ref = col("ref_spo2")
        ok = np.isfinite(ref)
        if len(np.unique(person[ok])) < 2:
            print("SpO2: skipped, needs labels from at least two people")
            continue
        res = {"constant guess": evaluate(leave_one_person_out(person[ok], ref[ok]), ref[ok], person[ok], 95)}
        mixed = len(np.unique(group[ok])) > 1
        if mixed:
            res["health group only"] = evaluate(group_guess(person[ok], ref[ok], group[ok]), ref[ok], person[ok], 95)
        pred = {"ratio " + n: leave_one_person_out(person[ok], ref[ok], col(n)[ok]) for n, *_ in RATIOS}
        res |= {n: evaluate(p, ref[ok], person[ok], 95) for n, p in pred.items()}
        print("SpO2 (%), leave one person out\n" + table(res))
        if mixed:  # inside one group, knowing who is ill no longer helps
            for g in np.unique(group[ok]):
                m = group[ok] == g
                print(f"  inside '{g}' ({m.sum()}): " + ", ".join(f"{n} r = {pearson(p[m], ref[ok][m]):.2f}" for n, p in pred.items()))


if __name__ == "__main__":
    main()
