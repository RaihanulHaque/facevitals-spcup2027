#!/usr/bin/env python
"""Train or update the model we will actually use. Each run makes a new version; old versions are kept.
To compare ideas, use scripts/experiment.py first; come here with the winner.

    python scripts/train.py --data hospital                                 first SpO2 model
    python scripts/train.py --target hr --model pulsenet --data hospital ubfc2
    python scripts/train.py --data hospital new_hospital --update           continue from the version in use
    python scripts/train.py --list                                          show all versions
    python scripts/train.py --use v001                                      go back to an older version

The new version goes into use only if it beats the current one on the same validation people.
Test people are scored only with --final, so they stay a fair last check."""
import argparse
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from fv2.data import SHARED, examples  # noqa: E402
from fv2.experiment import main_score, scores  # noqa: E402
from fv2.metrics import pearson, table  # noqa: E402
from fv2.models import VersionStore, get  # noqa: E402


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--data", nargs="+", help="the first dataset is the one that is scored")
    ap.add_argument("--target", choices=("hr", "spo2"), default="spo2")
    ap.add_argument("--model", help="default: ridge for spo2, pulsenet for hr")
    ap.add_argument("--update", action="store_true", help="start from the version in use")
    ap.add_argument("--final", action="store_true", help="also score the test people")
    ap.add_argument("--list", action="store_true")
    ap.add_argument("--use", metavar="VERSION")
    ap.add_argument("--shared", default=str(SHARED))
    ap.add_argument("--store", default=str(ROOT / "trained"))
    a = ap.parse_args()
    store = VersionStore(a.store, a.target)
    if a.use:
        store.use(a.use)
    if a.list or a.use:
        for v in store.versions():
            c = store.load(v)[1]
            print("*" if v == store.current() else " ", v, c["date"], c["model"], "+".join(c["data"]), f"validation score {c['val_score']:.2f}")
        return
    if not a.data:
        ap.error("--data is needed")

    name = a.model or {"spo2": "ridge", "hr": "pulsenet"}[a.target]
    kind, score_of = get(name), main_score(a.target)
    if a.target not in kind.targets:
        ap.error(f"{name} cannot estimate {a.target}")
    rows = [v for n in a.data for v in examples(n, a.target, a.shared)]
    for v in rows:
        v["in"] = kind.prepare(v)
    part = lambda s: [r for r in rows if r["split"] == s]
    tr, va, te = part("train"), part("val"), part("test")
    if len(tr) < 10 or len(va) < 5:
        sys.exit(f"too little data: {len(tr)} training and {len(va)} validation videos")
    old, card = store.load() if store.current() else (None, None)
    same = bool(old) and card["features"] == kind.features
    if a.update and not (same and card["model"] == name):
        sys.exit("--update needs a current version with the same model type and features; train without it")
    new = kind().fit([r["in"] for r in tr], np.array([r["y"] for r in tr]), old if a.update else None,
                     np.array([1.0 if r["one_reading"] else 0.5 for r in tr]))
    typical = float(np.median([r["y"] for r in tr]))

    def score(group, title):
        y, p = np.array([r["y"] for r in group]), np.array([r["person"] for r in group])
        sick = lambda g: np.array([bool(r["abnormal"]) for r in g])
        ill, ill_tr, y_tr = sick(group), sick(tr), np.array([r["y"] for r in tr])
        pred = {"constant guess": np.full(len(y), typical)}
        if a.target == "spo2" and 0 < ill_tr.sum() < len(ill_tr):
            pred["health group only"] = np.where(ill, np.median(y_tr[ill_tr]), np.median(y_tr[~ill_tr]))
        if same:
            pred[f"current ({store.current()})"] = old.predict([r["in"] for r in group])
        pred["new"] = new.predict([r["in"] for r in group])
        print(f"\n{a.target.upper()} on {title} people")
        print(table({k: scores(v, y, p, a.target) for k, v in pred.items()}))
        for g, n in ((False, "normal"), (True, "abnormal")):
            if ill.any() and (ill == g).sum() > 2:
                print(f"  inside the {n} group ({(ill == g).sum()} videos): new r = {pearson(pred['new'][ill == g], y[ill == g]):.2f}")
        return {k: score_of(v, y) for k, v in pred.items()}

    res = score(va, "validation")
    counts = {s: [len(g), len({r["person"] for r in g})] for s, g in (("train", tr), ("val", va), ("test", te))}
    version = store.add(new, {"features": kind.features, "data": a.data, "updated_from": store.current() if a.update else None,
                              "videos_and_people": counts, "typical": typical, "val_score": res["new"], "val_constant": res["constant guess"]})
    now = next((v for k, v in res.items() if k.startswith("current")), None)
    print(f"\nsaved as {version}")
    if now is None or res["new"] < now:
        store.use(version)
        print(f"{version} is now in use")
    else:
        print(f"{store.current()} stays in use: the new version is not better ({res['new']:.2f} against {now:.2f})")
    if res["new"] >= min(v for k, v in res.items() if k in ("constant guess", "health group only")):
        print("WARNING: the new model does not beat guessing, so it has not been shown to measure anything")
    if a.final:
        score(te, "test")


if __name__ == "__main__":
    main()
