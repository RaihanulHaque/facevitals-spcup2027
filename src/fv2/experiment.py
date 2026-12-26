"""One fair test for every model. People are divided into five fixed groups; each group is estimated by a model
trained on the other four. Test people are never touched."""
from __future__ import annotations

import time

import numpy as np

from .baselines import group_guess
from .data import SHARED, examples
from .features import pos_rate
from .metrics import balanced, evaluate, gain
from .splits import PROTOCOL


def main_score(target):
    """The number that decides which result is better. Lower is better."""
    return balanced if target == "spo2" else (lambda e, y: float(np.abs(e - y).mean()))


def scores(est, y, person, target):
    s = evaluate(est, y, person, 95 if target == "spo2" else None)
    if target == "spo2":
        s["balanced"] = balanced(est, y)
    else:
        s["within5"] = float(np.mean(np.abs(est - y) <= 5))
    return {k: v if isinstance(v, int) else round(float(v), 3) if np.isfinite(v) else None for k, v in s.items()}


def run(target, model, data="hospital", extra=(), settings=None, max_miss=None, folder=SHARED, log=print):
    """-> card with group totals only, safe to share"""
    if target not in model.targets:
        raise ValueError(f"{model.name} cannot estimate {target}; it can do: {', '.join(model.targets)}")
    t0 = time.time()
    rows, add = ([v for n in names for v in examples(n, target, folder) if v["split"] != "test"] for names in ([data], extra))
    for v in rows + add:
        v["in"] = model.prepare(v)
        v["use"] = not max_miss or abs(pos_rate(v) - v["y"]) <= max_miss  # for training only; every video is scored
    y, person, fold = (np.array([v[k] for v in rows]) for k in ("y", "person", "fold"))
    ill, est, guess = np.array([bool(v["abnormal"]) for v in rows]), np.empty(len(y)), np.empty(len(y))
    log(f"{len(rows)} videos, {len(set(person))} people, {len(add)} extra training examples")
    for f in np.unique(fold):
        te = fold == f
        train = [v for v in rows if v["fold"] != f and v["use"]] + [v for v in add if v["use"]]
        m = model(**(settings or {})).fit([v["in"] for v in train], np.array([v["y"] for v in train]),
                                          weight=np.array([1.0 if v["one_reading"] else 0.5 for v in train]))
        guess[te], est[te] = np.median(y[~te]), m.predict([v["in"] for v in rows if v["fold"] == f])
        log(f"group {f + 1} of 5: error {np.abs(est - y)[te].mean():.2f}, constant guess {np.abs(guess - y)[te].mean():.2f}")
    refs = {"constant guess": scores(guess, y, person, target)}
    if target == "spo2" and 0 < ill.sum() < len(ill):
        refs["health group only"] = scores(group_guess(person, y, ill), y, person, target)
    by_quality = {}
    for q in ("high", "medium"):
        g = np.array([v.get("quality") == q for v in rows])
        if g.sum() >= 10 and not g.all():
            by_quality[q] = {**scores(est[g], y[g], person[g], target), "guess": round(float(main_score(target)(guess[g], y[g])), 3)}
    return {"target": target, "protocol": PROTOCOL, "data": data, "extra": list(extra), "model": model.name, "features": model.features,
            "settings": settings or {}, "max_miss": max_miss, "weights": getattr(m, "weights", None), "minutes": round((time.time() - t0) / 60, 1),
            "scores": scores(est, y, person, target), "references": refs, "by_quality": by_quality,
            "gain_over_guess": [round(v, 3) for v in gain(est, guess, y, person, main_score(target))]}
