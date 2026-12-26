"""Official metrics (MAE, RMSE, Pearson r, Bland-Altman) plus the SpO2 checks from docs/FINDINGS.md section 6."""
from __future__ import annotations

import numpy as np


def pearson(a, b):
    return float(np.corrcoef(a, b)[0, 1]) if len(a) > 2 and np.std(a) > 1e-9 and np.std(b) > 1e-9 else np.nan


def evaluate(est, ref, person, low=None):
    """`person_mae` weighs every person equally. With `low`, also the error where the reference is below it."""
    est, ref, person = np.asarray(est, float), np.asarray(ref, float), np.asarray(person)
    ok = np.isfinite(est) & np.isfinite(ref)
    est, ref, person = est[ok], ref[ok], person[ok]
    nan = float("nan")
    if not len(est):
        return {"n": 0, "people": 0, "mae": nan}
    e = est - ref
    sd = e.std(ddof=1) if len(e) > 1 else nan
    ids = np.unique(person)
    out = {"n": len(e), "people": len(ids), "mae": np.abs(e).mean(), "rmse": np.sqrt((e**2).mean()),
           "r": pearson(est, ref), "bias": e.mean(), "loa_low": e.mean() - 1.96 * sd, "loa_high": e.mean() + 1.96 * sd,
           "person_mae": np.mean([np.abs(e[person == p]).mean() for p in ids])}
    if low is not None:
        m = ref < low
        out["n_low"], out["mae_low"] = int(m.sum()), np.abs(e[m]).mean() if m.any() else nan
    return {k: float(v) if isinstance(v, np.floating) else v for k, v in out.items()}


def table(results):
    """results: {name: evaluate(...)} -> aligned text"""
    cols = list(dict.fromkeys(k for r in results.values() for k in r))
    rows = [["method", *cols]]
    for name, r in results.items():
        rows.append([name, *(f"{r[c]:.2f}" if isinstance(r.get(c), float) else str(r.get(c, "-")) for c in cols)])
    w = [max(len(r[i]) for r in rows) for i in range(len(rows[0]))]
    return "\n".join("  ".join(c.rjust(n) if i else c.ljust(n) for i, (c, n) in enumerate(zip(r, w))) for r in rows)


def balanced(est, y, low=95):
    """SpO2: average of the error on low readings and the error on normal ones, so guessing 98 does not win."""
    e = np.abs(np.asarray(est, float) - y)
    return float(np.mean([e[m].mean() for m in (y < low, y >= low) if m.any()]))


def gain(est, other, y, person, score=None, repeats=2000):
    """Score of `est` minus score of `other` (below 0 = est is better) with a 95% range from redrawing people."""
    est, other, y, person = np.asarray(est, float), np.asarray(other, float), np.asarray(y, float), np.asarray(person)
    score = score or (lambda e, r: float(np.abs(e - r).mean()))
    rows, rng = [np.flatnonzero(person == p) for p in np.unique(person)], np.random.default_rng(0)
    diff = lambda i: score(est[i], y[i]) - score(other[i], y[i])
    draws = [diff(np.concatenate([rows[k] for k in rng.integers(0, len(rows), len(rows))])) for _ in range(repeats)]
    return [float(diff(np.arange(len(y)))), *(float(v) for v in np.percentile(draws, (2.5, 97.5)))]
