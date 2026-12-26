"""Check a dataset before using it. Returns totals only: no names, file names or per-person rows."""
from __future__ import annotations

from collections import Counter

import numpy as np

from .datasets import config, items as find_items


def report(name, root):
    cfg, found = config(name), find_items(name, root)
    first = lambda i, k: float(np.median(i.labels[k])) if len(i.labels.get(k, ())) else np.nan
    hr, s = (np.array([first(i, k) for i in found]) for k in ("hr", "spo2"))
    person = np.array([i.person for i in found])
    ok, low = np.isfinite(s), s < 95
    out = {"dataset": name, "private": cfg.get("private", True), "videos": len(found), "people": len(set(person)),
           "with HR": int(np.isfinite(hr).sum()), "with SpO2": int(ok.sum()), "people with SpO2": len(set(person[ok])),
           "people below 95%": len(set(person[low])), "videos below 95%": int(low.sum()),
           "SpO2 range": [float(s[ok].min()), float(s[ok].max())] if ok.any() else None,
           "one reading per video": sum(bool(i.info.get("spot")) for i in found),
           "groups": {k: dict(Counter(str(i.info[k]) for i in found)) for k in found[0].info if k not in ("spot", "delivery")}}
    warn = []
    gone = sum(not i.video.exists() for i in found)
    if gone:
        warn.append(f"{gone} video files are missing")
    if out["with SpO2"] < len(found):
        warn.append(f"{len(found) - out['with SpO2']} videos have no usable SpO2 reading (missing, or outside 50-100)")
    if out["with HR"] < len(found):
        warn.append(f"{len(found) - out['with HR']} videos have no usable HR reading (missing, or outside 30-240)")
    if ok.any() and out["people below 95%"] < 10:
        warn.append("fewer than 10 people below 95%: too few to show that low oxygen is detected")
    if out["one reading per video"]:
        warn.append("only one reading per video; readings saved throughout each video are more useful")
    ill = np.array([bool(i.info.get("abnormal")) for i in found])
    if low.any() and ill.any() and low[ill].sum() >= 0.8 * low.sum():
        warn.append(f"{low[ill].sum()} of {low.sum()} low readings are in the 'abnormal' group: a model could learn who looks ill")
    return out, warn


def show(name, root):
    out, warn = report(name, root)
    text = [f"{k}: {v}" for k, v in out.items()] + ["", "Warnings:" if warn else "No warnings."] + [f"- {w}" for w in warn]
    return "\n".join(text)
