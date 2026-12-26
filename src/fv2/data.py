"""The shared, ready-to-train data. One person preprocesses; everybody trains on the same files.

    from fv2.data import load
    for v in load("hospital"):
        v["x"]      (frames, 26, 3)  red, green, blue of 25 face squares + the background (last), 30 frames a second,
                    raw levels 0-255: do not min-max scale them for SpO2
        v["hr"]     (frames,)  heart rate for every frame, NaN if unknown
        v["spo2"]   (frames,)  oxygen for every frame, NaN if unknown
        v["one_reading"]       True: the video had a single reading, repeated for every frame
        v["quality"]           "high" (8 Mbps or more), "medium" (5 to 8), None if the bit rate is not known
        v["person"], v["video"], v["split"] (train/val/test), v["fold"] (0-4), v["skin"], v["light"], ..."""
from __future__ import annotations

import csv
import json
import warnings
from pathlib import Path

import numpy as np

from .baselines import uniform
from .datasets import config
from .extract import load as load_signals
from .splits import fold_of, split_of

FPS, WIN = 30, 300  # WIN: frames in 10 s
MIN_MBPS, HIGH_MBPS = 5.0, 8.0  # 5 is the contest's own baseline; from 8 the pulse was clearly visible
SHARED = Path(__file__).resolve().parents[2] / "shared"
INFO = ("abnormal", "skin", "light", "age60", "resting", "mbps")


def face_blocks(d, mask="adaptive"):
    """Extracted signals -> (times, colours (T, 26, 3)) on an even 30 fps clock, or a reason why not."""
    if np.mean(d["detected"]) < 0.9:
        return "face missing too often"
    k = d["meta"]["masks"].index(mask)
    n = d["count"][:, k].astype(float)[..., None]
    s = np.nan_to_num(d["mean"][:, k].astype(float)) * n
    group = lambda a: a.reshape(len(a), 5, 2, 5, 2, -1).sum((2, 4)).reshape(len(a), 25, -1)
    s, n = group(s), group(n)
    whole = s.sum(1, keepdims=True) / np.maximum(n.sum(1, keepdims=True), 1)
    whole[n.sum((1, 2)) == 0] = np.nan
    face = np.where(n > 0, s / np.maximum(n, 1), whole)  # an empty square copies the whole face
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)  # frames without any background
        bg = np.nanmean(np.where(d["bg_mean"] > 0, d["bg_mean"], np.nan), 1, keepdims=True)
    x = np.concatenate([face, np.where(np.isfinite(bg), bg, 1.0)], 1)
    t, u, ok = uniform(d["t"], x.reshape(len(x), -1), FPS)
    if len(u) < WIN:
        return "shorter than 10 seconds"
    if ok.mean() <= 0.9:
        return "too many missing frames"
    return t, u.reshape(-1, 26, 3).astype(np.float32)


def every_frame(t, label_t, label, longest_gap=5.0):
    """A reading for every frame. Several readings: a straight line between neighbours, but not across a gap
    longer than `longest_gap` seconds. One reading: that value everywhere, because there is nothing to
    interpolate between. None: NaN."""
    if len(label) < 2:
        return np.full(len(t), label[0] if len(label) else np.nan, np.float32)
    out = np.interp(t, label_t, label, left=np.nan, right=np.nan)
    j = np.clip(np.searchsorted(label_t, t), 1, len(label_t) - 1)
    out[label_t[j] - label_t[j - 1] > longest_gap] = np.nan
    return out.astype(np.float32)


def build(cache, name, min_mbps=MIN_MBPS):
    """-> (videos, {reason: number left out}). Heavily compressed videos are left out; see docs/FINDINGS.md."""
    folder, role, out, left = Path(cache) / name, config(name).get("role"), [], {}
    facts = {}
    if (folder / "facts.csv").exists():
        with open(folder / "facts.csv") as f:
            facts = {r["name"]: float(r["mbps"]) for r in csv.DictReader(f)}
    for f in sorted(folder.glob("*.npz")):
        if f.name.endswith(".tmp.npz"):
            continue
        d = load_signals(f)
        m = d["meta"]
        m["mbps"] = m.get("mbps") or facts.get(f.stem)
        if m["mbps"] is not None and m["mbps"] < min_mbps:
            r = f"compressed (below {min_mbps:g} Mbps)"
        else:
            r = face_blocks(d)
        if isinstance(r, str):
            left[r] = left.get(r, 0) + 1
            continue
        who = f"{name}/{m['person']}"
        out.append({"x": r[1], "hr": every_frame(r[0], d["hr_t"], d["hr"]), "spo2": every_frame(r[0], d["spo2_t"], d["spo2"]),
                    "one_reading": max(len(d["hr"]), len(d["spo2"])) == 1, "person": who, "video": f"{name}/{f.stem}",
                    "split": split_of(name, m["person"], role), "fold": fold_of(who), **{k: m.get(k) for k in INFO},
                    "quality": None if m["mbps"] is None else "high" if m["mbps"] >= HIGH_MBPS else "medium"})
    return out, left


def save(videos, name, folder=SHARED):
    """All videos of a dataset in one file: arrays joined end to end, plus a small table saying which part is whose."""
    folder = Path(folder)
    folder.mkdir(parents=True, exist_ok=True)
    table = [{**{k: v for k, v in d.items() if k not in ("x", "hr", "spo2")}, "frames": len(d["x"])} for d in videos]
    np.savez_compressed(folder / f"{name}.npz", table=json.dumps(table), **{k: np.concatenate([d[k] for d in videos]) for k in ("x", "hr", "spo2")})
    return folder / f"{name}.npz"


def load(name, folder=SHARED):
    path = Path(folder) / f"{name}.npz"
    if not path.exists():
        raise FileNotFoundError(f"{path} is missing. Get the shared folder from the team (see README.md)")
    with np.load(path) as z:
        x, hr, spo2, table = z["x"], z["hr"], z["spo2"], json.loads(str(z["table"]))
    out, a = [], 0
    for t in table:
        b = a + t.pop("frames")
        out.append({"x": x[a:b], "hr": hr[a:b], "spo2": spo2[a:b], **t})
        a = b
    return out


def examples(name, target, folder=SHARED, seconds=30):
    """Videos with one average reading `y` each. Long recordings are cut into 30 s pieces, each with its own reading."""
    for v in load(name, folder):
        n = len(v["x"]) if v["one_reading"] else seconds * FPS
        for a in range(0, len(v["x"]) - n + 1, n):
            y = v[target][a:a + n]
            if np.isfinite(y).mean() > 0.7:
                yield {**v, "x": v["x"][a:a + n], "y": float(np.nanmean(y))}
