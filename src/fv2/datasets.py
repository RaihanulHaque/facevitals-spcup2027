"""Find videos and read their reference signals. Every loader yields the same Item.

To add a dataset, copy configs/TEMPLATE.toml. Python is needed only for unusual file formats."""
from __future__ import annotations

import hashlib
import re
import tomllib
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import pandas as pd


@dataclass
class Item:
    dataset: str
    person: str  # splits are made on (dataset, person), never on videos
    name: str
    video: Path
    labels: dict = field(default_factory=dict)
    info: dict = field(default_factory=dict)  # group facts for fairness checks; never anything identifying


def _valid(t, x, lo, hi):
    ok = np.isfinite(x) & (x >= lo) & (x <= hi)
    return t[ok], x[ok]


def _labels(hr_t=None, hr=None, spo2_t=None, spo2=None, ppg_t=None, ppg=None):
    out = {}
    if hr is not None:
        out["hr_t"], out["hr"] = _valid(np.asarray(hr_t, float), np.asarray(hr, float), 30, 240)
    if spo2 is not None:
        out["spo2_t"], out["spo2"] = _valid(np.asarray(spo2_t, float), np.asarray(spo2, float), 50, 100)
    if ppg is not None:
        out["ppg_t"], out["ppg"] = np.asarray(ppg_t, float), np.asarray(ppg, float)
    return out


def _ubfc(root, gt_name):
    """Both layouts: <name>/<gt_name> next to vid.avi, and the flattened <name>__<gt_name>, <name>__vid.avi."""
    for gt in sorted(Path(root).rglob("*" + gt_name)):
        if gt.name == gt_name:
            yield gt.parent.name, gt, gt.parent / "vid.avi"
        elif gt.name.endswith("__" + gt_name):
            name = gt.name[: -len("__" + gt_name)]
            yield name, gt, gt.with_name(name + "__vid.avi")


def ubfc1(root):
    """gtdump.xmp columns: time (ms), HR, SpO2, PPG."""
    for name, gt, video in _ubfc(root, "gtdump.xmp"):
        a = pd.read_csv(gt, header=None).apply(pd.to_numeric, errors="coerce").to_numpy(float)
        t = (a[:, 0] - a[0, 0]) / 1000
        yield Item("ubfc1", name, name, video, _labels(t, a[:, 1], t, a[:, 2], t, a[:, 3]))


def ubfc2(root):
    """ground_truth.txt rows: PPG, HR, time (s). No SpO2."""
    for name, gt, video in _ubfc(root, "ground_truth.txt"):
        ppg, hr, t = np.loadtxt(gt, ndmin=2)[:3]
        t = t - t[0]
        yield Item("ubfc2", name, name, video, _labels(t, hr, ppg_t=t, ppg=ppg))


def physdrive(root):
    """index.csv, videos/<id>.mp4, labels/<id>.csv with one HR, SPO2 and BVP value per video frame."""
    for index in sorted(Path(root).rglob("index.csv")):
        for r in pd.read_csv(index, dtype={"id": str, "subject": str}).itertuples():
            d = pd.read_csv(index.parent / "labels" / f"{r.id}.csv")
            t = np.arange(len(d)) / float(r.fps)
            yield Item("physdrive", r.subject, f"{r.id}_{r.category}", index.parent / "videos" / f"{r.id}.mp4",
                       _labels(t, d["HR"], t, d["SPO2"], t, d["BVP"]))


def scamps(root):
    """Synthetic clips written by the Round 1 repo's scamps_to_video.py: X.avi, X_ref.csv, X_ref_ppg.csv."""
    for ref in sorted(Path(root).glob("*_ref.csv")):
        name = ref.name[: -len("_ref.csv")]
        hr = np.loadtxt(ref, delimiter=",", skiprows=1, ndmin=2)
        ppg = np.loadtxt(ref.with_name(name + "_ref_ppg.csv"), delimiter=",", skiprows=1, ndmin=2)
        yield Item("scamps", name, name, ref.with_name(name + ".avi"),
                   _labels(hr[:, 0], hr[:, 1], ppg_t=ppg[:, 0], ppg=ppg[:, 1]))


def _number(x):
    m = re.search(r"\d+(?:\.\d+)?", str(x))
    return float(m[0]) if m else np.nan


def _code(text):
    return hashlib.sha256(text.encode()).hexdigest()


def _info(row, rule):
    raw = "" if pd.isna(row[rule["column"]]) else str(row[rule["column"]]).strip()
    if "equals" in rule:
        return raw.lower() == rule["equals"].lower()
    if "starts" in rule:
        return raw.lower().startswith(rule["starts"].lower())
    if "pattern" in rule:
        m = re.search(rule["pattern"], raw)
        return m[1] if m else rule.get("otherwise")
    return raw or None


def _readings(path, cols):
    d = pd.read_csv(path)
    get = lambda k: pd.to_numeric(d[cols[k]], errors="coerce").to_numpy(float) if k in cols else None
    t = get("time")
    return _labels(t, get("hr"), t, get("spo2"), t, get("ppg"))


def sheet(root, name, cfg):
    """Any dataset described by a table with one row per video; see configs/TEMPLATE.toml.

    With private = true, names, IDs and file names never leave this function. People become P001, P002, ...
    in the order of a hash, so the numbers are the same on every run and say nothing about the person."""
    root, cols, private = Path(root), cfg["columns"], cfg.get("private", True)
    found = sorted(root.rglob(cfg["sheet"]))
    if not found:
        raise FileNotFoundError(f"{cfg['sheet']} not found")
    table = pd.read_csv(found[0], encoding="utf-8-sig", dtype=str)
    wanted = [v for k, v in cols.items() if k != "person_backup_pattern"] + [r["column"] for r in cfg.get("info", {}).values()]
    missing = sorted(set(wanted) - set(table.columns))
    if missing:
        raise KeyError(f"the sheet has no column {missing}; fix [columns] or [info] in {name}.toml")
    files = {p.name.lower(): p for p in sorted(root.rglob("*")) if p.is_file()}
    find = lambda x: files.get(Path(str(x).strip()).name.lower())
    table = table[table[cols["video"]].notna()].drop_duplicates(cols["video"])
    rows = []
    for r in table.to_dict("records"):
        video = find(r[cols["video"]])
        if video is None:
            continue
        who = re.sub(cfg.get("person_ignore", r"[\W_]"), "", str(r[cols["person"]]).lower()) if isinstance(r[cols["person"]], str) else ""
        if not who and "person_backup" in cols:
            m = re.search(cols.get("person_backup_pattern", ".+"), str(r[cols["person_backup"]]))
            who = m[0] if m else ""
        rows.append((_code(who or str(r[cols["video"]])), _code(video.name), video, r))
    rows.sort(key=lambda x: x[:2])
    people = {h: f"P{i + 1:03d}" for i, h in enumerate(dict.fromkeys(x[0] for x in rows))}
    delivery = _code("".join(x[0] + x[1] for x in rows))[:16]
    seen = {}
    for h, _, video, r in rows:
        pid = people[h] if private else str(r[cols["person"]])
        seen[pid] = seen.get(pid, 0) + 1
        if "readings" in cols:
            f = find(r[cols["readings"]])
            labels, spot = (_readings(f, cfg["readings"]) if f else {}), False
        else:
            one = lambda k: [_number(r[cols[k]])] if k in cols else None
            labels, spot = _labels([0.0], one("hr"), [0.0], one("spo2")), True
        info = {k: _info(r, rule) for k, rule in cfg.get("info", {}).items()}
        if "age" in cols:
            age = _number(r[cols["age"]])
            info["age60"] = bool(age >= 60) if np.isfinite(age) else None
        yield Item(name, pid, f"{pid}_{seen[pid]}", video, labels, {**info, "spot": spot, "delivery": delivery})


# ---------------------------------------------------------------- one settings file per dataset
CONFIGS = Path(__file__).with_name("configs")
LOADERS = {"ubfc1": ubfc1, "ubfc2": ubfc2, "physdrive": physdrive, "scamps": scamps}  # special file formats


def names():
    return sorted(p.stem for p in CONFIGS.glob("*.toml") if p.stem != "TEMPLATE")


def config(name):
    path = CONFIGS / f"{name}.toml"
    if name == "TEMPLATE" or not path.exists():
        raise KeyError(f"unknown dataset {name!r}; available: {names()}. To add one, copy configs/TEMPLATE.toml")
    cfg = tomllib.loads(path.read_text(encoding="utf-8"))
    if cfg.get("private", True) and not cfg.get("approval", "").strip():
        raise PermissionError(f"{name}.toml: write the ethics approval in 'approval' before using private data")
    return cfg


def items(name, root):
    cfg = config(name)
    found = list(sheet(root, name, cfg) if cfg["loader"] == "sheet" else LOADERS[cfg["loader"]](root))
    if not found:
        raise FileNotFoundError(f"no {name} videos found")
    return found


def fit_clock(labels, video_seconds):
    """Label and video clocks should span the same time. If they differ by over 5%, stretch the labels
    (as in Round 1). -> (labels, scale); scale is 1 when nothing was changed."""
    span = max((labels[k][-1] for k in ("ppg_t", "hr_t") if len(labels.get(k, ()))), default=0)
    if span <= 0 or abs(span - video_seconds) <= 0.05 * video_seconds:
        return labels, 1.0
    scale = video_seconds / span
    return {k: v * scale if k.endswith("_t") else v for k, v in labels.items()}, float(scale)
