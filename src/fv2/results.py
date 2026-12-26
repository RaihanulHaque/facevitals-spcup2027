"""Shared results: one small JSON file per experiment, so two people never edit the same file in Git."""
from __future__ import annotations

import json
import re
import subprocess
from datetime import date
from pathlib import Path

NAME = re.compile(r"[a-z0-9]+(-[a-z0-9.]+)+")
FIELDS = {"name", "date", "code", "note", "target", "protocol", "data", "extra", "model", "features", "settings", "max_miss",
          "weights", "minutes", "scores", "references", "gain_over_guess", "by_quality"}


def code_version(root):
    """Short commit id, with '+changes' if the code has uncommitted edits."""
    git = lambda *a: subprocess.run(["git", "-C", str(root), *a], capture_output=True, text=True).stdout.strip()
    return (git("rev-parse", "--short", "HEAD") or "unknown") + ("+changes" if git("status", "--porcelain", "--", "src", "scripts") else "")


def problems(card):
    """Why a result file may not be shared (an empty list means it is fine)."""
    bad = [f"unknown field {k!r}" for k in sorted(set(card) - FIELDS)]
    text = json.dumps(card)
    if re.search(r"\bP\d{3}\b", text):
        bad.append("contains a person code")

    def walk(v, path):
        if isinstance(v, dict):
            for k, x in v.items():
                walk(x, f"{path}.{k}")
        elif isinstance(v, list) and len(v) > 10:
            bad.append(f"{path} is a long list, which looks like per-person values")
    walk(card, "card")
    return bad


def new_path(folder, target, name):
    if not NAME.fullmatch(name):
        raise ValueError("use a name like rahi-pulsenet-v1: your name, a dash, then the idea; small letters")
    path = Path(folder) / target / f"{name}.json"
    if path.exists():
        raise FileExistsError(f"{path} exists. Results are never overwritten: choose a new name")
    return path


def save(folder, name, card, root, note=""):
    path = new_path(folder, card["target"], name)
    card = {"name": name, "date": str(date.today()), "code": code_version(root), "note": note, **card}
    if problems(card):
        raise ValueError("; ".join(problems(card)))
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(card, indent=1) + "\n")
    return path


def beats_guessing(card):
    """Clearly better than the constant guess, and no worse than any other simple guess."""
    key = "balanced" if card["target"] == "spo2" else "mae"
    return card["gain_over_guess"][2] < 0 and all(card["scores"][key] < r[key] for r in card["references"].values())


def read(folder, target):
    return [json.loads(p.read_text()) for p in sorted((Path(folder) / target).glob("*.json"))]
