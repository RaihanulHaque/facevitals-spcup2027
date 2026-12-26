#!/usr/bin/env python
"""Stop private files from reaching this public repo. Runs before every commit (see .githooks) and on GitHub.

    python scripts/privacy_check.py            files about to be committed
    python scripts/privacy_check.py --all      every file Git already tracks"""
import json
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from fv2.results import problems  # noqa: E402

TEXT = {".py", ".md", ".toml", ".yml", ".yaml", ".json", ".txt", ".cfg", ".m", ".tex", ".bib", ".sh"}
NAMES = {".gitignore", ".gitkeep", "pre-commit", "LICENSE"}
LIMIT = 300_000  # bytes


def check(paths, read):
    """read(path) -> bytes. -> list of problems"""
    bad = []
    for p in paths:
        q = Path(p)
        if q.suffix.lower() not in TEXT and q.name not in NAMES:
            bad.append(f"{p}: this file type is not allowed (videos, images, tables, signals and weights stay private)")
            continue
        body = read(p)
        if len(body) > LIMIT:
            bad.append(f"{p}: larger than {LIMIT // 1000} KB")
        if q.suffix == ".json":
            if q.parts[0] != "results":
                bad.append(f"{p}: JSON files are allowed only in results/")
                continue
            try:
                bad += [f"{p}: {x}" for x in problems(json.loads(body))]
            except ValueError:
                bad.append(f"{p}: not a valid result file")
        if q.suffix == ".ipynb":
            bad.append(f"{p}: notebooks can hide patient data in their output")
    return bad


def git(*a):
    return subprocess.run(["git", "-C", str(ROOT), *a], capture_output=True, check=True).stdout


if __name__ == "__main__":
    every = "--all" in sys.argv
    names = git("ls-files", "-z") if every else git("diff", "--cached", "--name-only", "--diff-filter=ACMR", "-z")
    found = check([n for n in names.decode().split("\0") if n], lambda p: git("show", f":{p}"))
    if found:
        print("STOPPED: these files must not go to the public repo\n" + "\n".join("- " + x for x in found))
        sys.exit(1)
    print("privacy check passed")
