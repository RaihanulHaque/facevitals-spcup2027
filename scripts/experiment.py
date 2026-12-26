#!/usr/bin/env python
"""Test an idea fairly on the shared data and save the result for the team.

    python scripts/experiment.py hr pulsenet --extra ubfc2 physdrive --max-miss 20 --name rahi-pulsenet-v1
    python scripts/experiment.py spo2 ridge --name rahi-ridge-v1
    python scripts/experiment.py hr pulsenet --set steps=3000 seeds=3

With --name it writes results/<hr or spo2>/<name>.json, which holds group totals only: commit that file."""
import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from fv2 import results  # noqa: E402
from fv2.data import SHARED  # noqa: E402
from fv2.experiment import run  # noqa: E402
from fv2.metrics import table  # noqa: E402
from fv2.models import get  # noqa: E402


def setting(text):
    k, _, v = text.partition("=")
    if not v:
        raise argparse.ArgumentTypeError("use name=number, for example steps=3000")
    return k, float(v) if "." in v or "e" in v else int(v)


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("target", choices=("hr", "spo2"))
    ap.add_argument("model", choices=list(get()))
    ap.add_argument("--name", help="yourname-idea, for example rahi-pulsenet-v1")
    ap.add_argument("--note", default="", help="one sentence for the team: what is new here?")
    ap.add_argument("--data", default="hospital", help="dataset that is scored")
    ap.add_argument("--extra", nargs="*", default=[], help="more training data, never scored")
    ap.add_argument("--set", nargs="*", type=setting, default=[], metavar="NAME=VALUE", help="model settings")
    ap.add_argument("--max-miss", type=float, help="do not train on videos where POS misses the heart rate by more bpm")
    ap.add_argument("--shared", default=str(SHARED))
    ap.add_argument("--results", default=str(ROOT / "results"))
    a = ap.parse_args()
    if a.max_miss and a.target != "hr":
        ap.error("--max-miss is only for hr")
    if a.name:
        results.new_path(a.results, a.target, a.name)  # complain about a bad name before training, not after
    card = run(a.target, get(a.model), a.data, a.extra, dict(a.set), a.max_miss, a.shared)
    print("\n" + table({a.model: card["scores"], **card["references"]}))
    d, lo, hi = card["gain_over_guess"]
    print(f"\nagainst the constant guess: {d:+.2f} (95% range {lo:+.2f} to {hi:+.2f}). "
          + ("Better than every simple guess." if results.beats_guessing(card) else "NOT shown to be better than guessing."))
    for q, s in card["by_quality"].items():
        print(f"  {q} quality ({s['n']} videos): {s['balanced' if a.target == 'spo2' else 'mae']:.2f}, constant guess {s['guess']:.2f}")
    if a.name:
        print("saved", results.save(a.results, a.name, card, ROOT, a.note))
