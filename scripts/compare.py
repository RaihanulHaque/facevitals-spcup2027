#!/usr/bin/env python
"""Show everybody's results, best first.

    python scripts/compare.py"""
import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from fv2 import results  # noqa: E402


def show(cards, target):
    key = "balanced" if target == "spo2" else "mae"
    num = lambda v: "-" if v is None else f"{v:.2f}"
    high = lambda c: f"{c['by_quality']['high'][key]:.2f} ({c['by_quality']['high']['guess']:.2f})" if "high" in c.get("by_quality", {}) else "-"
    for group in sorted({(c["data"], c["protocol"], c["scores"]["n"]) for c in cards}):
        same = sorted((c for c in cards if (c["data"], c["protocol"], c["scores"]["n"]) == group), key=lambda c: c["scores"][key])
        rows = [["result", "score", "8+ Mbps only (guess)", "r", "against guess (95% range)", "beats every guess", "note"]]
        for c in same:
            d, lo, hi = c["gain_over_guess"]
            rows.append([c["name"], num(c["scores"][key]), high(c), num(c["scores"]["r"]), f"{d:+.2f} ({lo:+.2f} to {hi:+.2f})", "yes" if results.beats_guessing(c) else "no", c["note"][:70]])
        rows += [[f"[{n}]", num(v[key]), "", num(v["r"]), "", "", ""] for n, v in same[0]["references"].items()]
        w = [max(len(r[i]) for r in rows) for i in range(len(rows[0]))]
        print(f"\n{target.upper()} on {group[0]}, {group[2]} videos (lower score is better)")
        print("\n".join("  ".join(c.ljust(n) for c, n in zip(r, w)).rstrip() for r in rows))


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--results", default=str(ROOT / "results"))
    a = ap.parse_args()
    for t in ("hr", "spo2"):
        found = results.read(a.results, t)
        show(found, t) if found else print(f"\nno {t} results yet")
