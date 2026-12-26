#!/usr/bin/env python
"""Extract v2 signals for a dataset. Finished videos are skipped, so it is safe to re-run.

    python scripts/extract.py ubfc1 /path/to/DATASET_1 --jobs 4
"""
import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from fv2.datasets import names  # noqa: E402
from fv2.jobs import run_dataset  # noqa: E402

if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("dataset", choices=names())
    ap.add_argument("root")
    ap.add_argument("--out", default=str(ROOT / "cache"))
    ap.add_argument("--model", default=str(ROOT / "models/face_detection_yunet_2023mar.onnx"))
    ap.add_argument("--jobs", type=int, default=4)
    ap.add_argument("--seconds", type=float, help="only the first N seconds of each video")
    ap.add_argument("--crop", type=int, default=48, help="face crop size, 0 to leave it out")
    a = ap.parse_args()
    sys.exit(bool(run_dataset(a.dataset, a.root, a.out, a.model, a.jobs, a.seconds, a.crop)))
