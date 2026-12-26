"""Extract a whole dataset, locally or on Kaggle."""
from __future__ import annotations

import pickle
import subprocess
import sys
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

import cv2

from .datasets import config, fit_clock, items as find_items
from .extract import extract, extract_steady, load, save


def video_facts(path):
    """Size, frame rate and bit rate, to study compression. Nothing here identifies a person."""
    c = cv2.VideoCapture(str(path))
    w, h, fps, n = (c.get(k) for k in (cv2.CAP_PROP_FRAME_WIDTH, cv2.CAP_PROP_FRAME_HEIGHT, cv2.CAP_PROP_FPS, cv2.CAP_PROP_FRAME_COUNT))
    code = int(c.get(cv2.CAP_PROP_FOURCC))
    c.release()
    mbps = Path(path).stat().st_size * 8e-6 * fps / n if n > 0 and fps > 0 else None
    return {"width": int(w), "height": int(h), "mbps": mbps, "codec": "".join(chr(code >> 8 * i & 255) for i in range(4))}


def run_one(item, out, model, seconds=None, crop=48, track="old"):
    t0 = time.time()
    sig = extract_steady(item.video, model, seconds, crop)["steady"] if track == "steady" else extract(item.video, model, seconds, crop)
    labels, scale = (item.labels, 1.0) if seconds else fit_clock(item.labels, sig["t"][-1])
    facts = {} if str(item.video).lower().endswith(".avi") else video_facts(item.video)  # OpenCV can crash on UBFC's AVIs
    meta = save(out, sig, labels, {"dataset": item.dataset, "person": item.person, "video": item.name, "label_scale": scale, "track": track, **facts, **item.info})
    note = "" if scale == 1 else f", labels stretched x{scale:.3f}"
    return f"{meta['frames']} frames, {meta['fps']:.2f} fps, face in {meta['detected']:.0%}, {time.time() - t0:.0f} s{note}"


def isolated(*args):
    """One separate Python program per video: a crash inside OpenCV or FFmpeg then loses that video only.
    (multiprocessing is not used because it re-runs the caller's main script, which breaks under kmodal.)"""
    src = str(Path(__file__).resolve().parents[1])
    code = f"import sys, pickle; sys.path.insert(0, {src!r}); from fv2.jobs import run_one; print(run_one(*pickle.load(sys.stdin.buffer)))"
    r = subprocess.run([sys.executable, "-c", code], input=pickle.dumps(args), capture_output=True)
    if r.returncode:
        err = r.stderr.decode(errors="replace").strip().splitlines()
        raise RuntimeError(f"exit code {r.returncode}: {err[-1] if err else 'crashed without a message'}")
    return r.stdout.decode().strip().splitlines()[-1]


def run_dataset(dataset, root, out, model, jobs=4, seconds=None, crop=48, track="old", part=(0, 1)):
    """Finished videos are skipped. part = (k, n) does every n-th video, so n computers can share the work.
    -> number of failures"""
    items = find_items(dataset, root)[part[0]::part[1]]
    if config(dataset).get("private", True):
        crop = 0
    folder = Path(out) / dataset
    old, new = next(folder.glob("*.npz"), None), items[0].info.get("delivery")
    if old and new and load(old)["meta"].get("delivery", new) != new:
        raise RuntimeError(f"the files of {dataset!r} have changed, so person codes would no longer match. "
                           "Add the new delivery as its own dataset with a new settings file")
    if old and load(old)["meta"].get("track", "old") != track:
        raise RuntimeError(f"{folder} holds files made with a different face tracker; use an empty output folder")
    todo = [(i, folder / f"{i.name}.npz") for i in items]
    todo = [(i, p) for i, p in todo if not p.exists()]
    print(f"{dataset}: {len(items)} videos, {len(items) - len(todo)} already done", flush=True)
    failed = 0
    with ThreadPoolExecutor(jobs) as ex:
        futures = {ex.submit(isolated, i, p, model, seconds, crop, track): i for i, p in todo}
        for f in as_completed(futures):
            try:
                print(" ", futures[f].name, f.result(), flush=True)
            except Exception as e:
                failed += 1
                # file names can identify a patient, so keep them out of the log
                msg = str(e).replace(str(futures[f].video), "<video>").replace(futures[f].video.name, "<video>")
                print(" ", futures[f].name, "FAILED:", msg, flush=True)
    return failed
