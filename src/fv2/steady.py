"""Steadier face position, worked out for the whole video before any colour is measured.

The detector shakes by a few pixels between frames, which moves the blocks over the skin and looks like colour
change. Here small points on the face are followed from frame to frame (precise, but drifts slowly) and the
detector only corrects the slow drift (no drift, but shaky)."""
from __future__ import annotations

import cv2
import numpy as np
from scipy.ndimage import gaussian_filter1d

from .extract import MAX_MISS_SEC, FaceTracker, read_frames

WIDTH = 640  # points are followed on a copy of this width
DRIFT_SEC, SMOOTH_SEC = 1.0, 0.3


def smooth(t, x, sec, ok=None):
    """Gaussian average over time, looking both ways; frames with ok = False do not count."""
    ok = np.ones(len(x), bool) if ok is None else ok
    s = sec / max(float(np.median(np.diff(t))) if len(t) > 1 else 1 / 30, 1e-3)
    w = gaussian_filter1d(ok.astype(float), s, mode="constant", truncate=6)
    y = gaussian_filter1d(np.where(ok[:, None], x, 0.0), s, axis=0, mode="constant", truncate=6)
    return y / np.maximum(w, 1e-12)[:, None]


def _seed(gray, box):
    x, y, w, h = box
    m = np.zeros(gray.shape, np.uint8)
    cv2.ellipse(m, (int(x + w / 2), int(y + 0.45 * h)), (max(int(0.42 * w), 1), max(int(0.42 * h), 1)), 0, 0, 360, 255, -1)
    return cv2.goodFeaturesToTrack(gray, 150, 0.005, max(w / 25, 2), mask=m)


def _step(prev, gray, pts):
    """Movement between two frames as a 2x3 shift + turn + zoom, and the points that agree with it."""
    if pts is None or len(pts) < 12:
        return None, None
    opt = dict(winSize=(21, 21), maxLevel=3)
    a, ok1, _ = cv2.calcOpticalFlowPyrLK(prev, gray, pts, None, **opt)
    b, ok2, _ = cv2.calcOpticalFlowPyrLK(gray, prev, a, None, **opt)
    good = (ok1[:, 0] > 0) & (ok2[:, 0] > 0) & (np.abs(b - pts).max((1, 2)) < 0.5)
    if good.sum() < 12:
        return None, None
    m, inl = cv2.estimateAffinePartial2D(pts[good], a[good], method=cv2.RANSAC, ransacReprojThreshold=0.7, confidence=0.995)
    if m is None or inl.sum() < 10 or abs(np.hypot(m[0, 0], m[1, 0]) - 1) > 0.15:
        return None, None
    return m, a[good][inl[:, 0] > 0]


def paths(video, model, max_seconds=None, transform=None):
    """-> dict: t (T,), detected (T,), boxes (list), and landmark paths (T,8) 'old', 'smooth', 'steady'.
    Rows are NaN where no face was seen for longer than MAX_MISS_SEC."""
    tracker, T, found, boxes, old, raw, moves = None, [], [], [], [], [], []
    prev = pts = None
    for i, (t, frame) in enumerate(read_frames(video, max_seconds)):
        if transform is not None:
            frame = transform(frame, i)
        if tracker is None:
            tracker, last = FaceTracker(frame.shape[1], frame.shape[0], model), -np.inf
            k = min(1.0, WIDTH / frame.shape[1])
        lm, ok, bx = tracker(frame)
        if ok:
            last = t
        elif t - last > MAX_MISS_SEC:
            tracker.hist.clear()
            lm = None
        gray = cv2.cvtColor(cv2.resize(frame, None, fx=k, fy=k, interpolation=cv2.INTER_AREA), cv2.COLOR_BGR2GRAY)
        m = None
        if lm is not None and prev is not None:
            m, pts = _step(prev, gray, pts)
        if lm is None:
            pts = None
        elif pts is None or len(pts) < 60 or i % 15 == 0:
            pts = _seed(gray, lm[4:8] * k)
        prev = gray
        if m is not None:
            m = m.copy()
            m[:, 2] /= k
        T.append(t), found.append(ok), boxes.append(bx), moves.append(m)
        old.append(np.full(8, np.nan) if lm is None else lm)
        raw.append(tracker.hist[-1] if ok else np.full(8, np.nan))
    if not T:
        raise OSError(f"no frames in {video}")
    t, found, old, raw = np.array(T), np.array(found), np.array(old), np.array(raw)
    t = t - t[0]
    sm, st = np.full_like(old, np.nan), np.full_like(old, np.nan)
    seen = np.isfinite(old[:, 0])
    edge = np.flatnonzero(np.diff(np.r_[0, seen.astype(int), 0]))
    for a, b in edge.reshape(-1, 2):
        sm[a:b] = smooth(t[a:b], raw[a:b], SMOOTH_SEC, found[a:b])
        st[a:b] = sm[a:b]
        cuts = [a, *(j for j in range(a + 1, b) if moves[j] is None), b]
        for c, e in zip(cuts, cuts[1:]):  # between cuts the points were followed without a break
            if e - c < 5 or not found[c:e].any():
                continue
            p = np.empty((e - c, 4))
            p[0] = sm[c, :4]
            for j in range(c + 1, e):
                q = p[j - c - 1].reshape(2, 2)
                p[j - c] = (q @ moves[j][:, :2].T + moves[j][:, 2]).ravel()
            ok = found[c:e]
            st[c:e, :4] = p + smooth(t[c:e], np.nan_to_num(raw[c:e, :4]) - p, DRIFT_SEC, ok)
    return {"t": t, "detected": found, "boxes": boxes, "old": old, "smooth": sm, "steady": st,
            "followed": float(np.mean([m is not None for m in moves[1:]])) if len(moves) > 1 else 0.0}
