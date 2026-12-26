"""Extractor v2: face video -> raw colour statistics, one .npz per video, same format for every dataset.

Differences from the Round 1 extractor:
- frames are used at native size and native timing; nothing is resampled or min-max scaled
- 10 x 10 blocks (every 2 x 2 group is exactly one Round 1 block)
- three skin masks, stored side by side (see MASKS)
- mean, spread and pixel count per block, a background signal, and the fraction of clipped pixels

Arrays in the .npz (T frames, M masks, B = GRID * GRID blocks, colours in R, G, B order, 0-255):
  t (T,)               seconds from the first frame
  mean, std (T,M,B,3)  NaN where the block has no pixels
  count (T,M,B)        pixels used
  clipped (T,B)        fraction of pixels with any channel <= 2 or >= 253
  bg_mean, bg_std (T,2,3)  left and right background; NaN if hidden
  landmarks (T,8)      smoothed left eye xy, right eye xy, box xywh
  detected (T,)        face found in this frame (otherwise the last position is reused)
  crop (T,S,S,3)       small eye-levelled face crop, uint8 (only if crop_size > 0)
  hr_t, hr, spo2_t, spo2, ppg_t, ppg   reference signals on their own clocks (may be empty)
  meta                 JSON text: dataset, person, video, fps, grid, masks, ...
"""
from __future__ import annotations

import json
import os
import re
import shutil
import subprocess
from collections import deque
from pathlib import Path

import cv2
import numpy as np

GRID = 10
MASKS = ("geometric", "ycrcb", "adaptive")
ROI_W, ROI_TOP, ROI_BOT = 2.0, 0.8, 1.8  # in eye distances, as in Round 1
DET_WIDTH, SMOOTH_N = 320, 5
MAX_MISS_SEC = 1.0  # after this long without a face, stop reusing the last position


class FaceTracker:
    """Largest face first, then whichever detection stays closest to it."""

    def __init__(self, w: int, h: int, model: str):
        self.scale = min(1.0, DET_WIDTH / w)
        self.size = (round(w * self.scale), round(h * self.scale))
        self.det = cv2.FaceDetectorYN.create(str(model), "", self.size, 0.6, 0.3, 5000)
        self.hist: deque = deque(maxlen=SMOOTH_N)

    def __call__(self, frame):
        """-> (smoothed landmarks or None, detected, all face boxes xywh)"""
        small = cv2.resize(frame, self.size, interpolation=cv2.INTER_AREA)
        level = float(small.mean())
        if level < 70:  # brighten for the detector only
            small = cv2.convertScaleAbs(small, alpha=min(110 / max(level, 1), 20))
            small = cv2.GaussianBlur(small, (5, 5), 0)
        _, faces = self.det.detect(small)
        if faces is None or len(faces) == 0:
            return self._mean(), False, np.zeros((0, 4))
        boxes = faces[:, :4] / self.scale
        eyes = faces[:, 4:8] / self.scale
        if self.hist:
            last = self.hist[-1]
            centre = last[4:6] + last[6:8] / 2
            dist = np.linalg.norm(boxes[:, :2] + boxes[:, 2:] / 2 - centre, axis=1)
            k = int(dist.argmin())
            if dist[k] > last[6]:  # more than one face width away: a different person
                return self._mean(), False, boxes
        else:
            k = int((boxes[:, 2] * boxes[:, 3]).argmax())
        a, b = eyes[k, :2], eyes[k, 2:]
        if a[0] > b[0]:
            a, b = b, a
        self.hist.append(np.r_[a, b, boxes[k]])
        return self._mean(), True, boxes

    def _mean(self):
        return np.mean(self.hist, axis=0) if self.hist else None


def level_crop(frame, lm, fixed=None):
    """Rotate so the eyes are level and cut the face region at native scale. With `fixed`, the region is always
    drawn for that eye distance, so the block edges do not move. -> (roi BGR, inside-frame mask, eye distance)"""
    c = (lm[:2] + lm[2:4]) / 2
    dx, dy = lm[2:4] - lm[:2]
    d = max(float(np.hypot(dx, dy)), 8.0)
    zoom = 1.0 if fixed is None else fixed / d
    d = d if fixed is None else fixed
    m = cv2.getRotationMatrix2D((float(c[0]), float(c[1])), float(np.degrees(np.arctan2(dy, dx))), zoom)
    w, h = round(ROI_W * d), round((ROI_TOP + ROI_BOT) * d)
    m[0, 2] -= c[0] - ROI_W * d / 2
    m[1, 2] -= c[1] - ROI_TOP * d
    roi = cv2.warpAffine(frame, m, (w, h), flags=cv2.INTER_LINEAR)
    inside = cv2.warpAffine(np.full(frame.shape[:2], 255, np.uint8), m, (w, h), flags=cv2.INTER_NEAREST)
    return roi, inside, d


class SkinMasks:
    """geometric: the whole region minus eyes. ycrcb: the fixed Round 1 limits.
    adaptive: pixels whose colour ratios match this person's own forehead and cheeks, so it does not
    depend on skin tone or on how bright the scene is. The reference moves slowly, which stops the
    mask itself from flickering at pulse rate."""

    def __init__(self, alpha: float = 0.05):
        self.alpha, self.ref = alpha, None

    def __call__(self, roi, inside, d):
        h, w = inside.shape
        ex, ey = w / 2, ROI_TOP * d
        geo = inside.copy()
        r = max(int(0.3 * d), 1)
        for cx in (ex - d / 2, ex + d / 2):
            cv2.ellipse(geo, (int(cx), int(ey)), (r, max(int(0.6 * r), 1)), 0, 0, 360, 0, -1)

        ycc = cv2.cvtColor(roi, cv2.COLOR_BGR2YCrCb)
        fixed = cv2.bitwise_and(geo, cv2.inRange(ycc, (20, 133, 77), (255, 173, 127)))

        f = cv2.GaussianBlur(roi, (5, 5), 0).astype(np.float32) + 1
        lum = f @ np.array([0.114, 0.587, 0.299], np.float32)
        feats = np.stack([np.log(f[..., 2] / f[..., 1]), np.log(f[..., 0] / f[..., 1]), np.log(lum)], -1)
        patch = np.zeros((h, w), bool)
        for x, y, hw, hh in ((0, -0.5, 0.3, 0.12), (-0.5, 0.5, 0.17, 0.15), (0.5, 0.5, 0.17, 0.15)):
            x0, y0 = max(int(ex + (x - hw) * d), 0), max(int(ey + (y - hh) * d), 0)
            patch[y0:int(ey + (y + hh) * d), x0:int(ex + (x + hw) * d)] = True
        s = feats[patch & (geo > 0)]
        if len(s) >= 20:
            med = np.median(s, 0)
            now = np.stack([med, 1.4826 * np.median(np.abs(s - med), 0)])
            self.ref = now if self.ref is None else (1 - self.alpha) * self.ref + self.alpha * now
        if self.ref is None:
            adaptive = np.zeros_like(geo)
        else:
            z = np.abs(feats - self.ref[0]) / np.maximum(3.5 * self.ref[1], (0.12, 0.15, 0.6))
            adaptive = np.where((z < 1).all(-1), geo, 0).astype(np.uint8)
        return geo, fixed, adaptive


def block_stats(rgb, mask, grid=GRID):
    """-> mean (B,3), std (B,3), count (B,) of the masked uint8 pixels in each block"""
    h, w = mask.shape
    ys = (np.arange(grid + 1) * h) // grid
    xs = (np.arange(grid + 1) * w) // grid
    on = (mask > 0).astype(np.uint8)
    s, sq = cv2.integral2(cv2.bitwise_and(rgb, rgb, mask=on), sdepth=cv2.CV_64F, sqdepth=cv2.CV_64F)
    n = cv2.integral(on)
    box = lambda a: np.diff(np.diff(a[np.ix_(ys, xs)], axis=0), axis=1).reshape(grid * grid, -1)
    s, sq, n = box(s), box(sq), box(n).astype(float)
    with np.errstate(invalid="ignore", divide="ignore"):
        mean = s / n
        std = np.sqrt(np.maximum(sq / n - mean**2, 0))
    return mean, std, n[:, 0]


def block_count(mask, grid=GRID):
    h, w = mask.shape
    n = cv2.integral((mask > 0).astype(np.uint8))
    n = n[np.ix_((np.arange(grid + 1) * h) // grid, (np.arange(grid + 1) * w) // grid)]
    return np.diff(np.diff(n, axis=0), axis=1).ravel().astype(float)


def background_stats(frame, lm, boxes):
    """Left and right of the target's head, above the chin, with every detected face cut out."""
    h, w = frame.shape[:2]
    x, y, bw, bh = lm[4:8]
    keep = np.full((h, w), 255, np.uint8)
    for bx, by, fw, fh in boxes:
        p0 = (int(bx - 0.4 * fw), int(by - 0.6 * fh))
        cv2.rectangle(keep, p0, (int(bx + 1.4 * fw), h), 0, -1)
    y1 = int(np.clip(y + 0.8 * bh, 0, h))
    mean, std = np.full((2, 3), np.nan), np.full((2, 3), np.nan)
    for i, (a, b) in enumerate(((0, x - 0.4 * bw), (x + 1.4 * bw, w))):
        a, b = int(np.clip(a, 0, w)), int(np.clip(b, 0, w))
        if (b - a) * y1 == 0:
            continue
        m = keep[:y1, a:b]
        if cv2.countNonZero(m) >= 0.002 * h * w:
            mu, sd = cv2.meanStdDev(frame[:y1, a:b], mask=m)
            mean[i], std[i] = mu[::-1, 0], sd[::-1, 0]
    return mean, std


def ffmpeg_exe():
    exe = shutil.which("ffmpeg")
    if exe is None:
        try:
            import imageio_ffmpeg
            exe = imageio_ffmpeg.get_ffmpeg_exe()
        except ImportError:
            pass
    return exe


def read_frames_ffmpeg(path, max_seconds=None):
    """Same output as read_frames, decoded by a separate FFmpeg process. Only for files with a constant
    frame rate, such as AVI: the time is frame index / fps. Frames are neither resized nor re-timed."""
    exe = ffmpeg_exe()
    info = subprocess.run([exe, "-hide_banner", "-i", str(path)], capture_output=True, text=True, errors="replace").stderr
    line = next((x for x in info.splitlines() if "Video:" in x), "")
    size, rate = re.search(r"[ ,](\d{2,5})x(\d{2,5})", line), re.search(r"([\d.]+) (?:fps|tbr)", line)
    if not size or not rate:
        raise OSError(f"FFmpeg cannot read {path}")
    w, h, fps = int(size[1]), int(size[2]), float(rate[1])
    p = subprocess.Popen([exe, "-v", "error", "-i", str(path), "-map", "0:v:0", "-f", "rawvideo",
                          "-pix_fmt", "bgr24", "-"], stdout=subprocess.PIPE, stderr=subprocess.DEVNULL)
    try:
        i = 0
        while max_seconds is None or i / fps <= max_seconds:
            b = p.stdout.read(w * h * 3)
            if len(b) < w * h * 3:
                break
            yield i / fps, np.frombuffer(b, np.uint8).reshape(h, w, 3).copy()
            i += 1
    finally:
        p.kill()
        p.stdout.close()
        p.wait()


def read_frames(path, max_seconds=None):
    """Yield (time in seconds, BGR frame). Falls back to index / fps if the file has no usable timestamps.
    AVI files go through FFmpeg when it is installed: OpenCV 4.14 crashes on UBFC's uncompressed AVIs."""
    if str(path).lower().endswith(".avi") and ffmpeg_exe():
        yield from read_frames_ffmpeg(path, max_seconds)
        return
    yield from read_frames_cv2(path, max_seconds)


def read_frames_cv2(path, max_seconds=None):
    cap = cv2.VideoCapture(str(path))
    if not cap.isOpened():
        raise OSError(f"cannot open {path}")
    fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
    i, last, broken = 0, -1.0, False
    try:
        while True:
            ok, frame = cap.read()
            if not ok:
                break
            t = cap.get(cv2.CAP_PROP_POS_MSEC) / 1000
            broken = broken or t <= last
            if broken:
                t = last + 1 / fps if i else 0.0
            last = t
            if max_seconds is not None and t > max_seconds:
                break
            yield t, frame
            i += 1
    finally:
        cap.release()


def measure(frame, lm, boxes, skin, fixed=None, crop_size=0):
    """All colour numbers of one frame at one face position (None = no face)."""
    B, M = GRID * GRID, len(MASKS)
    r = {"mean": np.full((M, B, 3), np.nan), "std": np.full((M, B, 3), np.nan), "count": np.zeros((M, B)),
         "clipped": np.full(B, np.nan), "bg_mean": np.full((2, 3), np.nan), "bg_std": np.full((2, 3), np.nan),
         "landmarks": np.full(8, np.nan) if lm is None else lm, "crop": np.zeros((crop_size, crop_size, 3), np.uint8)}
    if lm is None:
        return r
    roi, inside, d = level_crop(frame, lm, fixed)
    rgb = roi[..., ::-1].copy()
    masks = skin(roi, inside, d)
    for k, m in enumerate(masks):
        r["mean"][k], r["std"][k], r["count"][k] = block_stats(rgb, m)
    fine = cv2.inRange(rgb, (3, 3, 3), (252, 252, 252))
    with np.errstate(invalid="ignore", divide="ignore"):
        r["clipped"] = 1 - block_count(cv2.bitwise_and(fine, masks[0])) / r["count"][0]
    r["bg_mean"], r["bg_std"] = background_stats(frame, lm, np.vstack([boxes, lm[4:8]]))
    if crop_size:
        r["crop"] = cv2.resize(rgb, (crop_size, crop_size), interpolation=cv2.INTER_AREA)
    return r


def _pack(t, found, rows, crop_size):
    res = {"t": np.asarray(t), **{k: np.asarray([r[k] for r in rows]) for k in rows[0]}, "detected": np.asarray(found)}
    res["t"] = res["t"] - res["t"][0]
    for k in ("mean", "std", "clipped", "bg_mean", "bg_std", "landmarks"):
        res[k] = res[k].astype(np.float32)
    res["count"] = res["count"].astype(np.int32)
    if not crop_size:
        del res["crop"]
    return res


def extract(video, model, max_seconds=None, crop_size=48, transform=None):
    """Run the extractor on one video. `transform(frame, i)` can degrade frames for constraint tests."""
    cv2.setNumThreads(1)
    tracker, skin, last_seen, ts, seen, rows = None, SkinMasks(), -np.inf, [], [], []
    for i, (t, frame) in enumerate(read_frames(video, max_seconds)):
        if transform is not None:
            frame = transform(frame, i)
        if tracker is None:
            tracker = FaceTracker(frame.shape[1], frame.shape[0], model)
        lm, found, boxes = tracker(frame)
        if found:
            last_seen = t
        elif t - last_seen > MAX_MISS_SEC:
            tracker.hist.clear()
            skin.ref = None
            lm = None
        ts.append(t), seen.append(found), rows.append(measure(frame, lm, boxes, skin, None, crop_size))
    if not ts:
        raise OSError(f"no frames in {video}")
    return _pack(ts, seen, rows, crop_size)


def extract_steady(video, model, max_seconds=None, crop_size=48, transform=None, use=("steady",)):
    """Two passes: find the face path over the whole video first (see steady.py), then measure along it.
    -> {name: same arrays as extract()} for each path in `use`"""
    from .steady import paths

    cv2.setNumThreads(1)
    p = paths(video, model, max_seconds, transform)
    eye = {k: np.hypot(p[k][:, 2] - p[k][:, 0], p[k][:, 3] - p[k][:, 1]) for k in use}
    fixed = {k: max(float(np.nanmedian(v)), 8.0) if np.isfinite(v).any() else None for k, v in eye.items()}
    skins, rows = {k: SkinMasks() for k in use}, {k: [] for k in use}
    for i, (_, frame) in zip(range(len(p["t"])), read_frames(video, max_seconds)):
        if transform is not None:
            frame = transform(frame, i)
        for k in use:
            lm = p[k][i] if np.isfinite(p[k][i, 0]) else None
            if lm is None:
                skins[k].ref = None
            rows[k].append(measure(frame, lm, p["boxes"][i], skins[k], fixed[k], crop_size))
    n = min(len(r) for r in rows.values())
    return {k: _pack(p["t"][:n], p["detected"][:n], rows[k], crop_size) for k in use}


def save(path, signals, labels, meta):
    """Atomic write, so an interrupted run never leaves half a file."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    t = signals["t"]
    fps = (len(t) - 1) / (t[-1] - t[0]) if len(t) > 1 else 0.0
    meta = {**meta, "version": 2, "grid": GRID, "masks": MASKS, "fps": float(fps), "frames": len(t),
            "detected": float(signals["detected"].mean())}
    refs = {k: np.asarray(labels.get(k, ()), np.float64) for k in ("hr_t", "hr", "spo2_t", "spo2", "ppg_t", "ppg")}
    tmp = path.with_suffix(".tmp.npz")
    np.savez_compressed(tmp, **signals, **refs, meta=json.dumps(meta))
    os.replace(tmp, path)
    return meta


def load(path):
    with np.load(path) as z:
        d = {k: z[k] for k in z.files}
    d["meta"] = json.loads(str(d["meta"]))
    return d


def region_trace(d, mask="adaptive", blocks=None):
    """Pixel-weighted mean colour over blocks -> (T,3). Missing frames are NaN."""
    k = d["meta"]["masks"].index(mask)
    blocks = slice(None) if blocks is None else blocks
    n = d["count"][:, k, blocks].astype(float)[..., None]
    s = np.nan_to_num(d["mean"][:, k, blocks].astype(float)) * n
    with np.errstate(invalid="ignore", divide="ignore"):
        return s.sum(1) / n.sum(1)
