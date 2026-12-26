"""Untrained baselines: POS and CHROM for HR, ratio-of-ratios and a constant guess for SpO2."""
from __future__ import annotations

import numpy as np
from scipy.ndimage import uniform_filter1d
from scipy.signal import butter, sosfiltfilt

HR_BAND = (0.7, 3.0)  # Hz, 42-180 bpm
FS = 30.0
RATIOS = (("R/B", 0, 2), ("R/G", 0, 1))


def uniform(t, x, fs=FS, max_gap=0.5):
    """Put a trace on an even clock. -> (t, x, ok); ok is False inside gaps longer than max_gap seconds."""
    good = np.isfinite(x).all(1)
    if good.sum() < 2:
        return np.zeros(0), np.zeros((0, x.shape[1])), np.zeros(0, bool)
    tg, xg = t[good], x[good]
    u = np.arange(tg[0], tg[-1], 1 / fs)
    j = np.clip(np.searchsorted(tg, u, side="right"), 1, len(tg) - 1)
    return u, np.stack([np.interp(u, tg, c) for c in xg.T], 1), (tg[j] - tg[j - 1]) <= max_gap


def bandpass(x, fs=FS, band=HR_BAND):
    return sosfiltfilt(butter(3, band, btype="band", fs=fs, output="sos"), x, axis=0)


def pos(rgb, fs=FS):
    """Wang et al. 2017"""
    n, w = len(rgb), int(1.6 * fs)
    seg = np.lib.stride_tricks.sliding_window_view(rgb, w, axis=0)  # (n-w+1, 3, w)
    c = seg / seg.mean(-1, keepdims=True)
    a, b = c[:, 1] - c[:, 2], c[:, 1] + c[:, 2] - 2 * c[:, 0]
    h = a + a.std(-1, keepdims=True) / (b.std(-1, keepdims=True) + 1e-9) * b
    h -= h.mean(-1, keepdims=True)
    out = np.zeros(n)
    for i in range(w):
        out[i:i + len(h)] += h[:, i]
    return bandpass(out, fs)


def chrom(rgb, fs=FS):
    """de Haan & Jeanne 2013"""
    n, w = len(rgb), int(1.6 * fs) // 2 * 2
    c = rgb / uniform_filter1d(rgb, w, axis=0, mode="nearest")
    x = bandpass(3 * c[:, 0] - 2 * c[:, 1], fs)
    y = bandpass(1.5 * c[:, 0] + c[:, 1] - 1.5 * c[:, 2], fs)
    out, hann = np.zeros(n), np.hanning(w)
    for s in range(0, n - w + 1, w // 2):
        a, b = x[s:s + w], y[s:s + w]
        out[s:s + w] += (a - a.std() / (b.std() + 1e-9) * b) * hann
    return out


HR_METHODS = {"pos": pos, "chrom": chrom}


def peak_bpm(pulse, fs=FS, nfft=8192):
    p = np.abs(np.fft.rfft((pulse - pulse.mean()) * np.hanning(len(pulse)), nfft)) ** 2
    f = np.fft.rfftfreq(nfft, 1 / fs)
    m = (f >= HR_BAND[0]) & (f <= HR_BAND[1])
    return 60 * f[m][p[m].argmax()]


def ac_dc(rgb, pulse, bpm, fs=FS):
    """AC/DC of each colour at the pulse rate: how strongly it follows the pulse, over its average level.
    Following the pulse, rather than taking the raw spread, leaves out noise that is not pulse."""
    f0 = bpm / 60
    band = (max(f0 - 0.3, 0.5), f0 + 0.3)
    p = bandpass(pulse, fs, band)
    x = bandpass(rgb, fs, band)
    return (x * p[:, None]).sum(0) / ((p**2).sum() + 1e-12) * p.std() * np.sqrt(2) / rgb.mean(0)


def windows(t, rgb, labels, win=10.0, step=1.0, fs=FS, shortest=6.0):
    """One dict per window: HR estimates, AC/DC, colour ratios and the mean reference values (NaN if missing).
    A clip shorter than `win` but at least `shortest` seconds long is used as one window."""
    u, x, ok = uniform(t, rgb, fs)
    n, s = int(win * fs), int(step * fs)
    if shortest * fs <= len(u) < n:
        n, win = len(u), len(u) / fs
    rows = []
    for a in range(0, len(u) - n + 1, s):
        if not ok[a:a + n].all():
            continue
        seg = x[a:a + n]
        pulses = {k: f(seg, fs) for k, f in HR_METHODS.items()}
        row = {"t": u[a] + win / 2, **{k: peak_bpm(p, fs) for k, p in pulses.items()}}
        amp = ac_dc(seg, pulses["pos"], row["pos"], fs)
        row["acdc"] = amp
        for name, i, j in RATIOS:
            row[name] = float(np.abs(amp[i]) / max(np.abs(amp[j]), 1e-9))
        for k in ("hr", "spo2"):
            lt, lv = labels.get(k + "_t", np.zeros(0)), labels.get(k, np.zeros(0))
            v = lv if len(lv) == 1 else lv[(lt >= u[a]) & (lt <= u[a] + win)]  # one reading covers the whole video
            row["ref_" + k] = float(v.mean()) if len(v) else np.nan
        rows.append(row)
    return rows


def per_video(rows, video):
    """Median over each video's windows. Needed when a video has a single reading: its windows are not
    separate measurements. -> (rows, index of the first window of each video)"""
    video = np.asarray(video)
    names, first = np.unique(video, return_index=True)
    keys = [k for k in (rows[0] if rows else ()) if k != "acdc"]
    out = []
    for n in names:
        sel = [rows[i] for i in np.flatnonzero(video == n)]
        out.append({k: float(np.median([r[k] for r in sel])) for k in keys})
    return out, first


def group_guess(person, y, group):
    """Answer with the typical value of the person's health group, learned from the other people.
    It never looks at the video, so a model must beat it to show it measures oxygen."""
    person, y, group = np.asarray(person), np.asarray(y, float), np.asarray(group)
    out = np.empty(len(y))
    for p in np.unique(person):
        te = person == p
        for g in np.unique(group[te]):
            tr = ~te & (group == g)
            out[te & (group == g)] = np.median(y[tr] if tr.any() else y[~te])
    return out


def leave_one_person_out(person, y, x=None):
    """Predict each person from the others only. x=None gives the constant guess (training median)."""
    person, y = np.asarray(person), np.asarray(y, float)
    out = np.full(len(y), np.nan)
    for p in np.unique(person):
        te = person == p
        if te.all():
            raise ValueError("need at least two people")
        if x is None:
            out[te] = np.median(y[~te])
            continue
        xtr = np.asarray(x, float)[~te]
        lo, hi = np.percentile(xtr, (5, 95))  # ratios have wild outliers when the pulse is weak
        design = lambda v: np.c_[np.ones(len(v)), np.clip(v, lo, hi)]
        w = np.linalg.lstsq(design(xtr), y[~te], rcond=None)[0]
        out[te] = design(np.asarray(x, float)[te]) @ w
    return np.clip(out, 50, 100)
