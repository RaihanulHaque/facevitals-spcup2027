"""What each model sees: a function from one shared example (see data.py) to that model's input."""
from __future__ import annotations

import numpy as np

from .baselines import peak_bpm, pos, windows
from .data import FPS, WIN


def face(v):
    """Average colour of the whole face, (frames, 3)."""
    return v["x"][:, :25].mean(1).astype(float)


def blocks(v):
    return v["x"]


def pos_rate(v):
    """Heart rate from the untrained POS method: median over 10 s windows."""
    x = face(v)
    return float(np.median([peak_bpm(pos(x[a:a + WIN])) for a in range(0, len(x) - WIN + 1, FPS)]))


def pulse_numbers(v):
    """Seven pulse numbers per video for SpO2. Average skin colour is left out on purpose, because it says who
    the person is rather than how much oxygen they have."""
    w = windows(np.arange(len(v["x"])) / FPS, face(v), {})
    med = lambda f: float(np.median([f(r) for r in w]))
    log = lambda x: float(np.log(np.clip(x, 1e-6, None)))
    return np.array([med(lambda r: log(r["R/B"])), med(lambda r: log(r["R/G"])),
                     *(med(lambda r, c=c: log(abs(r["acdc"][c]))) for c in range(3)),
                     med(lambda r: r["pos"]) / 100, med(lambda r: abs(r["pos"] - r["chrom"])) / 100])
