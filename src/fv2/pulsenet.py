"""PulseNet: a very small network that finds the heart rate in the colour changes of 25 face blocks.

Input: relative colour change (AC/DC) of each block and of the background, so average skin colour is not seen.
The same small filter runs on every block, a learned weight picks the good blocks, and the answer is read from
the frequency content of the result. The step from frequency to answer treats all heart rates alike."""
from __future__ import annotations

from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from torch import nn

from .data import WIN
from .features import blocks
from .models import register

FS = 30.0
BPM = torch.arange(40.0, 181.0)


def normalise(w):
    """(B, WIN, 26, 3) colours -> relative change with slow drift removed, one scale per block (colours keep their ratio)"""
    w = w / w.mean(1, keepdim=True).clamp_min(1e-3) - 1
    b, t, k, c = w.shape
    z = w.permute(0, 2, 3, 1).reshape(b, k * c, t)
    slow = F.avg_pool1d(F.pad(z, (22, 22), mode="replicate"), 45, 1)
    z = (z - slow).reshape(b, k, c, t)
    return (z / (z.std((2, 3), keepdim=True) + 1e-5)).clamp(-5, 5)


class Net(nn.Module):
    def __init__(self, width=32, waves=8, drop=0.2):
        super().__init__()
        layers, c = [], 6
        for dil in (1, 2, 4, 8):
            layers += [nn.Conv1d(c, width, 7, padding=3 * dil, dilation=dil), nn.BatchNorm1d(width), nn.GELU(), nn.Dropout(drop)]
            c = width
        self.body = nn.Sequential(*layers)
        self.wave, self.weight = nn.Conv1d(width, waves, 1), nn.Conv1d(width, waves, 1)
        self.read = nn.Sequential(nn.Conv1d(2 * waves, 32, 5, padding=2), nn.GELU(), nn.Dropout(drop), nn.Conv1d(32, 1, 5, padding=2))
        t = torch.arange(WIN) / FS
        for h in (1, 2):  # the pulse and its first overtone
            ang = 2 * np.pi * h * BPM[:, None] / 60 * t[None]
            self.register_buffer(f"c{h}", torch.cos(ang) * torch.hann_window(WIN), persistent=False)
            self.register_buffer(f"s{h}", torch.sin(ang) * torch.hann_window(WIN), persistent=False)

    def forward(self, w):
        z = normalise(w)
        b = len(z)
        z = torch.cat([z[:, :25], z[:, 25:].expand(-1, 25, -1, -1)], 2).reshape(b * 25, 6, WIN)
        h = self.body(z)
        a = self.weight(h).mean(-1).reshape(b, 25, -1).softmax(1)
        p = (self.wave(h).reshape(b, 25, -1, WIN) * a[..., None]).sum(1)
        p = p - p.mean(-1, keepdim=True)
        p = p / (p.std(-1, keepdim=True) + 1e-4)
        power = [torch.log1p((p @ getattr(self, f"c{h}").T) ** 2 + (p @ getattr(self, f"s{h}").T) ** 2) for h in (1, 2)]
        return self.read(torch.cat(power, 1)).squeeze(1)


def device():
    return "cuda" if torch.cuda.is_available() else "mps" if torch.backends.mps.is_available() else "cpu"


@register("pulsenet")
class PulseNet:
    targets, features = ("hr",), "shared-v1"
    prepare = staticmethod(blocks)

    def __init__(self, steps=1000, batch=48, lr=2e-3, seeds=1, sigma=2.5, balance=0.5):
        self.steps, self.batch, self.lr, self.seeds, self.sigma, self.balance = int(steps), int(batch), lr, int(seeds), sigma, balance
        self.nets = []

    @property
    def weights(self):
        return sum(p.numel() for n in self.nets for p in n.parameters())

    def fit(self, x, y, start=None, weight=None):
        dev = device()
        size, hr = np.array([len(v) for v in x]), np.asarray(y, float)
        n = size.max()
        X = torch.ones(len(x), n, 26, 3)
        for i, v in enumerate(x):
            X[i, :len(v)] = torch.from_numpy(v)
        X = X.to(dev)
        prob = np.ones(len(x)) if weight is None else np.asarray(weight, float)
        prob = prob / prob.sum()
        bpm = BPM.to(dev)
        for seed in range(self.seeds):
            torch.manual_seed(seed)
            rng = np.random.default_rng(seed)
            net = Net().to(dev)
            if start is not None:
                net.load_state_dict(start.nets[len(self.nets) % len(start.nets)].state_dict())
            opt = torch.optim.AdamW(net.parameters(), self.lr, weight_decay=0.02)
            sch = torch.optim.lr_scheduler.OneCycleLR(opt, self.lr, total_steps=self.steps, pct_start=0.15)
            net.train()
            for step in range(self.steps):
                i = rng.choice(len(size), self.batch, p=prob)
                # play the clip faster or slower: the heart rate changes by the same factor
                hi = np.minimum(1.5, np.minimum((size[i] - 1) / WIN, 175 / hr[i]))
                lo = np.minimum(np.maximum(0.67, 45 / hr[i]), hi)
                s = np.where(rng.random(self.batch) < self.balance, np.exp(rng.uniform(np.log(lo), np.log(hi))), np.minimum(1.0, hi))
                a = rng.random(self.batch) * np.maximum(size[i] - 1 - s * (WIN - 1), 0)
                q = torch.tensor(a[:, None] + s[:, None] * np.arange(WIN), dtype=torch.float32, device=dev)
                j = q.floor().long().clamp(0, n - 2)
                f = (q - j)[..., None, None].clamp(0, 1)
                r = torch.as_tensor(i, device=dev)[:, None]
                w = X[r, j] * (1 - f) + X[r, j + 1] * f
                y = torch.tensor(hr[i] * s, dtype=torch.float32, device=dev)
                target = torch.softmax(-0.5 * ((bpm[None] - y[:, None]) / self.sigma) ** 2, 1)
                loss = -(target * net(w).log_softmax(1)).sum(1).mean()
                opt.zero_grad()
                loss.backward()
                nn.utils.clip_grad_norm_(net.parameters(), 1.0)
                opt.step()
                sch.step()
            self.nets.append(net.eval())
        return self

    @torch.no_grad()
    def curve(self, x, step=30):
        """Probability of each heart rate for each video, from all its 10 s windows -> (N, 141)"""
        dev, out = device(), []
        for v in x:
            v = torch.from_numpy(v)
            w = torch.stack([v[a:a + WIN] for a in range(0, len(v) - WIN + 1, step)]).to(dev)
            lp = torch.stack([net.to(dev)(w).log_softmax(1).mean(0) for net in self.nets]).mean(0)
            out.append(lp.softmax(0).cpu().numpy())
        return np.stack(out)

    def predict(self, x):
        return self.curve(x) @ BPM.numpy()

    def save(self, folder):
        torch.save([{k: t.cpu() for k, t in n.state_dict().items()} for n in self.nets], Path(folder) / "pulsenet.pt")

    @classmethod
    def load(cls, folder):
        m = cls()
        for sd in torch.load(Path(folder) / "pulsenet.pt", weights_only=True, map_location="cpu"):
            net = Net()
            net.load_state_dict(sd)
            m.nets.append(net.eval())
        return m
