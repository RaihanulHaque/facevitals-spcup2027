"""All models share one interface, so they can be swapped, updated and compared.

To add a model, write a class like the ones below and put @register("name") above it:
  targets                           what it can estimate: "hr", "spo2"
  features                          name of its input; change it whenever `prepare` changes
  prepare(v)                        one shared example (see data.py) -> this model's input
  fit(x, y, start=None, weight=None)   x: list of inputs, start: an older model to continue from
  predict(x)                        list of inputs -> numbers
  save(folder), load(folder)
A model in its own file must also be imported in `get` below."""
from __future__ import annotations

import json
import os
from datetime import date
from pathlib import Path

import numpy as np

from .features import pos_rate, pulse_numbers

MODELS = {}


def register(name):
    def deco(cls):
        MODELS[name] = cls
        cls.name = name
        return cls
    return deco


def get(name=None):
    """The model class called `name`, or all of them. PyTorch is loaded only here."""
    try:
        from . import pulsenet  # noqa: F401
    except ImportError as e:
        if name == "pulsenet":
            raise ImportError("pulsenet needs PyTorch: pip install -e '.[dev]'") from e
    return MODELS[name] if name else MODELS


@register("pos")
class Pos:
    """Untrained heart rate method (Wang et al. 2017), for comparison."""
    targets, features = ("hr",), "shared-v1"
    prepare = staticmethod(pos_rate)

    def fit(self, x, y, start=None, weight=None):
        return self

    def predict(self, x):
        return np.array(x, float)

    def save(self, folder):
        pass

    @classmethod
    def load(cls, folder):
        return cls()


@register("ridge")
class Ridge:
    """Linear model. With `start`, it is pulled towards the old model instead of towards zero, so a small
    new dataset adjusts the old model rather than replacing it."""
    targets, features = ("spo2",), "pulse-v2"
    prepare = staticmethod(pulse_numbers)

    def __init__(self, strength=10.0, low_weight=3.0):
        self.strength, self.low_weight = strength, low_weight

    def fit(self, x, y, start=None, weight=None):
        x, y = np.asarray(x, float), np.asarray(y, float)
        if start is None:
            self.mean, self.scale = x.mean(0), x.std(0) + 1e-9
            w0 = np.r_[np.average(y), np.zeros(x.shape[1])]
        else:
            self.mean, self.scale, w0 = start.mean, start.scale, start.w
        a = self._design(x)
        s = np.where(y < 95, self.low_weight, 1.0)  # low oxygen is rare, so it counts more
        s = s if weight is None else s * weight
        reg = self.strength * np.diag(np.r_[0.0 if start is None else 1.0, np.ones(x.shape[1])])
        self.w = w0 + np.linalg.solve((a * s[:, None]).T @ a + reg, (a * s[:, None]).T @ (y - a @ w0))
        return self

    def _design(self, x):
        return np.c_[np.ones(len(x)), np.clip((np.asarray(x, float) - self.mean) / self.scale, -4, 4)]

    def predict(self, x):
        return np.clip(self._design(x) @ self.w, 50, 100)

    def save(self, folder):
        np.savez(Path(folder) / "ridge.npz", mean=self.mean, scale=self.scale, w=self.w)

    @classmethod
    def load(cls, folder):
        m = cls()
        with np.load(Path(folder) / "ridge.npz") as z:
            m.mean, m.scale, m.w = z["mean"], z["scale"], z["w"]
        return m


class VersionStore:
    """trained/<target>/v001, v002, ... plus current.json, which names the version in use.
    Going back to an older model is one call: use("v001")."""

    def __init__(self, root, target="spo2"):
        self.dir = Path(root) / target

    def versions(self):
        return sorted(p.name for p in self.dir.glob("v[0-9]*") if (p / "card.json").exists())

    def current(self):
        f = self.dir / "current.json"
        return json.loads(f.read_text())["version"] if f.exists() else None

    def add(self, model, card):
        self.dir.mkdir(parents=True, exist_ok=True)
        n = max((int(p.name[1:]) for p in self.dir.glob("v[0-9]*")), default=0) + 1
        folder = self.dir / f"v{n:03d}"
        folder.mkdir()
        model.save(folder)
        (folder / "card.json").write_text(json.dumps({"model": model.name, "date": str(date.today()), **card}, indent=2))
        return folder.name

    def load(self, version=None):
        version = version or self.current()
        if version not in self.versions():
            raise KeyError(f"no version {version!r}; available: {self.versions()}")
        card = json.loads((self.dir / version / "card.json").read_text())
        return get(card["model"]).load(self.dir / version), card

    def use(self, version):
        if version not in self.versions():
            raise KeyError(f"no version {version!r}; available: {self.versions()}")
        tmp = self.dir / "current.tmp"
        tmp.write_text(json.dumps({"version": version}))
        os.replace(tmp, self.dir / "current.json")
