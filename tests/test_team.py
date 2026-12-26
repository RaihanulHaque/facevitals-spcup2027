"""The shared rules: same people for everybody, every video counted, nothing private in a result file."""
import json
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "src"), str(ROOT / "scripts"), str(ROOT / "tests")]
from fv2 import data, results  # noqa: E402
from fv2.data import every_frame  # noqa: E402
from fv2.experiment import run  # noqa: E402
from fv2.extract import save  # noqa: E402
from fv2.models import Ridge  # noqa: E402
from fv2.splits import fold_of, split_of  # noqa: E402
from privacy_check import check  # noqa: E402
from test_extend import fake_shared  # noqa: E402

SPLIT = ["test", "train", "train", "train", "train", "train", "train", "train"]
FOLD = [4, 0, 1, 1, 1, 4, 0, 3]


def test_split_is_frozen():
    # If this fails, somebody changed the split: old results become incomparable and test people leak into training.
    assert [split_of("hospital", f"P{i:03d}") for i in range(1, 9)] == SPLIT
    assert [fold_of(f"hospital/P{i:03d}") for i in range(1, 9)] == FOLD


def test_readings_for_every_frame():
    t = np.arange(0, 20, 0.5)
    np.testing.assert_allclose(every_frame(t, np.array([0.0, 4, 19.5]), np.array([90.0, 98, 98]), 100)[:9], 90 + t[:9] * 2)
    assert (every_frame(t, np.zeros(1), np.array([97.0])) == 97).all()  # one reading: repeated, nothing invented
    assert np.isnan(every_frame(t, np.zeros(0), np.zeros(0))).all()
    gap = every_frame(t, np.array([0.0, 1, 15, 19.5]), np.array([90.0, 90, 98, 98]))
    assert np.isnan(gap[(t > 1) & (t < 15)]).all() and np.isfinite(gap[t <= 1]).all()


def test_preprocessing_keeps_good_videos_and_raw_levels(tmp_path):
    t = np.arange(12 * 30) / 30
    for i, (mbps, face) in enumerate([(12, 1), (4.9, 1), (12, 0), (5.1, 1)]):
        n = len(t)
        sig = {"t": t, "mean": np.full((n, 3, 100, 3), (150, 110, 90), np.float32), "count": np.ones((n, 3, 100), np.int32),
               "bg_mean": np.full((n, 2, 3), 60, np.float32), "detected": np.full(n, bool(face))}
        save(tmp_path / "hospital" / f"P{i:03d}_1.npz", sig, {"hr_t": [0], "hr": [80], "spo2_t": [0], "spo2": [93]}, {"person": f"P{i:03d}", "mbps": mbps})
    v, left = data.build(tmp_path, "hospital")
    data.save(v, "hospital", tmp_path / "shared")
    one, two = data.load("hospital", tmp_path / "shared")
    assert sum(left.values()) == 2 and one["video"] == "hospital/P000_1" and one["one_reading"]
    assert (one["quality"], two["quality"]) == ("high", "medium")
    np.testing.assert_allclose(one["x"][0, 0], (150, 110, 90))
    np.testing.assert_allclose(one["x"][0, 25], 60)
    assert (one["spo2"] == 93).all() and (one["hr"] == 80).all()


def test_same_people_for_everybody_and_test_people_left_out(tmp_path):
    fake_shared(tmp_path, "hospital", 60)
    a = run("spo2", Ridge, folder=tmp_path, log=lambda *_: None)
    left = sum(split_of("hospital", f"P{i:03d}") != "test" for i in range(60))
    assert a["scores"]["n"] == left < 60 and a["gain_over_guess"][2] < 0 and results.problems({"name": "x", **a}) == []


def test_results_are_never_overwritten_and_private_values_are_refused(tmp_path):
    card = {"target": "hr", "scores": {"n": 1}}
    results.save(tmp_path, "rahi-a", card, ROOT)
    with pytest.raises(FileExistsError):
        results.save(tmp_path, "rahi-a", card, ROOT)
    for bad in ({**card, "note": "worst was P012"}, {**card, "scores": {"all": list(range(50))}}, {**card, "patients": 1}):
        with pytest.raises(ValueError):
            results.save(tmp_path, "rahi-b", bad, ROOT)
    with pytest.raises(ValueError):
        results.save(tmp_path, "noname", card, ROOT)


def test_privacy_check_blocks_private_files():
    files = {"src/a.py": b"x", "cache/a.npz": b"x", "photo.jpg": b"x", "docs/list.csv": b"x", "w.pt": b"x", "a.ipynb": b"{}",
             "results/hr/ok-1.json": json.dumps({"name": "ok-1"}).encode(), "results/hr/bad-1.json": b'{"name": "P012"}', "notes.json": b"{}"}
    bad = "\n".join(check(files, files.get))
    assert "src/a.py" not in bad and "ok-1" not in bad
    for name in ("a.npz", "photo.jpg", "list.csv", "w.pt", "a.ipynb", "bad-1.json", "notes.json"):
        assert name in bad


def test_two_people_can_compare(tmp_path):
    fake_shared(tmp_path / "s", "hospital", 60)

    def script(name, *args):
        r = subprocess.run([sys.executable, ROOT / "scripts" / name, *args, "--results", tmp_path / "r"], capture_output=True, text=True)
        assert r.returncode == 0, r.stdout + r.stderr
        return r.stdout

    for who, strength in (("ana", 1), ("bo", 500)):
        script("experiment.py", "spo2", "ridge", "--name", f"{who}-ridge-v1", "--set", f"strength={strength}", "--shared", tmp_path / "s")
    out = script("compare.py")
    assert out.index("ana-ridge-v1") < out.index("bo-ridge-v1") and "[constant guess]" in out
