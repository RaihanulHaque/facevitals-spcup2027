import numpy as np

from fv2.extract import level_crop
from fv2.steady import _seed, _step, smooth


def test_smooth_ignores_missed_frames_and_keeps_slow_movement():
    t = np.arange(300) / 30
    x = np.c_[50 + 5 * np.sin(2 * np.pi * 0.1 * t)]
    ok = np.ones(300, bool)
    ok[100:110] = False
    bad = x.copy()
    bad[~ok] = 9999
    err = np.abs(smooth(t, bad, 0.3, ok) - x)
    assert err[30:-30].max() < 0.4  # includes the gap
    assert err.max() < 1  # the ends have frames on one side only


def test_points_measure_a_known_movement():
    import cv2
    rng = np.random.default_rng(0)
    a = cv2.GaussianBlur(rng.integers(0, 256, (240, 320), np.uint8), (0, 0), 2)
    a = cv2.normalize(a, None, 0, 255, cv2.NORM_MINMAX)
    m = np.array([[1, 0, 1.3], [0, 1, -0.7]], np.float32)
    b = cv2.warpAffine(a, m, (320, 240), borderMode=cv2.BORDER_REFLECT)
    got, pts = _step(a, b, _seed(a, (80, 40, 160, 160)))
    np.testing.assert_allclose(got, m, atol=0.05)
    assert len(pts) > 30


def test_fixed_size_region_does_not_change_with_eye_distance():
    img = np.zeros((400, 400, 3), np.uint8)
    lm = lambda d: np.array([200 - d / 2, 200, 200 + d / 2, 200, 0, 0, 0, 0], float)
    shapes = {level_crop(img, lm(d), 60.0)[0].shape for d in (55, 59.6, 60.4, 66)}
    assert len(shapes) == 1


def test_shares_cover_every_video_once_and_trackers_are_not_mixed(tmp_path, monkeypatch):
    import pytest

    from fv2 import jobs
    from fv2.datasets import Item
    from fv2.extract import save

    monkeypatch.setattr(jobs, "find_items", lambda *_: [Item("ubfc2", f"s{i}", f"s{i}", tmp_path / f"s{i}.mp4") for i in range(11)])
    done = []
    monkeypatch.setattr(jobs, "isolated", lambda item, *a: done.append(item.name) or "ok")
    for k in range(3):
        jobs.run_dataset("ubfc2", tmp_path, tmp_path / "new", None, part=(k, 3))
    assert sorted(done) == sorted(f"s{i}" for i in range(11))
    sig = {"t": np.arange(3) / 30, "detected": np.ones(3, bool)}
    save(tmp_path / "out/ubfc2/s0.npz", sig, {}, {"track": "old"})
    with pytest.raises(RuntimeError, match="different face tracker"):
        jobs.run_dataset("ubfc2", tmp_path, tmp_path / "out", None, track="steady")
