import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from fv2 import baselines as bl  # noqa: E402
from fv2 import datasets  # noqa: E402
from fv2.datasets import fit_clock, physdrive, ubfc1, ubfc2  # noqa: E402
from fv2.extract import ROI_BOT, ROI_TOP, ROI_W, SkinMasks, block_stats, load, region_trace, save  # noqa: E402
from fv2.metrics import evaluate  # noqa: E402

RNG = np.random.default_rng(0)


def test_block_stats_match_numpy_and_nest_into_round1_grid():
    rgb = RNG.integers(0, 256, (133, 101, 3), np.uint8)
    mask = (RNG.random((133, 101)) < 0.6).astype(np.uint8) * 255
    mean, std, n = block_stats(rgb, mask)
    ys, xs = np.arange(11) * 133 // 10, np.arange(11) * 101 // 10
    px = rgb[ys[3]:ys[4], xs[7]:xs[8]][mask[ys[3]:ys[4], xs[7]:xs[8]] > 0].astype(float)
    assert n[37] == len(px)
    np.testing.assert_allclose(mean[37], px.mean(0))
    np.testing.assert_allclose(std[37], px.std(0), atol=1e-6)
    coarse = block_stats(rgb, mask, 5)[2].reshape(5, 5)
    np.testing.assert_array_equal(n.reshape(5, 2, 5, 2).sum((1, 3)), coarse)


def test_empty_block_is_nan():
    mean, _, n = block_stats(np.full((50, 50, 3), 90, np.uint8), np.zeros((50, 50), np.uint8))
    assert np.isnan(mean).all() and (n == 0).all()


@pytest.mark.parametrize("skin", [(224, 172, 140), (141, 85, 60), (70, 42, 30)])
@pytest.mark.parametrize("gain", [1.0, 0.3])
def test_adaptive_mask_keeps_skin_and_drops_background(skin, gain):
    d = 60.0
    h, w = round((ROI_TOP + ROI_BOT) * d), round(ROI_W * d)
    img = np.empty((h, w, 3))
    img[:] = (60, 110, 150)  # bluish wall
    img[:, 12:-12] = skin
    bgr = np.clip(img * gain + RNG.normal(0, 1.5, img.shape), 0, 255).astype(np.uint8)[..., ::-1].copy()
    geo, _, ad = SkinMasks()(bgr, np.full((h, w), 255, np.uint8), d)
    face = np.zeros((h, w), bool)
    face[:, 16:-16] = True
    assert (ad > 0)[face & (geo > 0)].mean() > 0.95
    assert (ad > 0)[:, :8].mean() < 0.05


def trace(bpm=72.0, amp=(0.004, 0.010, 0.008), dc=(150.0, 110.0, 90.0), fs=25.0, sec=30, noise=0.0):
    t = np.arange(int(sec * fs)) / fs
    p = np.sin(2 * np.pi * bpm / 60 * t)
    return t, np.array(dc) * (1 + p[:, None] * np.array(amp)) + RNG.normal(0, noise, (len(t), 3))


@pytest.mark.parametrize("bpm", [48.0, 72.0, 130.0])
def test_hr_methods_find_the_pulse(bpm):
    t, x = trace(bpm, noise=0.1)
    for r in bl.windows(t, x, {}):
        assert abs(r["pos"] - bpm) < 3 and abs(r["chrom"] - bpm) < 3


def test_colour_ratio_is_recovered_and_ignores_brightness():
    for scale in (1.0, 0.3):
        t, x = trace(noise=0.05 * scale)
        r = bl.windows(t, x * scale, {})
        assert np.median([v["R/B"] for v in r]) == pytest.approx(0.5, rel=0.1)
        assert np.median([v["acdc"][1] for v in r], axis=0).__abs__() == pytest.approx(0.010, rel=0.15)


def test_windows_skip_long_gaps():
    t, x = trace()
    x[300:400] = np.nan  # 4 s hole from 12 s to 16 s
    c = np.array([r["t"] for r in bl.windows(t, x, {})])
    assert len(c) and not ((c - 5 < 15.9) & (c + 5 > 12.1)).any()


def test_leave_one_person_out():
    person = np.repeat(list("abcdef"), 20)
    ratio = RNG.uniform(0.4, 1.2, 120)
    y = 110 - 25 * ratio
    const = evaluate(bl.leave_one_person_out(person, y), y, person, 95)
    ror = evaluate(bl.leave_one_person_out(person, y, ratio), y, person, 95)
    assert ror["mae"] < 0.3 * const["mae"] and ror["r"] > 0.95
    y2 = y.copy()
    y2[person == "a"] = 60  # a person's own labels must not affect their prediction
    np.testing.assert_allclose(bl.leave_one_person_out(person, y, ratio)[:20], bl.leave_one_person_out(person, y2, ratio)[:20])


def test_ubfc_loaders(tmp_path):
    a, b = tmp_path / "DATASET_1/x", tmp_path / "DATASET_2/subject1"
    a.mkdir(parents=True), b.mkdir(parents=True)
    (a / "gtdump.xmp").write_text("0,70,98,10\n16,71,0,11\n32,72,97,12\n")
    (b / "ground_truth.txt").write_text("1 2 3\n70 71 72\n0 0.5 1\n")
    one, two = next(ubfc1(tmp_path)), next(ubfc2(tmp_path))
    assert one.labels["spo2"].tolist() == [98, 97] and one.labels["spo2_t"].tolist() == [0, 0.032]
    assert two.labels["hr"].tolist() == [70, 71, 72] and "spo2" not in two.labels


def test_flattened_ubfc_and_physdrive_loaders(tmp_path):
    (tmp_path / "subject3__ground_truth.txt").write_text("1 2\n70 71\n5 6\n")
    it = next(ubfc2(tmp_path))
    assert it.person == "subject3" and it.video.name == "subject3__vid.avi" and it.labels["hr_t"].tolist() == [0, 1]
    (tmp_path / "labels").mkdir()
    (tmp_path / "index.csv").write_text("id,subject,category,fps\n0001,7,AS,25\n")
    (tmp_path / "labels/0001.csv").write_text("HR,SPO2,BVP\n70,97,1\n71,0,2\n")
    it = next(physdrive(tmp_path))
    assert it.person == "7" and it.labels["spo2"].tolist() == [97] and it.labels["hr_t"].tolist() == [0, 0.04]


def test_one_crash_does_not_stop_the_others(tmp_path, monkeypatch, capsys):
    from fv2 import jobs
    from fv2.datasets import Item

    def fake(item, *_):
        if item.name == "bad":
            raise RuntimeError("process died")
        return "ok"

    monkeypatch.setattr(jobs, "find_items", lambda name, root: [Item("ubfc1", n, n, tmp_path) for n in ("a", "bad", "c")])
    monkeypatch.setattr(jobs, "isolated", fake)
    assert jobs.run_dataset("ubfc1", tmp_path, tmp_path, None) == 1
    assert capsys.readouterr().out.count(" ok") == 2


def test_isolated_reports_a_failure_from_the_child(tmp_path):
    from fv2 import jobs
    from fv2.datasets import Item

    with pytest.raises(RuntimeError, match="exit code 1"):
        jobs.isolated(Item("ubfc1", "x", "x", tmp_path / "missing.avi"), tmp_path / "o.npz", "none.onnx")


def test_ffmpeg_and_opencv_read_the_same_frames(tmp_path):
    import cv2
    from fv2.extract import ffmpeg_exe, read_frames_cv2, read_frames_ffmpeg

    if not ffmpeg_exe():
        pytest.skip("no ffmpeg")
    f = str(tmp_path / "v.avi")
    vw = cv2.VideoWriter(f, cv2.VideoWriter_fourcc(*"FFV1"), 25, (64, 48))
    src = [np.full((48, 64, 3), (10 * i, 50, 200 - 9 * i), np.uint8) for i in range(12)]
    for x in src:
        vw.write(x)
    vw.release()
    a, b = list(read_frames_cv2(f)), list(read_frames_ffmpeg(f))
    assert len(a) == len(b) == 12
    for (ta, fa), (tb, fb) in zip(a, b):
        assert ta - a[0][0] == pytest.approx(tb, abs=1e-3)
        assert np.abs(fa.astype(int) - fb).max() <= 1


def test_hospital_loader_hides_identity(tmp_path):
    (tmp_path / "all_records.csv").write_text(
        "SHEET,ID,NAME,AGE,GENDER,SKIN TONE,PROTOCOL,PR,SpO2,Video File\n"
        "Abnormal,S_AB1_Dim_x,Jane Q. Doe,71,F,Dark,Resting,88,91%,jane_1.MOV\n"
        "Abnormal,S_AB2,jane q doe,71,F,Dark,Walking,95,,jane_2.mov\n"
        "Normal,S_N1,Sam Roe,30,M,Fair,Resting,70,99,sam.mp4\n"
        "Normal,S_N2,Gone Person,30,M,Fair,Resting,70,99,not_there.mp4\n")
    for n in ("jane_1.MOV", "jane_2.mov", "sam.mp4"):
        (tmp_path / n).touch()
    items = datasets.items("hospital", tmp_path)
    assert len(items) == 3 and len({i.person for i in items}) == 2 and len({i.name for i in items}) == 3
    public = " ".join(f"{i.person} {i.name} {i.info} {i.labels}" for i in items).lower()
    assert not any(w in public for w in ("jane", "doe", "sam", "roe", "s_ab", "s_n1", "71"))
    low = next(i for i in items if i.info["light"] == "Dim")
    assert low.labels["spo2"].tolist() == [91] and low.info["age60"] and low.info["abnormal"]
    assert [i.name for i in items] == [i.name for i in datasets.items("hospital", tmp_path)]


def test_group_guess_and_per_video():
    person, group = np.array(list("aabcdef")), np.array(["n", "n", "n", "n", "x", "x", "x"])
    y = np.array([50.0, 50, 98, 98, 90, 90, 92])
    g = bl.group_guess(person, y, group)
    assert g[0] == 98 and g[-1] == 90  # person a's own 50 is not used for a; f sees only d and e
    rows, first = bl.per_video([{"pos": v, "acdc": None} for v in (60, 62, 100, 80)], ["v1", "v1", "v1", "v2"])
    assert [r["pos"] for r in rows] == [62, 80] and first.tolist() == [0, 3]


def test_single_reading_covers_every_window():
    t, x = trace(sec=20)
    rows = bl.windows(t, x, {"spo2_t": np.array([0.0]), "spo2": np.array([93.0])})
    assert len(rows) > 5 and all(r["ref_spo2"] == 93 for r in rows)


def test_fit_clock():
    lab = {"hr_t": np.array([0, 50.0]), "hr": np.array([70, 71.0])}
    assert fit_clock(lab, 51)[1] == 1.0
    out, scale = fit_clock(lab, 60)
    assert scale == pytest.approx(1.2) and out["hr_t"][-1] == pytest.approx(60) and out["hr"][-1] == 71


def test_save_load_round_trip(tmp_path):
    T = 5
    sig = {"t": np.arange(T) / 30, "mean": np.full((T, 3, 100, 3), 80, np.float32), "count": np.ones((T, 3, 100), np.int32),
           "detected": np.ones(T, bool)}
    save(tmp_path / "a.npz", sig, {"hr_t": [0], "hr": [70]}, {"person": "p"})
    d = load(tmp_path / "a.npz")
    assert d["meta"]["person"] == "p" and d["meta"]["fps"] == pytest.approx(30) and d["spo2"].size == 0
    np.testing.assert_allclose(region_trace(d), 80)
