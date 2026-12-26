"""Adding a new hospital and updating a model."""
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from fv2 import datasets, jobs  # noqa: E402
from fv2.check import report  # noqa: E402
from fv2.extract import save  # noqa: E402
from fv2.models import Ridge, VersionStore  # noqa: E402
from fv2.splits import fold_of, split_of  # noqa: E402

RNG = np.random.default_rng(1)


@pytest.fixture
def new_hospital(tmp_path, monkeypatch):
    """A hospital the code has never seen, described by the template alone, with readings through the video."""
    cfg, data = tmp_path / "configs", tmp_path / "data"
    cfg.mkdir(), data.mkdir()
    text = (datasets.CONFIGS / "TEMPLATE.toml").read_text()
    text = text.replace('approval = ""', 'approval = "IRB 1"').replace("# readings", "readings").replace("# [readings]", "[readings]")
    for k in ("time ", "hr =", "spo2 =", "ppg ="):
        text = text.replace("# " + k, k)
    (cfg / "city.toml").write_text(text)
    (cfg / "noapproval.toml").write_text((datasets.CONFIGS / "TEMPLATE.toml").read_text())
    monkeypatch.setattr(datasets, "CONFIGS", cfg)
    (data / "records.csv").write_text("video,patient_id,hr,spo2,age,skin_tone,group,readings_file\n"
                                      "a.mp4,MRN-1001,80,97,70,Dark,patient,a.csv\nb.mp4,MRN-1002,70,98,20,Fair,control,b.csv\n")
    for n in "ab":
        (data / f"{n}.mp4").touch()
        (data / f"{n}.csv").write_text("time_s,hr,spo2,ppg\n0,80,97,1\n1,81,93,2\n2,82,92,1\n")
    return data


def test_new_hospital_needs_only_a_settings_file(new_hospital):
    got = datasets.items("city", new_hospital)
    assert {i.person for i in got} == {"P001", "P002"}
    assert got[0].labels["spo2"].tolist() == [97, 93, 92] and got[0].info["spot"] is False
    assert "1001" not in str([(i.person, i.name, i.info) for i in got])
    out, warn = report("city", new_hospital)
    assert out["videos"] == 2 and any("fewer than 10" in w for w in warn)
    assert "MRN" not in str(out) + str(warn)


def test_private_data_without_approval_is_refused(new_hospital):
    with pytest.raises(PermissionError, match="approval"):
        datasets.items("noapproval", new_hospital)


def test_wrong_column_name_is_explained(new_hospital):
    f = new_hospital / "records.csv"
    f.write_text(f.read_text().replace("patient_id", "MRN"))
    with pytest.raises(KeyError, match="patient_id"):
        datasets.items("city", new_hospital)


def test_changed_delivery_is_refused(new_hospital, tmp_path):
    d = datasets.items("city", new_hospital)[0].info["delivery"]
    sig = {"t": np.arange(3) / 30, "detected": np.ones(3, bool)}
    save(tmp_path / "out/city/P001_1.npz", sig, {}, {"delivery": d})
    with open(new_hospital / "records.csv", "a") as f:
        f.write("c.mp4,MRN-1003,70,98,20,Fair,control,b.csv\n")
    (new_hospital / "c.mp4").touch()
    with pytest.raises(RuntimeError, match="have changed"):
        jobs.run_dataset("city", new_hospital, tmp_path / "out", None)


def test_every_shipped_config_loads():
    assert {"hospital", "ubfc1", "ubfc2", "physdrive"} <= set(datasets.names())
    for n in datasets.names():
        c = datasets.config(n)
        assert c["loader"] == "sheet" or c["loader"] in datasets.LOADERS


def test_people_never_change_split():
    s = [split_of("h", f"P{i:03d}") for i in range(2000)]
    assert s[7] == split_of("h", "P007") and 0.15 < s.count("test") / 2000 < 0.25 and 0.15 < s.count("val") / 2000 < 0.25
    assert split_of("h", "P000", "test") == "test"


def test_update_stays_near_the_old_model_and_versions_can_be_restored(tmp_path):
    x = RNG.normal(size=(300, 3))
    y = 95 + x @ np.array([2.0, -1, 0])
    old = Ridge(low_weight=1).fit(x, y)
    assert np.abs(old.predict(x) - y).mean() < 0.4
    few = x[:4]
    fresh, updated = Ridge().fit(few, y[:4] + 1), Ridge().fit(few, y[:4] + 1, start=old)
    assert np.abs(updated.predict(x) - y).mean() < np.abs(fresh.predict(x) - y).mean()
    store = VersionStore(tmp_path)
    a, b = store.add(old, {}), store.add(updated, {})
    store.use(b), store.use(a)
    assert (a, b, store.current(), store.versions()) == ("v001", "v002", "v001", ["v001", "v002"])
    np.testing.assert_allclose(store.load()[0].predict(x), old.predict(x))


def fake_shared(folder, name, n, slope=-25.0):
    """Videos whose red/blue pulse ratio really does depend on oxygen."""
    from fv2 import data

    t, out = np.arange(12 * 30) / 30, []
    for i in range(n):
        spo2, who = float(RNG.integers(84, 101)), f"P{i:03d}"
        p = np.sin(2 * np.pi * RNG.uniform(1, 1.8) * t)
        rgb = np.array([150, 110, 90.0]) * (1 + p[:, None] * np.array([0.008 * (spo2 - 115) / slope, 0.010, 0.008])) + RNG.normal(0, 0.02, (len(t), 3))
        out.append({"x": np.repeat(rgb[:, None], 26, 1).astype(np.float32), "hr": np.full(len(t), np.nan, np.float32),
                    "spo2": np.full(len(t), spo2, np.float32), "one_reading": True, "person": f"{name}/{who}", "video": f"{name}/{who}_1",
                    "split": split_of(name, who), "fold": fold_of(f"{name}/{who}"), "abnormal": None})
    data.save(out, name, folder)


def test_train_update_and_go_back(tmp_path):
    fake_shared(tmp_path / "c", "hospital", 60)
    fake_shared(tmp_path / "c", "ubfc2", 30)

    def train(*args):
        r = subprocess.run([sys.executable, ROOT / "scripts/train.py", "--shared", tmp_path / "c", "--store", tmp_path / "s", *args],
                           capture_output=True, text=True)
        assert r.returncode == 0, r.stderr
        return r.stdout

    first = train("--data", "hospital")
    assert "v001 is now in use" in first and "WARNING" not in first and "on test people" not in first
    second = train("--data", "hospital", "ubfc2", "--update", "--final")
    assert "current (v001)" in second and "saved as v002" in second and "on test people" in second
    assert "* v001" in train("--use", "v001")
