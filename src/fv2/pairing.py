"""Facts about the private hospital files that need the original sheet: compression, row order, repeated rows.
Runs on Kaggle. Prints totals; the per-video table uses person codes and stays in the private job output."""
import kmodal

from fv2.kaggle import app


def pairing(name, ref):
    import re
    from collections import Counter
    from concurrent.futures import ThreadPoolExecutor
    from pathlib import Path

    import pandas as pd

    from fv2.datasets import config, items
    from fv2.jobs import video_facts

    root, cfg = Path(kmodal.input_path(ref)), config(name)
    c = cfg["columns"]
    t = pd.read_csv(sorted(root.rglob(cfg["sheet"]))[0], encoding="utf-8-sig", dtype=str)
    print("rows", len(t), "| columns", list(t.columns))
    v = t[c["video"]].fillna("").str.strip().str.lower()
    dup = t[v.ne("") & v.duplicated(keep=False)]
    print("rows without a video", int(v.eq("").sum()), "| rows sharing a video", len(dup), "| of those videos, different HR:",
          int(sum(g[c["hr"]].nunique() > 1 for _, g in dup.groupby(v[dup.index]))))
    digits = lambda s: re.findall(r"\d+", str(s))
    a = [(digits(i), digits(Path(str(f)).stem)) for i, f in zip(t["ID"], t[c["video"]]) if isinstance(f, str)]
    print("video name contains the row's ID number:", sum(bool(set(x) & set(y)) for x, y in a), "of", len(a))
    print("shape of video names:", Counter(re.sub(r"[A-Za-z]+", "a", re.sub(r"\d+", "9", Path(str(f)).stem)) for f in t[c["video"]].dropna()).most_common(12))
    print("shape of IDs:", Counter(re.sub(r"\d+", "9", str(i)) for i in t["ID"]).most_common(12))
    print("rows per sheet:", t["SHEET"].value_counts().to_dict())
    row = {x: i for i, x in reversed(list(enumerate(v)))}
    todo = items(name, root)
    with ThreadPoolExecutor(4) as ex:
        facts = list(ex.map(lambda i: video_facts(i.video), todo))
    out = [dict(name=i.name, row=row[i.video.name.lower()], sheet=str(t["SHEET"][row[i.video.name.lower()]]), folder=Counter(i.video.parts).get("", 0),
                hr=float(i.labels["hr"][0]) if len(i.labels["hr"]) else None, spo2=float(i.labels["spo2"][0]) if len(i.labels["spo2"]) else None, **f)
           for i, f in zip(todo, facts)]
    pd.DataFrame(out).drop(columns="folder").to_csv("facts.csv", index=False)
    return len(out)


def round1_split(name, ref):
    """Rebuild which hospital videos Round 1 trained on (its seed and rule), so its models are only scored on
    people they never saw. Saves person codes and split names; prints counts."""
    import re
    from pathlib import Path

    import cv2
    import numpy as np
    import pandas as pd

    from fv2.datasets import config, items

    root, cfg = Path(kmodal.input_path(ref)), config(name)
    t = pd.read_csv(sorted(root.rglob(cfg["sheet"]))[0], encoding="utf-8-sig")
    t = t[t["Video File"].notna()].drop_duplicates("Video File", keep="first").reset_index(drop=True)
    code = {i.video.name.lower(): i for i in items(name, root)}
    t["path"] = t["Video File"].str.lower()
    who = t["NAME"].fillna("").str.lower().str.replace(r"[^a-z]", "", regex=True)
    ident = t["ID"].str.extract(r"(S_(?:N|AB)\d+)")[0].fillna(t["Video File"])
    t["group"] = np.where(who != "", "MM_" + who, "MM_" + ident)
    t["hr_mean"] = pd.to_numeric(t["PR"], errors="coerce").astype(float)

    def seconds(x):
        i = code.get(x) or code.get(x.strip())
        c = cv2.VideoCapture(str(i.video))
        n, f = c.get(cv2.CAP_PROP_FRAME_COUNT), c.get(cv2.CAP_PROP_FPS)
        c.release()
        return n / f if f else 0

    t["sec"] = t["path"].map(seconds)
    t = t[t["sec"] * 30 >= 301].reset_index(drop=True)
    rng, split = np.random.default_rng(2026), {}
    order = t.groupby("group")["hr_mean"].mean().sort_values().index.tolist()
    for i in range(0, len(order), 10):
        block = order[i:i + 10]
        labs = (list(rng.permutation(["train"] * 7 + ["val"] + ["test"] * 2)) if len(block) == 10
                else list(rng.choice(["train", "val", "test"], len(block), p=[0.70, 0.10, 0.20])))
        split.update(zip(block, labs))
    t["split"] = t["group"].map(split)
    t["name"] = [(code.get(x) or code.get(x.strip())).name for x in t["path"]]
    t[["name", "split"]].to_csv("round1_split.csv", index=False)
    return len(t), t["split"].value_counts().to_dict(), "expected 290: train 201, val 31, test 58"


if __name__ == "__main__":
    import sys

    from fv2 import pairing as this
    from fv2.datasets import config

    task = sys.argv[1] if len(sys.argv) > 1 else "pairing"
    ref = config("hospital")["kaggle"]
    job = app.function(gpu=None, datasets=[ref], private=True, internet=False, timeout=1800, include=["configs"],
                       name="fv2-" + task.replace("_", "-"))
    print(job(getattr(this, task)).remote("hospital", ref))
