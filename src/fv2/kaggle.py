"""Check or extract any dataset on a free, private Kaggle CPU job.

    PYTHONPATH=src python -m fv2.kaggle check   <dataset>
    PYTHONPATH=src python -m fv2.kaggle extract <dataset> [number of jobs to share the work, default 1]

The dataset's settings file gives the Kaggle address. Private data runs without internet and without face crops.
"""
import kmodal

app = kmodal.App("fv2")
MODEL = "face_detection_yunet_2023mar.onnx"


def check(name, ref):
    from fv2.check import show

    return show(name, kmodal.input_path(ref))


def extract(name, ref, part=(0, 1)):
    import glob
    import os
    import sys

    from fv2.jobs import run_dataset

    places = [d for d in (os.getcwd(), *sys.path, "/tmp") if d]
    model = next(p for d in places for p in glob.glob(f"{d}/**/{MODEL}", recursive=True))
    failed = run_dataset(name, kmodal.input_path(ref), "cache", model, os.cpu_count() or 4, None, 0, part=part)
    return f"{failed} videos failed"


def job(task, name, part=(0, 1)):
    """Build the Kaggle job for one dataset (or one share of it) from its settings file."""
    from fv2.datasets import config

    cfg = config(name)
    if "kaggle" not in cfg:
        raise ValueError(f"{name}.toml has no 'kaggle' address; use scripts/extract.py for data on this computer")
    fn = {"check": check, "extract": extract}[task]
    options = dict(gpu=None, datasets=[cfg["kaggle"]], include=["configs", "../../models/" + MODEL], private=True,
                   internet=not cfg.get("private", True), timeout=11 * 3600, name=f"fv2-{task}-{name}{f'-{part[0]}' if part[1] > 1 else ''}".replace("_", "-"))
    return app.function(**options)(fn), cfg["kaggle"]


if __name__ == "__main__":
    import sys
    from concurrent.futures import ThreadPoolExecutor

    from fv2.kaggle import job as build  # the job must point at the importable module, not at __main__

    if len(sys.argv) not in (3, 4) or sys.argv[1] not in ("check", "extract"):
        sys.exit(__doc__)
    task, name, n = sys.argv[1], sys.argv[2], int(sys.argv[3]) if sys.argv[1] == "extract" and len(sys.argv) == 4 else 1

    def start(k):
        fn, ref = build(task, name, (k, n))
        try:
            return fn.remote(name, ref, *([(k, n)] if task == "extract" else []))
        except Exception as e:  # one failed share must not hide the others
            return f"job {k} FAILED: {e}"

    with ThreadPoolExecutor(n) as ex:
        print(*ex.map(start, range(n)), sep="\n")
