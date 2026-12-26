# FaceVitals: SP Cup 2027, Round 2

Estimating **heart rate (HR) and blood oxygen (SpO2)** from ordinary RGB face video, for the [IEEE Signal Processing Cup 2027](https://signalprocessingsociety.org/community-involvement/signal-processing-cup).

**Status (26 Dec 2026):** the shared data is ready. On the hospital videos HR beats simple guessing by a small margin (12.3 against 13.5 bpm error); SpO2 does not yet.

| Date | Milestone |
|---|---|
| **16 Jan 2027** | **Round 2 submission** |
| 21 Jan 2027 | Round 2 results |
| 9 Feb 2027 | Three finalists announced |
| 16-21 May 2027 | Final at ICASSP |

## How we work

1. **One person preprocesses** (Rahi). Everybody trains on the same `shared/` files, so results can be compared.
2. **Everybody tries their own ideas** on their own branch.
3. **Each idea saves one small result file** in `results/`. We merge those with Git, compare them, and decide together.

## Start (teammates)

```bash
git clone https://github.com/RaihanulHaque/facevitals-spcup2027.git
```

```bash
pip install -e ".[dev]"
```

```bash
git config core.hooksPath .githooks
```

The last command turns on a check that stops private files from being committed.

The data is in the private Kaggle dataset `rahi007/fv2-shared`. Ask Rahi to add your Kaggle username, then sign in once and download it:

```bash
pip install kaggle && kaggle auth login
```

```bash
kaggle datasets download rahi007/fv2-shared -p shared --unzip
```

In a Kaggle notebook, attach the dataset instead and keep the notebook **private**. Read it with `load("hospital", "/kaggle/input/...")`, using the folder that holds `hospital.npz`.

## The data

| File | Videos | People | Heart rate | Oxygen |
|---|---|---|---|---|
| `shared/hospital.npz` | 199 videos (36 kept for the final test) | 113 | one reading per video | one reading per video |
| `shared/ubfc2.npz` | 42 | 42 | every frame | none |
| `shared/ubfc1.npz` | 8 (all kept for the final test) | 8 | every frame | every frame |
| `shared/physdrive.npz` | 6 | 1 | every frame | every frame |

```python
from fv2.data import load

for v in load("hospital"):
    v["x"]      # colours: (frames, 26, 3), 25 face squares + background, 30 frames a second
    v["hr"]     # heart rate for every frame
    v["spo2"]   # oxygen for every frame
    v["quality"]  # "high" (8 Mbps or more) or "medium" (5 to 8)
    v["split"]  # train, val or test
```

- Hospital videos below 5 Mbps, the contest's own baseline, are left out because compression hides the pulse. 87 of 292 were removed for this, and 6 more because the face was missing.
- 124 of the 199 are high quality. Every result also shows its score on these alone.
- Where readings are continuous, they are interpolated to every frame. A hospital video has **one** reading, so that value is repeated. It adds no new information: count videos, not frames.
- **Never train on `split == "test"`**, and do not change `src/fv2/splits.py`.
- Keep the raw colour levels for oxygen. Do not min-max scale them.

## Train and share a result

```bash
git switch -c yourname/your-idea
```

```bash
python scripts/experiment.py hr pulsenet --extra ubfc2 physdrive --name yourname-idea-v1 --note "what is new"
```

```bash
git add src results && git commit -m "Try your idea"
```

Push the branch and open a pull request. After merging, everybody can see all results:

```bash
python scripts/compare.py
```

To add your own model, copy the `Ridge` class in `src/fv2/models.py` and give it a new name. Model weights are trained on patient data, so share them privately, never in Git.

## Preprocess (Rahi only)

```bash
PYTHONPATH=src python -m fv2.kaggle extract hospital
```

```bash
python scripts/preprocess.py
```

Then upload a new version for the team, saying what changed:

```bash
kmodal upload ./shared fv2-shared -m "what changed"
```

For a new dataset, see [docs/EXTENDING.md](docs/EXTENDING.md).

## Private data

This repo is public. Never commit videos, face images, label sheets, signals, per-person results, model weights or passwords.

## More

- [docs/FINDINGS.md](docs/FINDINGS.md): the contest rules and everything we learned
- [docs/PLAN.md](docs/PLAN.md): what to do next
