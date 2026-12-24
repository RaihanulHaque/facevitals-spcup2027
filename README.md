# FaceVitals: SP Cup 2027, Round 2

Estimating **heart rate (HR) and blood oxygen (SpO2)** from ordinary RGB face video, for the [IEEE Signal Processing Cup 2027](https://signalprocessingsociety.org/community-involvement/signal-processing-cup).

**Status (24 Dec 2026):** research and planning are done. There is no Round 2 code yet and nothing has been trained.

| Date | Milestone |
|---|---|
| **16 Jan 2027** | **Round 2 submission** |
| 21 Jan 2027 | Round 2 results |
| 9 Feb 2027 | Three finalists announced |
| 16-21 May 2027 | Final at ICASSP |

- [docs/FINDINGS.md](docs/FINDINGS.md): what we learned about the task, the Round 1 code, datasets and compute
- [docs/PLAN.md](docs/PLAN.md): what to build next, in order
- [CLAUDE.md](CLAUDE.md): short context for Claude Code sessions

## Start on a new machine

```bash
git clone https://github.com/RaihanulHaque/facevitals-spcup2027.git
```

## Data rule

This repo is public. Never commit videos, face crops, label sheets, per-person results, trained weights from private data, or credentials. `.gitignore` blocks the common file types, but check `git status` before every commit.
