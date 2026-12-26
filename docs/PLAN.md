# Plan to 16 January 2027

## Do first (people, not code)

- [ ] Confirm that every dataset has a licence, or ethics approval and consent, before using it
- [ ] Faculty supervisor emails the LADH request
- [ ] Faculty supervisor requests the full PhysDrive set
- [ ] Request VIPL-HR: 107 people with SpO2 recorded during the video, the largest such set found so far
- [x] Ask the organizers for their clinical dataset
- [ ] For new recordings, save the oximeter reading throughout each video, not one number
- [ ] Ask for the original, uncompressed hospital videos: below 2 Mbps no pulse was found ([findings](FINDINGS.md#compression-hides-the-pulse))

## Build

- [x] **1. Extractor v2.** Smaller blocks, several skin masks, a background signal, raw colour mean and spread, and a small face crop. One output format for every dataset. Runs on CPU.
  - `scripts/extract.py` runs it locally; `python -m fv2.kaggle extract <dataset>` runs it as a free private Kaggle CPU job. All 56 open videos are done.
- [x] **2. Baselines.** Constant guess and ratio-of-ratios for SpO2; POS and CHROM for HR.
  - `scripts/baselines.py`. Results are in [FINDINGS.md](FINDINGS.md#8-round-2-baselines).
- [ ] **3. SpO2 branch.** Per-channel AC/DC features with a small regressor.
  - `scripts/train.py` and versioned models are ready; see [EXTENDING.md](EXTENDING.md). The first version (seven pulse numbers per video) does not beat guessing on the hospital videos; see [FINDINGS.md](FINDINGS.md#9-first-results-on-the-organizers-hospital-videos). Next: get a reliable pulse on those videos (step 4, HR part), then retry.
- [ ] **4. Joint model.** BlockFormer for HR plus an SpO2 output, giving low readings more weight.
- [ ] **5. Constraints.** Improve low light (C1) and low bandwidth (C5) first.
- [ ] **6. Evaluation.** Person-level splits, a dataset the model never saw, results per skin type and for ages 60+, model size and speed, and the four checks in [FINDINGS.md](FINDINGS.md#6-the-spo2-trap).
- [ ] **7. Submission.** `process_round2`, `.mat` and CSV export with the exact file names and variables in [FINDINGS.md](FINDINGS.md#1-what-round-2-asks-for), IEEE report.

## Next

1. Everybody trains on the shared data and saves results in `results/`; see the [README](../README.md).
2. Train the Round 1 BlockFormer design from the beginning on the shared data. On hospital people neither had seen, it did better than our small network.
3. Prepare changed copies of the videos for the difficult conditions (low light, low resolution, low bandwidth, masks).
4. Start the report and the submission files.
