# Plan to 16 January 2027

## Do first (people, not code)

- [ ] Confirm that every dataset has a licence, or ethics approval and consent, before using it
- [ ] Faculty supervisor emails the LADH request
- [ ] Faculty supervisor requests the full PhysDrive set
- [ ] Ask the organizers for their clinical dataset
- [ ] For new recordings, save the oximeter reading throughout each video, not one number

## Build

- [ ] **1. Extractor v2.** Smaller blocks, several skin masks, a background signal, raw colour mean and spread, and a small face crop. One output format for every dataset. Runs on CPU.
- [ ] **2. Baselines.** Constant guess and ratio-of-ratios for SpO2; POS and CHROM for HR.
- [ ] **3. SpO2 branch.** Per-channel AC/DC features with a small regressor.
- [ ] **4. Joint model.** BlockFormer for HR plus an SpO2 output, giving low readings more weight.
- [ ] **5. Constraints.** Improve low light (C1) and low bandwidth (C5) first.
- [ ] **6. Evaluation.** Person-level splits, a dataset the model never saw, and the four checks in [FINDINGS.md](FINDINGS.md#6-the-spo2-trap).
- [ ] **7. Submission.** `process_round2`, `.mat` and CSV export, IEEE report.

## Weekend goal

Finish step 1 and test it on UBFC-rPPG 1, then get step 2 running. Both work on a Mac without an NVIDIA GPU.
