# Findings

Last updated: 26 December 2026

## 1. What Round 2 asks for

From the [official document](https://signalprocessingsociety.org/sites/default/files/2026-10/2027-SP-Cup-Official-Document-FaceVitals.pdf), read in full on 26 December 2026 (final version):

**Task.** Estimate HR and SpO2 together from RGB face video, with no thermal or contact sensor, and compare with pulse oximeter readings.

**How Round 2 is scored.** The document gives no points formula or target error for Round 2. A jury judges it. What it does say:

- Metrics to report: MAE, RMSE, Pearson r and Bland-Altman limits (listed for the baseline HR task).
- For Round 1, the "least deviation from standard medical equipment" got higher consideration, along with innovation, feasibility and clear documentation.
- The number of constraints handled counts in grading (Round 1 required at least two).
- The final uses six equally weighted criteria: innovation and thorough experiments; validation performance; test performance; **model and time complexity**; report; presentation.

**Constraints and what each one asks us to report**

| | Condition | Requirement |
|---|---|---|
| C1 | Low light | 50 lux or less |
| C2 | Skin tone | Accuracy per skin type, not only one pooled number |
| C3 | Several faces | Follow one chosen person and ignore the others |
| C4 | Low resolution | 640x480 or less, stress case 320x240 |
| C5 | Low bandwidth | 500 kbps or less and 10 fps or less |
| C6 | Older skin | Ages 60-70+, accuracy reported separately |
| C7 | Masks | At least 40% of the lower face covered |

**What to submit**

- An IEEE conference-format report, covering method and results, plus the code.
- `process_round2.m` (the document allows MATLAB or Python for the Round 1 script and does not repeat this for Round 2).
- `Round2_[Condition]_[Constraint].mat` in `/Round2_HR_SpO2/`, holding `facial_video`, `roi_data` (forehead, cheeks), `reference_signal`, `processed_signal`, `metrics` and `params` (resolution, frame rate, lux, distance, Fitzpatrick type, age, constraints).
- Matching `target_video.mp4`, `reference_signal.csv` and `processed_output.csv`, with HR and SpO2.
- Data a team collects itself needs ethics (IRB) approval and informed consent. The organizers check the documents.

The final round adds blood pressure and a live demonstration, so the system should stay small and fast.

## 2. Round 1 system

1. Find the face with YuNet, level the eyes, and cut a face region.
2. Split it into 5 x 5 = 25 blocks. For every frame, save each block's skin colour sum and skin pixel count.
3. Turn each 10 s clip into a 3 x 25 x 300 map (YUV, blocks, frames).
4. Predict HR with BlockFormer, a 0.71 M parameter network. The final result is a six-model ensemble with Viterbi smoothing.

Clip-level HR error of the final ensemble on the public test sets:

| Dataset | Test videos | MAE (bpm) | Pearson r |
|---|---|---|---|
| UBFC-rPPG 1 | 8 | 3.22 | 0.97 |
| UBFC-rPPG 2 | 8 | 3.33 | 0.95 |
| PhysDrive | 1 | 3.77 | 0.30 |

These are small test sets, so treat the numbers as rough.

On videos with simulated problems (29-video test subset), the ensemble's MAE was:

| Condition | MAE (bpm) |
|---|---|
| Clean | 5.90 |
| Mask / VGA / QVGA / wrinkle | 5.83 to 6.28 |
| Low light | 11.58 |
| Combined | 13.70 |
| Low bandwidth | 16.76 |
| Very dark | 23.54 |

**Low light and low bandwidth are the weak constraints.**

## 3. Why the Round 1 input does not suit SpO2

HR depends on how fast the skin colour pulses. SpO2 depends on how strong the pulse is in one colour compared with another, relative to the average brightness (the AC/DC ratio of each channel).

`to_maps` in `b3_blockmodels.py` scales every row to 0-1. HR survives this, but the AC/DC ratios are lost. The saved block signals are taken before that step and still hold the raw colour levels, so they are enough for a first SpO2 test.

RhythmNet, which the Round 1 input follows, uses the same 0-255 min-max scaling, so it is a guide for HR and not for SpO2.

## 4. Why to extract the signals again

- The skin mask uses fixed YCrCb limits (Y >= 20, Cr 133-173, Cb 77-127). It may drop dark skin and dim faces, and dropped pixels cannot be recovered from the saved data.
- Only 25 large blocks are saved, so smaller regions cannot be tried later.
- There is no separate background signal, which would help tell lighting changes from skin changes.

### Skin mask check (25 December)

Share of the face region each mask keeps, on **one synthetic SCAMPS clip** with simulated sensor noise:

| Light level | Round 1 fixed limits | Adaptive (v2) |
|---|---|---|
| 100% | 82% | 72% |
| 50% | 42% | 71% |
| 17% | 1% | 74% |
| 8% | 0% | 75% |

The fixed limits lose almost the whole face in low light, which may explain part of the Round 1 low-light error. Making the skin darker without dimming the scene did not hurt them (81%), but that was one simulated tint, not real dark skin.

Keeping the pixels does not bring the pulse back by itself: at 8% light POS fails with every mask. Repeat this on real videos before relying on it.

## 5. Datasets

| Dataset | What the team has | SpO2 labels | Access |
|---|---|---|---|
| [UBFC-rPPG](https://sites.google.com/view/ybenezeth/ubfcrppg) 1 | 8 videos, 8 people | Continuous | Open |
| UBFC-rPPG 2 | 42 videos, 42 people | None | Open |
| [PhysDrive](https://github.com/WJULYW/PhysDrive-Dataset) | 6 videos, 1 person | Continuous | Full set (48 drivers) needs an agreement |
| [LADH](https://github.com/McJackTang/FusionVitals) | Not yet | Yes | 240 videos, 21 people, 133 GB; faculty must email the agreement |
| VIPL-HR ([RhythmNet paper](https://arxiv.org/abs/1910.11515)) | Not yet | HR, SpO2 and pulse wave, recorded with the video | 2,378 colour videos, 107 people, about 48 GB compressed; on request from the authors |
| [SUMS](https://github.com/thuhci/SUMS) | Not yet | Yes, with drops below 92% | 80 face and finger videos, 10 people; terms not checked |
| Organizers' clinical data | 292 videos, 192 people | One HR and one SpO2 reading per video, taken during the video | Signed agreement |

The public data in hand has SpO2 labels for only **9 people**, which is too few to train on. PhysDrive's authors also say its SpO2 values cover a narrow range.

## 6. The SpO2 trap

Most people sit at 95-100%, so a model that always answers "98%" gets a low error while measuring nothing. Always report:

1. the error of a constant guess on the same test set,
2. Pearson r,
3. the error on readings below 95%,
4. results split by person, never by clip.

If low readings come mostly from ill people, the model may learn who looks ill instead of measuring oxygen. Test within each health group too.

Published reference: [Cheng et al. 2024](https://www.ncbi.nlm.nih.gov/pmc/articles/PMC10968547/) report 1.274% MAE on VIPL-HR. A [later review](https://www.researchgate.net/publication/411802419_RGB-Only_rPPG_for_Contactless_SpO2_Estimation_A_Critical_Review_of_Optical_Constraints_Calibration_Dependence_and_Clinical_Validation) says that model's error rises to 3.077% below 95%. Both figures come from search summaries; check the papers before citing them.

## 7. Compute

One BlockFormer trains in about 2.7 minutes on a Kaggle T4. The full Round 1 notebook took 58 minutes with face extraction already cached.

| Option | Use it for |
|---|---|
| Kaggle CPU | Signal extraction |
| Kaggle GPU, through [kmodal](https://github.com/RaihanulHaque/kmodal) | Training; free quota of about 30 hours a week |
| University GPU server | Several small experiments at once |
| [Modal](https://modal.com/pricing) | Overflow and final runs |

Modal estimate with 4 CPU cores and 16 GB RAM: about $0.86 an hour on a T4, or roughly $0.82 for one full Round 1 run. Data is the limit here, not GPU time.

## 8. Round 2 baselines

25 December 2026. Nothing here is trained except a straight-line fit for SpO2. 10 s windows, 1 s step.

### HR: MAE in bpm (Pearson r)

| Dataset | People | Method | Whole face region | Round 1 mask | Adaptive mask |
|---|---|---|---|---|---|
| UBFC-rPPG 1 | 8 | POS | 4.11 (0.82) | 5.30 (0.87) | 4.19 (0.82) |
| UBFC-rPPG 1 | 8 | CHROM | 4.41 (0.90) | 5.56 (0.87) | 5.19 (0.82) |
| UBFC-rPPG 2 | 42 | POS | 5.34 (0.85) | 4.92 (0.86) | 4.09 (0.91) |
| UBFC-rPPG 2 | 42 | CHROM | 5.73 (0.83) | 5.23 (0.85) | 4.27 (0.90) |
| PhysDrive | 1 | POS | 12.36 (-0.04) | 12.08 (-0.03) | 12.91 (-0.12) |
| PhysDrive | 1 | CHROM | 14.66 (-0.07) | 14.33 (0.01) | 16.17 (-0.02) |

- The adaptive mask is best on UBFC-rPPG 2, but not on UBFC-rPPG 1 or PhysDrive. Keep all three masks.
- On the driving videos neither method follows the heart rate at all.

### SpO2: UBFC-rPPG 1, leave one person out, adaptive mask

| Method | MAE (%) | RMSE (%) | Pearson r |
|---|---|---|---|
| Constant guess | 1.02 | 1.18 | not meaningful |
| Ratio of ratios, red/blue | 0.94 | 1.10 | -0.43 |
| Ratio of ratios, red/green | 0.98 | 1.13 | -0.58 |

**The ratio method has not been shown to measure oxygen here.** The gain over guessing is under 0.1 points with only 8 people, and the correlation is negative. Every reading is between 95% and 99%, so the error below 95% cannot be tested. The open data in hand cannot settle SpO2; it needs more people and lower readings.

(The constant guess is a different constant for each left-out person, which by itself produces a negative r.)

### The colour ratio is fragile

On one synthetic clip, enlarging the video or changing the skin mask edge slightly moved the red/blue pulse ratio a lot (0.5 to 3.7 for the whole face region), while the heart rate barely changed between masks. A single ratio per video is therefore a weak basis for SpO2. The SpO2 model should combine many blocks and windows, and measure how reliable each one is. Speed-ups that alter the masks or landmarks need testing on real SpO2 labels first.

## 9. First results on the organizers' hospital videos

26 December 2026. 292 videos, 192 people, one heart rate and one SpO2 reading per video. Signal extraction had no failures. The face was found in fewer than 90% of frames in 6 videos, and 3 videos gave no usable signal.

### HR: per video, all 289 usable videos

| Method | Whole face region | Round 1 mask | Adaptive mask |
|---|---|---|---|
| POS, MAE in bpm (r) | 17.89 (0.20) | 17.83 (0.19) | 17.18 (0.31) |
| CHROM, MAE in bpm (r) | 23.69 (0.10) | 23.67 (0.05) | 22.86 (0.19) |

- **Both are worse than a constant guess**, which gets 11.9 bpm on the training and validation people (POS there: 19.5, using one averaged spectrum per video).
- The estimates are mostly too low (bias about -14 bpm for POS). Errors are largest for fast heart rates, where slow colour changes are picked instead of the pulse.
- The videos with the clearest peak do better, but only 41% of that top third are within 5 bpm. Slow movement or light changes are the likely cause. The readings were taken during the videos, so timing should not explain it.

### SpO2: 5-fold by person, repeated 20 times, test people left out (229 videos, 145 people, 33 low readings)

| Method | MAE (%) | MAE below 95% | Mean of low and normal error |
|---|---|---|---|
| Constant guess | 1.78 | 6.39 | 3.70 |
| Health group, median | 1.69 | 4.70 | 2.94 |
| Health group, same regression | 1.96 | 2.90 | 2.35 |
| Pulse features (`ridge`, `pulse-v1`) | 2.56 | 4.19 | 3.24 |
| Health group + pulse features | 1.95 | 2.94 | 2.36 |

**The pulse features have not been shown to measure oxygen.** Adding them to the health group changes nothing (2.36 against 2.35). Inside the groups the correlation is 0.19 (normal) and -0.03 (abnormal). The better error below 95% comes from giving low readings more weight, not from the video.

SpO2 depends on the pulse being found, and on these videos it often is not. Fix the heart rate first.

### HR: a small trained network (`pulsenet`, 26,513 weights)

5-fold by person, test people left out. Input: relative colour change of 25 face blocks and the background. `scripts/experiment.py` (the script used then was replaced).

| Scored on | Method | MAE (bpm) | r | Within 5 bpm |
|---|---|---|---|---|
| UBFC-rPPG 2 (36 people) | Constant guess | 14.91 | - | 17% |
| | POS | 2.71 | 0.97 | 91% |
| | `pulsenet` | 3.48 | 0.92 | 80% |
| Hospital (227 videos, 143 people) | Constant guess | 12.10 | - | 29% |
| | POS | 17.89 | 0.28 | 22% |
| | `pulsenet`, hospital only | 12.41 | 0.01 | 27% |
| | `pulsenet`, plus open data | 11.96 | 0.14 | 31% |
| | `pulsenet`, plus open data, training without videos POS misses by over 20 bpm | 11.80 | 0.25 | 34% |

**The network learns on UBFC-rPPG 2 but does not beat a constant guess on the hospital videos** (best gain 0.30 bpm; 95% range from 1.28 better to 0.76 worse).

What we know about the cause:

- At the true rate the green colour change is similar to UBFC-rPPG 2 (0.11% against 0.09%), but the noise beside it is about 2.7 times larger (0.069% against 0.025%).
- The noise hardly follows the background (r 0.13), so room lighting is not the main source.
- The tracked face points shake more (1.26% of eye distance against 0.72%). Subtracting face movement and background from the colour signal lowers the POS error from 16.89 to 14.49 bpm. That helps, but not enough.
- Low light and skin type do not explain it: all groups do about equally badly.
- Compression varies widely: a quarter of the videos are at or below about 1.7 Mbps, half are above 7.9. Its effect on the error has not been tested.

### Steadier face tracking: less noise, same heart rate error

`src/fv2/steady.py` follows small points on the skin and uses the detector only against slow drift. Trial: 40 hospital videos (one per person, chosen by hash, no test people) and 10 UBFC-rPPG 2 videos, old and new tracking on the same frames.

| | Noise near the pulse rate, change | POS MAE, old | POS MAE, new |
|---|---|---|---|
| Hospital (40) | about 40% lower | 19.47 | 20.10 (change 0.63, 95% range -3.27 to 4.50) |
| UBFC-rPPG 2 (10) | about 20% lower | 2.80 | 2.05 |

On the hospital videos the signal at the true rate fell too, so the heart rate did not improve. The 292 videos were not redone. The old tracker stays the default (`track="old"` in `jobs.py`).

### Compression hides the pulse

"Fit" says how much stronger the POS spectrum is at the video's own reading than expected; "chance" uses readings shuffled between videos. 222 videos, test people left out.

| Bit rate | Videos | Fit (chance) | POS MAE | POS within 5 bpm |
|---|---|---|---|---|
| Below 2 Mbps | 52 | 0.08 (0.09) | 23.7 | 12% |
| 2 to 8 Mbps | 77 | 0.27 (0.04) | 24.8 | 14% |
| 8 to 14 Mbps | 58 | 0.55 (-0.13) | 14.2 | 34% |
| Above 14 Mbps | 35 | 0.56 (-0.02) | 18.5 | 34% |

- **Below 2 Mbps no pulse was detected.** Nearly all of these are 480x848, so small size and compression cannot be told apart here. Original files would help more than a better model.
- **The readings belong to their videos.** The fit is 0.35 for the right row of the sheet and at most 0.12 for the five rows before and after. It is also best with no clock correction.
- Even above 8 Mbps, POS is worse than a constant guess (13.2 bpm in that group), so compression is not the only problem.
- C5 (500 kbps or less) is harsher than anything in this set, so expect HR to fail there unless the pulse is measured before compression, on the device.

`python -m fv2.pairing` collects these facts in a private Kaggle job. Person codes must stay the same between extractions, or test people could move into training; `person_ignore` in `hospital.toml` fixes the rule, and all 292 codes were checked.

### HR: first small gain over guessing

`pulsenet` with three random starts, open data added, trained without videos that POS misses by over 20 bpm. Scored on all videos, 5-fold by person, test people left out.

| Scored on | Videos | Constant guess MAE | `pulsenet` MAE (r) | Change (95% range) |
|---|---|---|---|---|
| 2 Mbps and above | 173 | 13.25 | 11.95 (0.35) | -1.30 (-2.16 to -0.46) |
| Below 2 Mbps | 54 | 8.41 | 11.48 (-0.14) | +3.07 (0.80 to 5.17) |
| All | 227 | 12.10 | 11.84 (0.24) | -0.26 (-1.12 to 0.73) |
| All, typical value given below 2 Mbps | 227 | 12.10 | 11.11 (0.33) | -0.99 (-1.61 to -0.31) |

**The gain is real enough to build on but far from useful accuracy.** The 2 Mbps limit and this training setup were chosen after looking at these same people, so the gain is probably a little flattering. Confirm it once on the test people when the model is final. Training only on videos above 2 or 8 Mbps did not help.

### The Round 1 model on the same hospital videos

One Round 1 network (`F50`, seed 44, 0.71 M weights) run on our v2 signals, rebuilt to its input format. On UBFC-rPPG 1 this copy gets 3.31 bpm per 10 s clip, against 3.22 reported for the six-model ensemble, so the rebuild is close. Its hospital split was rebuilt from its seed (201 / 31 / 58 videos, matching its log). Our own test people are left out. One heart rate per video:

| Scored on | Videos | Constant guess | `pulsenet` | Round 1 model (r) |
|---|---|---|---|---|
| People Round 1 trained on (not a fair test) | 163 | 12.17 | 11.93 | 9.51 (0.63) |
| **People Round 1 never saw** | 43 | 11.47 | 12.97 | **11.43 (0.33)** |
| of those, 2 Mbps and above | 31 | 13.03 | 13.03 | 11.12 (0.48) |

- On unseen people Round 1 equals a constant guess (difference -0.03, 95% range -2.09 to 2.79) and beats `pulsenet` by 1.61 (0.34 to 3.01).
- **Two different networks hit the same limit**, which points to the videos and single readings more than to the model. It does not prove it.
- The low Round 1 averages came from mixing in UBFC-rPPG clips. The hospital result was not reported on its own in its log.
- The Round 1 version of POS is better than ours on these 43 videos (13.21 against 16.88), so our POS baseline understates what a simple method can do.
- **Test people:** Round 1 trained on many of our test people. Any model built on its weights may only be scored on people outside both training sets.

### Shared data (26 December 2026)

Limit: 5 Mbps, the contest's own baseline. 199 hospital videos, 113 people, 35 videos below 95% SpO2; 124 are high quality (8 Mbps or more). With the 36 test videos left out, 163 remain. First results, 5-fold by person, lower is better:

| Target | Method | All 163 | Change against guessing (95% range) | High quality, 93 | Medium quality, 70 |
|---|---|---|---|---|---|
| HR (MAE, bpm) | Constant guess | 13.46 | | 13.23 | 13.77 |
| | POS | 16.94 | 3.48 (0.52 to 6.47) | 13.85 | 21.06 |
| | `pulsenet` | 12.34 | -1.13 (-2.13 to -0.09) | 12.11 | 12.64 |
| SpO2 (mean of low and normal error) | Constant guess | 4.01 | | 4.17 | 3.36 |
| | Health group only | 3.00 | | | |
| | `ridge` | 3.33 | -0.68 (-0.94 to -0.42) | 3.41 | 2.63 |

- **HR beats guessing by a small margin**, still far from useful accuracy.
- **SpO2 has not been shown to work:** it loses to simply knowing who is ill.
- An earlier version used only the 124 high-quality videos. Adding the medium ones did not clearly change the error on the high-quality ones (`pulsenet` 11.82 before, 12.11 now); its main benefit is more people and a narrower range.
