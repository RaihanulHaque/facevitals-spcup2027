# Findings

Last updated: 24 December 2026

## 1. What Round 2 asks for

From the [official document](https://signalprocessingsociety.org/sites/default/files/2026-10/2027-SP-Cup-Official-Document-FaceVitals.pdf):

- Estimate HR and SpO2 together from RGB face video, and compare with pulse oximeter readings.
- Metrics listed for the baseline task: MAE, RMSE, Pearson r and Bland-Altman limits.
- Submit an IEEE-format report, code, and `.mat` files containing video, ROI, reference, output, metrics and params, plus the matching video and CSV files.
- Constraints: C1 low light, C2 skin tone, C3 several faces, C4 low resolution, C5 low bandwidth, C6 older skin, C7 masks. Round 1 required at least two, and covering more counts in grading.
- Data a team collects itself needs ethics (IRB) approval and informed consent. The organizers check the documents.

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

## 4. Why to extract the signals again

- The skin mask uses fixed YCrCb limits (Y >= 20, Cr 133-173, Cb 77-127). It may drop dark skin and dim faces, and dropped pixels cannot be recovered from the saved data.
- Only 25 large blocks are saved, so smaller regions cannot be tried later.
- There is no separate background signal, which would help tell lighting changes from skin changes.

## 5. Datasets

| Dataset | What the team has | SpO2 labels | Access |
|---|---|---|---|
| [UBFC-rPPG](https://sites.google.com/view/ybenezeth/ubfcrppg) 1 | 8 videos, 8 people | Continuous | Open |
| UBFC-rPPG 2 | 42 videos, 42 people | None | Open |
| [PhysDrive](https://github.com/WJULYW/PhysDrive-Dataset) | 6 videos, 1 person | Continuous | Full set (48 drivers) needs an agreement |
| [LADH](https://github.com/McJackTang/FusionVitals) | Not yet | Yes | 240 videos, 21 people, 133 GB; faculty must email the agreement |
| [SUMS](https://github.com/thuhci/SUMS) | Not yet | Yes, with drops below 92% | 80 face and finger videos, 10 people; terms not checked |
| Organizers' clinical data | Not yet | Not confirmed | Signed agreement |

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
