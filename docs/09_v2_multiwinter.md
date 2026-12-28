# 9 · v2: four training winters (multi-winter extension)

v2 was added in release v1.1.0. **v1 (docs 01–08) remains the pre-registered study; v2 changes no v1 number.**
* The v2 protocol was frozen on 19 Dec 2026, after the v1 test opening and before any v2 training. See
  [`03_multiwinter_extension/protocol_v2.json`](../03_multiwinter_extension/protocol_v2.json).
* Code and the list of every script: [`03_multiwinter_extension/`](../03_multiwinter_extension/README.md).

## 9.1 Question and design

**Question:** was v1 limited by training data? On the v1 test winter, U-Net fill beat IDW by only +0.006 IoU,
which was a tie.

**Design.** We added three MAIAC winters (2020-21, 2021-22, 2022-23) and used **leave-one-winter-out (LOWO)** over
the four development winters 2020-21 to 2023-24.
* **Folds:** each winter is held out in turn, and models train on the other three.
* **Threshold:** the 90th percentile of the training winters (0.499–0.529 by fold).
* **Tuning:** checkpoints and cut-offs are chosen on inner-validation cases of the training winters only.
* **Unchanged from v1:** architecture, inputs, the budget of at least 5,000 gradient steps (rounded up to whole epochs, so the runs took 5,448–6,130; in 27 of 28 runs, seed 7 included, the lowest inner-validation loss was at the last epoch), and the scoring (per-date
  pooling, dates averaged, 2,000-sample bootstrap over dates, paired differences).
* **2024-25:** never used for training or tuning. It was scored once with the final models as a labelled
  **post-hoc second look**, because v1 had already opened it.
* **New experiment:** a U-Net that also receives the previous and next overpass (four extra channels), compared
  with the current-pass U-Net fill.

![Data per winter](images/v2/fig_p2_data_per_winter.png)

## 9.2 Step 0: more patches from the same winter do not help

With an equal number of training steps, training on 25%, 50% or 100% of the 2023-24 patches gives the same validation
IoU (0.569–0.574). The differences are smaller than the difference between two seeds.

![Learning curve](images/v2/fig_p3_learning_curve.png)

## 9.3 Main result: U-Net fill is best overall and beats IDW in every held-out winter

The table covers all four held-out winters together: 95 dates in total, and IoU over the 74 dates where IoU is
defined.

| Method | MAE ↓ | IoU ↑ | Range of IoU across winters |
|---|---:|---:|---|
| **U-Net fill** | **0.0261** | **0.520** | 0.434–0.572 |
| U-Net fill (CAMS base) | 0.0268 | 0.514 | 0.416–0.571 |
| U-Net fill + time | 0.0270 | 0.504 | 0.407–0.550 |
| CAMS-anchored IDW | 0.0286 | 0.503 | 0.404–0.559 |
| U-Net segment | – | 0.501 | 0.405–0.549 |
| IDW | 0.0293 | 0.490 | 0.388–0.543 |
| CAMS + offset | 0.0531 | 0.250 | 0.161–0.330 |

![LOWO per winter](images/v2/fig_p4_v2_lowo_iou.png)

![Paired differences](images/v2/fig_v3_paired_differences.png)

* **U-Net fill − IDW:** +0.030 IoU [+0.022, +0.040], positive in every held-out winter. MAE −0.0032 [−0.0035, −0.0029].
* **Q1 replicated:** U-Net fill − U-Net segment = +0.019 [+0.012, +0.027].
* **Second seed** (a rule fixed before training): U-Net fill − IDW = +0.028 [+0.019, +0.037]. The main result
  replicates.

## 9.4 The time input does not help

![Seed repeat](images/v2/fig_v4_seed_repeat.png)

* **Time-input U-Net − U-Net fill:**
  * seed 42: −0.016 [−0.025, −0.008];
  * seed 7: −0.004 [−0.010, +0.003].
* By the rule fixed before the repeat, the result is **no clear difference**. The seed-42 deficit depends on the
  seed.
* **Why the time input does not help** (`13_time_diagnosis.py`, figure below):
  * the neighbouring overpass is close in time: median 1.6–2.7 h. Only about 40% of neighbours less than 12 h away are from the other satellite. This share was checked for 2023-24 and 2024-25 only; the 2020-23 winters were not checked;
  * but as an estimate of the hidden AOD it is about 3× worse than IDW: absolute error 0.07–0.10 against 0.02–0.03;
  * a possible reason, not tested: AOD changes between passes, and Terra and Aqua retrievals differ.

![Time diagnosis](images/v2/fig_v6_time_diagnosis.png)

## 9.5 Differences between winters are mostly a metric effect

![Prevalence vs IoU](images/v2/fig_v1_prevalence_vs_iou.png)

The same method's IoU varies by about 0.14 across winters, more than the methods differ from each other.
* U-Net fill's IoU tracks the share of truly high pixels in the gaps: from 3.1% in 2021-22 (IoU 0.434) to 15.2% in
  2020-21 (IoU 0.572). The correlation is r = 0.98, but over only four winters.
* 2024-25 is much hazier: mean AOD 0.44 against 0.27–0.35 in the other winters, and 41% of pixels are high.

![Winter conditions](images/v2/fig_v2_winter_conditions.png)

**Absolute IoU must not be compared across winters, or between v1 and v2.** Only paired differences on the same
cases can be compared.

## 9.6 Second look at 2024-25 (post-hoc)

With the final models trained on all four development winters, the U-Net fill margin over IDW on 2024-25 is
**+0.020 [+0.013, +0.028]** (IoU defined on 23 of 28 dates), against +0.006 in the v1 test. These are not matched comparisons: the threshold (0.517 against 0.462), the cases and the number of training steps differ. Scored at 0.462, the v2 margin is about +0.013; that figure uses the untuned cut-off 0.462 on 26 dates, while the v1 +0.006 uses the tuned cut-off 0.452.

![v1 vs v2 margins](images/v2/fig_p5_v1_vs_v2_margins.png)

* This is consistent with more *winters* helping where more patches from the same winter did not, but it does not isolate that effect.
* **This is not an independent test:** the winter had already been opened before v2 was designed. A clean test
  needs a new winter (2025-26).

## 9.7 Real cloud with the v2 models

![Real cloud v2](images/v2/fig_v5_real_cloud_v2.png)

* **Occurrence:** 65–80% of 64 × 64 km windows are fully cloudy in every winter. The 20–65% regime that the
  benchmark simulates covers only 2.5–7.8%.
* **With real Hanoi cloud shapes,** U-Net fill beats IDW in all three cloud bins (+0.028, +0.017, +0.026).
* **Under 65–99% cloud,** the CAMS-anchored methods lead. Even so, the best IoU under 90–99% cloud is only 0.28.
* **Under full cloud,** CAMS raw beats the "everything is high" map slightly: 0.184 against 0.116. On
  the v1 test the paired difference was a tie (with empty-union dates dropped or counted as 1), so neither result should be over-read.

## 9.8 Where the U-Net helps and fails

**Which cases.** `15_case_gallery.py` uses only held-out cases that have at least 150 truly high and 150 not-high
hidden pixels: 1,127 cases. It scores all of them and picks examples by fixed rules, so they are not hand-picked.

**Overall.** U-Net fill beats IDW in 72% of these cases.

**Distance to visible pixels matters most** (Spearman −0.45). The table is descriptive: per-case medians, with no significance test.

| Mean distance to a visible pixel | Cases | Median IoU, IDW | Median IoU, U-Net fill |
|---|---:|---:|---:|
| ≤ 4 km | 809 | 0.712 | **0.738** |
| 4–8 km | 160 | 0.565 | **0.584** |
| 8–16 km | 127 | **0.333** | 0.322 |
| > 16 km | 31 | **0.170** | 0.102 |

**Example maps.** Each row shows, from left to right: the truth, the visible input, IDW, U-Net fill, and the two
high-AOD maps. In the maps, green = correct high, orange = false alarm, purple = miss.

**Correct.** These are easy cases for every method: the gaps are close to visible pixels, and only 2–4% of hidden
pixels lie near the threshold.

![Correct](images/v2/fig_v7_gallery_correct.png)

**False alarms.** The visible part is the edge of a plume, and the hidden part is clean air. Both methods carry
"high" into the gap.

![False alarms](images/v2/fig_v7_gallery_false_alarm.png)

**Misses.** The plume lies entirely inside the gap, so no spatial method has the information to find it.

![Misses](images/v2/fig_v7_gallery_missed.png)

**U-Net helps.** The U-Net follows a band-shaped plume, while IDW spreads the high values in every direction.

![U-Net helps](images/v2/fig_v7_gallery_unet_helps.png)

**U-Net hurts.** The U-Net pulls values towards the patch average and misses peaks. This is consistent with training
on an L1 loss.

![U-Net hurts](images/v2/fig_v7_gallery_unet_hurts.png)

**Far gaps.** Here a lower MAE does not give a better high-AOD map. The two examples are neighbouring patches of
the same image.

![Far gaps](images/v2/fig_v7_gallery_far_gap.png)

## 9.9 What v2 does not show

* **No independent test:** 2024-25 had already been opened.
* **One seed per architecture,** except U-Net fill and the time-input U-Net, which have two. Differences below about
  0.01 IoU between architectures are not reliable.
* **Simulated gaps:** the truth is always a clear-sky retrieval.
* **IoU depends on the high-pixel base rate** of each winter.
* **No ground check for the new winters:** station PM2.5 is sparse before 2023.
* **Several comparisons.** The protocol fixed three primary comparisons: fill vs segment, U-Net fill vs IDW, and
  time input vs U-Net fill. The intervals shown are not corrected for multiple comparisons. With a Bonferroni
  correction (98.3% intervals), the same conclusions hold:
  * fill − segment: [+0.010, +0.029];
  * U-Net fill − IDW: [+0.020, +0.042] with seed 42, and [+0.018, +0.040] with seed 7;
  * time − fill with seed 7: [−0.011, +0.006], which still includes 0.
* **Dates are not independent.** The bootstrap resamples dates independently. Haze episodes last several days, so
  neighbouring dates are correlated and the intervals may be somewhat too narrow. A block bootstrap over episodes
  would be more conservative.
* **Several cases per target.** Each target patch is scored with three different cloud masks. Pooling pixels within
  a date before averaging over dates keeps any one target from dominating.

## 9.10 Files

| Content | File |
|---|---|
| LOWO results | `03_multiwinter_extension/results/v2_results.csv`, `v2_paired.csv`; per fold `results/eval/` |
| Second look | `results/v2_secondlook_results.csv`, `v2_secondlook_paired.csv` |
| Seed repeat | `03_multiwinter_extension/seed7/results/` |
| Real cloud | `results/realcloud_v2_*.csv` |
| Time diagnosis | `results/time_diag_*.csv` |
| Case gallery | `results/case_gallery.csv`; every case: `results/case_stats.csv` |
| Winter conditions | `results/winter_conditions.csv` |
| Learning curve | `results/learning_curve.csv` |
