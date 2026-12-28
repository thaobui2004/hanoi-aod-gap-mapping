# 5 · Results

All numbers come from the files in `02_core_study/results/`. **Test** = winter 2024-25, opened once on 19 Dec 2026 with frozen settings. **Validation** = winter 2023-24, where cut-offs were tuned (so it is optimistic). Remember that IoU cannot be compared between the two winters (49 % vs 11 % high pixels).

## 5.1 Q1 · Fill then threshold vs direct segmentation

**Test, all distances** (mean over 28 dates, [95 % CI]); file `test_results.csv`:

| Method | MAE ↓ | IoU ↑ | IoU, band ±0.05 ↑ |
|---|---:|---:|---:|
| Nearest neighbour | 0.0395 | 0.721 | 0.836 |
| IDW | 0.0359 | 0.728 [0.613, 0.830] | 0.844 |
| Time-based fill | 0.1584 | 0.412 | 0.445 |
| Time + IDW | 0.1408 | 0.451 | 0.467 |
| CAMS + offset | 0.0739 | 0.558 | 0.668 |
| CAMS-anchored IDW | 0.0350 | 0.733 | 0.850 |
| **U-Net fill** (main) | 0.0335 | 0.734 [0.618, 0.832] | 0.848 |
| U-Net segment | – | 0.728 [0.619, 0.832] | 0.838 |
| U-Net fill (heavy) | 0.0339 | 0.731 | 0.847 |
| **U-Net fill (CAMS base)** | **0.0331** | **0.739** [0.628, 0.838] | **0.857** |
| *"Everything is high" map* | – | *≈ 0.49* | – |

IoU drops dates with an empty union for each method separately (26 of 28 dates for the spatial methods, 28 for the time-based fills; on the 26 common dates the time-based fill scores 0.443). The "everything is high" value is for the 26 dates (0.46 over all 28).

The CIs of single methods are wide because haze changes a lot from day to day. Methods are compared with **paired** differences per date, which are much tighter (`test_paired.csv`):

| Comparison (A − B) | Test | Validation |
|---|---|---|
| U-Net segment − U-Net fill | −0.006 [−0.010, −0.003] **worse** | −0.013 **worse** |
| same, band IoU | −0.010 [−0.015, −0.006] **worse** | −0.023 **worse** |
| U-Net fill − IDW | +0.006 [−0.003, +0.013] tie | +0.028 **better** |
| CAMS-anchored IDW − IDW | +0.005 [+0.001, +0.009] **better** | +0.007 tie |
| U-Net fill (CAMS base) − IDW | +0.011 [+0.006, +0.017] **better** | +0.028 **better** |
| U-Net fill (CAMS base) − CAMS-anchored IDW | +0.007 [+0.002, +0.011] **better** | +0.021 **better** |
| MAE: U-Net fill − IDW | −0.003 **better** | −0.003 **better** |

**How to read it.**
* **Fill then threshold wins** on held-out data, even though segmentation was the best of three versions. The effect is small.
* **The forecast anchor helps most:** the U-Net that corrects a CAMS-anchored base is the only method better than both IDW and CAMS-anchored IDW.
* **Validation was optimistic:** every effect shrank on test, and the main U-Net's lead over IDW became a tie.
* **Physical size:** every MAE gain is ≤ 0.012, far below the 0.077 noise floor.

![Test by distance](../02_core_study/figures/fig_t3_test_by_distance.png)

*All methods get worse deeper inside the hole. Beyond 16 km the two methods with the CAMS-anchored base have the lowest error.*

![Validation vs test](../02_core_study/figures/fig_t2_val_vs_test.png)

## 5.2 Q2 · Real clouds

**How often each cloud level occurs** (64 × 64 km windows; `scenario_*_occurrence.csv`):

| Cloud share | < 20 % | 20–65 % (benchmark) | 65–90 % | 90–99 % | ≥ 99 % |
|---|---:|---:|---:|---:|---:|
| Validation 2023-24 | 8.7 % | 2.5 % | 3.0 % | 5.3 % | **80.5 %** |
| Test 2024-25 | 12.8 % | 7.8 % | 5.5 % | 5.7 % | **68.1 %** |

![Cloud occurrence](../02_core_study/figures/fig_r3_cloud_occurrence.png)

**IoU with real-shaped holes**, test (validation in brackets); `scenario_test_results.csv`:

| Method | 20–65 % | 65–90 % | 90–99 % |
|---|---:|---:|---:|
| IDW | 0.685 (0.469) | 0.623 (0.346) | 0.540 (0.227) |
| CAMS-anchored IDW | 0.698 (0.506) | 0.635 (0.382) | 0.574 (0.250) |
| U-Net fill | 0.701 (0.530) | 0.633 (0.372) | 0.554 (0.233) |
| U-Net segment | 0.695 (0.518) | 0.635 (0.373) | 0.550 (0.238) |
| U-Net fill (CAMS base) | 0.699 (0.531) | 0.647 (0.375) | 0.561 (0.232) |

![Test cloud scenarios](../02_core_study/figures/fig_t1_cloud_scenarios_test.png)

* The learned methods have a higher mean IoU than IDW at every level and the U-Net fills have a lower MAE, but several IoU differences are ties (`scenario_test_paired.csv`): U-Net fill at 65–90 %, U-Net fill (CAMS base) and U-Net fill (heavy) at 20–65 %, U-Net segment at 90–99 %. All methods lose skill as cover grows.
* Segmentation and fill **tie at every real-cloud level**: the Q1 advantage belongs to the benchmark holes.
* Under heavy cloud the U-Nets "play safe": L1 training pulls uncertain values to the middle, so they flag fewer high pixels (lower recall, higher precision):

![Smoothing](../02_core_study/figures/fig_r5_smoothing.png)

**Full cloud** (every pixel hidden; `scenario_test_full_cloud.csv`):

| Method | Test MAE | Test IoU | Validation IoU |
|---|---:|---:|---:|
| CAMS raw | 0.120 | 0.506 | 0.161 |
| CAMS + previous offset | 0.152 | 0.433 | 0.187 |
| Time-based fill (85 % coverage) | 0.159 | 0.411 | 0.106 |
| Time else CAMS | 0.152 | 0.421 | 0.114 |
| *"Everything is high"* (same dates as CAMS raw) | – | *0.497* | *0.087* |

The "everything is high" row and the next comparison are post-hoc (`23_high_everywhere_reference.py`). CAMS raw has an IoU on 26 of 28 test dates and 12 of 17 validation dates; over all dates the trivial map scores 0.462 and 0.062. CAMS raw minus the trivial map is +0.008 [−0.027, +0.041] on test (a tie) and +0.074 [+0.023, +0.131] on validation (CAMS higher; the CAMS cut-off was tuned on this validation winter).

The figures above drop dates where the IoU is undefined. If an empty union counts as IoU = 1 instead (same script), CAMS raw minus the trivial map is 0.541 − 0.462 = +0.079 [−0.005, +0.191] on test (interval still includes 0) and 0.408 − 0.062 = +0.346 [+0.154, +0.575] on validation. Neither convention is preferred here. The intervals of CAMS raw from this script differ slightly from `scenario_*_full_cloud.csv` because it restarts the bootstrap generator for every row.

Under full cloud the best method (CAMS raw) does not clearly beat the trivial map on test. A practical system should report the cloud level with every map and say "unknown" under full cloud.

## 5.3 Q3 · PM2.5 under real cloud

| Winter | Clear-sky AOD vs PM2.5 (Spearman r [95 % CI]) | Pairs / dates | Gate (r ≥ 0.3, CI > 0) |
|---|---|---:|---|
| 2023-24 (validation) | −0.10 [−0.49, 0.52] | 55 / 8 | failed |
| 2024-25 (test) | 0.58 [0.35, 0.71] | 385 / 30 | passed |

On the test winter, under real cloud (206 overpasses, 33 dates), filled AOD correlates with PM2.5 at r ≈ 0.58–0.64 (time-based fill: 0.55 on the 158 overpasses where it has a value), and every paired difference with IDW is a tie; none is computed for the time-based fill (`real_cloud_test.csv`). The fills keep their link with PM2.5, but PM2.5 cannot rank methods whose fills are this similar.

![PM2.5 test](../02_core_study/figures/fig_t4_pm25_test.png)

## 5.4 Which tool for which sky

| Cloud cover | Share of windows | What to use (test evidence) |
|---|---|---|
| 20–65 % | 3–8 % | U-Net fill or U-Net fill (CAMS base); both have lower MAE than IDW; on IoU U-Net fill is slightly better and the CAMS base ties |
| 65–99 % | 8–11 % | U-Net fill (CAMS base) or CAMS-anchored IDW; tie on IoU, the U-Net has lower MAE |
| 100 % | 68–81 % | On test, the best method (CAMS raw) is not clearly above "everything is high": flag the map as unreliable |

## 5.5 Limitations

The benchmark covers a rare sky; the "truth" is itself a satellite retrieval; the two winters differ in haze; there are few independent days (17 and 28); heavy-hole training masks are grown, not real; PM2.5 is sparse in the first winter; one early notebook had scored four simple baselines on the test cases before the freeze (no later decision used them); and we studied one city, one season and one sensor.

Next: [06_reproduce.md](06_reproduce.md).
