# Fill First or Segment Directly? Mapping High-Aerosol Areas Under Cloud Gaps

**Bui Thanh Thao, Fraser Harrison, Ton Manh Kien**

Code, data, models and documents for our study of **how to map very hazy areas (high aerosol optical depth, AOD) over Hanoi when clouds hide most of the satellite image**. This is an *artifact release*: everything needed to understand and re-run the study is here, in one place.

![Overview](docs/images/overview.png)

*(a) One real case: a clear AOD patch is partly hidden by a real cloud shape from another day. One U-Net either fills the hole and then thresholds (top) or segments the high area directly (bottom). Both maps are compared with the true high area. (b) Real clouds over Hanoi: the partly-cloudy case that benchmarks simulate is rare, and skill fades as cover grows.*

## The study in one minute

* **Problem.** Satellites measure haze (AOD) at 1 km, but in Hanoi's polluted winter only about 5–8 % of our 200 × 200 km box is visible on an average overpass. Gap-filling papers usually score the filled *values*. People need to know *where the air is very hazy*.
* **Question 1.** To map the high-AOD area inside a cloud hole, should a network **fill the values then threshold**, or **segment the high area directly**? We test both with the same U-Net, inputs and training budget.
* **Answer.** Fill-then-threshold wins on the held-out winter, by a small margin (IoU 0.734 vs 0.728; paired difference −0.006 [−0.010, −0.003]). The best method is a U-Net that corrects a forecast-anchored base map (IoU 0.739).
* **Question 2.** Does this hold under *real* clouds? Real cloud is mostly all-or-nothing: 68–81 % of 64 × 64 km windows are fully cloudy, and only 2.5–8 % look like the benchmark (20–65 % cover). As cover grows, all methods converge; under full cloud, the best method on the test winter (the CAMS forecast, "CAMS raw") does not clearly beat the trivial "everything is high" map, under either way of treating empty-union dates (on validation it does; the CAMS cut-off was tuned on this validation winter). The paired comparison with that map was computed for CAMS raw only.
* **Question 3.** Ground PM2.5 stations agree with the filled AOD about as well as with clear-sky AOD (r ≈ 0.6), but they cannot rank the methods.
* **Protocol.** All settings and decision rules were fixed in advance, model files were locked with SHA-256 hash codes, and the test winter was opened exactly once.
* **New in v1.1.0: four training winters (v2).** We added three winters and evaluated leave-one-winter-out.
  * U-Net fill beats IDW in every held-out winter: +0.030 IoU [+0.022, +0.040], replicated with a second seed.
  * Fill-then-threshold again beats direct segmentation.
  * Adding the previous and next satellite pass does not help.
  * In a table of per-case medians (descriptive, not tested), the U-Net is ahead of IDW only up to about 8 km from visible pixels.
  * Details: [docs/09_v2_multiwinter.md](docs/09_v2_multiwinter.md). v1 numbers are unchanged.

## Results

All numbers are from `02_core_study/results/`. **Bold = best in that column.** IoU = overlap between predicted and true high-AOD area inside the hole (higher is better); MAE = error of filled values (lower is better). Test = winter 2024-25, opened once with frozen settings; [95 % confidence interval over dates].

### Main benchmark, test winter (28 dates, 1,419 cases)

| Method | Design | MAE ↓ | IoU ↑ | IoU, tolerance band ±0.05 ↑ | IoU at stricter cut-off 0.534 ↑ |
|---|---|---:|---:|---:|---:|
| Nearest neighbour | baseline | 0.0395 [0.0341, 0.0455] | 0.721 [0.612, 0.815] | 0.836 [0.738, 0.912] | 0.749 [0.690, 0.808] |
| IDW | baseline | 0.0359 [0.0308, 0.0413] | 0.728 [0.613, 0.830] | 0.844 [0.737, 0.920] | 0.762 [0.699, 0.819] |
| Time-based fill | baseline | 0.1584 [0.1354, 0.1829] | 0.412 [0.285, 0.539] | 0.445 [0.307, 0.585] | 0.303 [0.196, 0.420] |
| Time + IDW | baseline | 0.1408 [0.1177, 0.1645] | 0.451 [0.336, 0.570] | 0.467 [0.340, 0.597] | 0.349 [0.242, 0.465] |
| CAMS + offset | baseline | 0.0739 [0.0624, 0.0873] | 0.558 [0.418, 0.686] | 0.668 [0.535, 0.785] | 0.489 [0.362, 0.610] |
| CAMS-anchored IDW | baseline | 0.0350 [0.0301, 0.0406] | 0.733 [0.623, 0.833] | 0.850 [0.746, 0.927] | 0.770 [0.706, 0.826] |
| U-Net fill (main) | fill → threshold | 0.0335 [0.0282, 0.0390] | 0.734 [0.618, 0.832] | 0.848 [0.749, 0.927] | **0.773** [0.705, 0.834] |
| U-Net segment | direct segmentation | – | 0.728 [0.619, 0.832] | 0.838 [0.735, 0.920] | – |
| U-Net fill (heavy) | fill → threshold | 0.0339 [0.0287, 0.0396] | 0.731 [0.616, 0.830] | 0.847 [0.745, 0.926] | 0.763 [0.695, 0.830] |
| **U-Net fill (CAMS base)** | fill → threshold | **0.0331** [0.0284, 0.0383] | **0.739** [0.628, 0.838] | **0.857** [0.755, 0.932] | 0.769 [0.696, 0.832] |
| *"Everything is high" map* | reference | – | *≈ 0.49* | – | – |

**Winner: U-Net fill (CAMS base)**, best on 3 of 4 metrics.

IoU is undefined on a date with no high pixel in either the truth or the map, and such dates are dropped for each method separately: the spatial methods use 26 of the 28 dates, the time-based fills all 28. On the 26 common dates the time-based fill scores 0.443 instead of 0.412. The "everything is high" value 0.49 is for those 26 dates (0.46 over all 28). Post-hoc check: `02_core_study/22_empty_date_sensitivity.py`.

### Q1: fill then threshold vs direct segmentation (paired per date)

| Comparison (A − B) | Test | Verdict | Validation |
|---|---:|:-:|---:|
| U-Net segment − U-Net fill (IoU) | −0.006 [−0.010, −0.003] | **fill wins** | −0.013 (fill wins) |
| U-Net segment − U-Net fill (band IoU) | −0.010 [−0.015, −0.006] | **fill wins** | −0.023 (fill wins) |
| U-Net fill − IDW | +0.006 [−0.003, +0.013] | tie | +0.028 (U-Net wins) |
| U-Net fill (CAMS base) − IDW | +0.011 [+0.006, +0.017] | **CAMS base wins** | +0.028 (CAMS base wins) |
| U-Net fill (CAMS base) − CAMS-anchored IDW | +0.007 [+0.002, +0.011] | **CAMS base wins** | +0.021 (CAMS base wins) |

### Test IoU by distance into the hole

| Method | All | 0–4 km | 4–16 km | > 16 km |
|---|---:|---:|---:|---:|
| Nearest neighbour | 0.721 | 0.788 | 0.662 | 0.564 |
| IDW | 0.728 | 0.806 | 0.648 | 0.567 |
| Time-based fill | 0.412 | 0.410 | 0.415 | 0.472 |
| Time + IDW | 0.451 | 0.457 | 0.445 | 0.485 |
| CAMS + offset | 0.558 | 0.603 | 0.536 | 0.523 |
| CAMS-anchored IDW | 0.733 | 0.807 | 0.655 | **0.585** |
| U-Net fill | 0.734 | **0.814** | 0.665 | 0.552 |
| U-Net segment | 0.728 | 0.811 | 0.654 | 0.555 |
| U-Net fill (heavy) | 0.731 | 0.811 | 0.656 | 0.556 |
| U-Net fill (CAMS base) | **0.739** | 0.813 | **0.670** | 0.568 |

### Q2: real cloud shapes (test winter)

How often each cover level occurs over Hanoi: 20–65 %: **7.8 %** of windows · 65–90 %: 5.5 % · 90–99 %: 5.7 % · fully cloudy: **68.1 %** (validation winter: 2.5 % and 80.5 %).

| Method | IoU 20–65 % | IoU 65–90 % | IoU 90–99 % | MAE 20–65 % | MAE 65–90 % | MAE 90–99 % |
|---|---:|---:|---:|---:|---:|---:|
| Nearest neighbour | 0.695 | **0.655** | 0.550 | 0.0474 | 0.0674 | 0.0853 |
| IDW | 0.685 | 0.623 | 0.540 | 0.0448 | 0.0654 | 0.0829 |
| Time-based fill | 0.408 | 0.411 | 0.411 | 0.1566 | 0.1621 | 0.1592 |
| Time + IDW | 0.466 | 0.444 | 0.426 | 0.1413 | 0.1459 | 0.1489 |
| CAMS + offset | 0.545 | 0.547 | 0.536 | 0.0780 | 0.0851 | 0.0838 |
| CAMS-anchored IDW | 0.698 | 0.635 | **0.574** | 0.0423 | 0.0620 | 0.0748 |
| U-Net fill | **0.701** | 0.633 | 0.554 | 0.0410 | 0.0606 | 0.0736 |
| U-Net segment | 0.695 | 0.635 | 0.550 | – | – | – |
| U-Net fill (heavy) | 0.688 | 0.637 | 0.550 | 0.0417 | 0.0596 | 0.0735 |
| U-Net fill (CAMS base) | 0.699 | 0.647 | 0.561 | **0.0406** | **0.0582** | **0.0721** |

Every pixel hidden (full cloud, test): **CAMS raw IoU 0.506** (MAE 0.120), CAMS + previous offset 0.433, time-based fill 0.411, time else CAMS 0.421. The best of these, CAMS raw, is not clearly above the "everything is high" map (0.50 on the 26 dates on which CAMS raw has an IoU, 0.46 over all 28; CAMS raw minus this map: +0.008 [−0.027, +0.041], a tie); this paired comparison was computed for CAMS raw only. On validation CAMS raw is clearly higher (the CAMS cut-off was tuned on this validation winter): 0.161 against 0.087 on the same 12 dates (0.062 over all 17). These figures drop dates where the IoU is undefined. If an empty union counts as IoU = 1 instead, CAMS raw scores 0.541 against 0.462 on test (+0.079 [−0.005, +0.191], interval still includes 0) and 0.408 against 0.062 on validation (+0.346 [+0.154, +0.575]). This reference is a post-hoc check (`02_core_study/23_high_everywhere_reference.py`).

### Q3: PM2.5 stations

Clear-sky AOD vs PM2.5: Spearman r = −0.10 in 2023-24 (gate failed, sparse stations) and **r = 0.58** [0.35, 0.71] in 2024-25 (gate passed). Under real cloud in 2024-25, filled AOD correlates with PM2.5 at r ≈ 0.58–0.64 on 206 overpasses (time-based fill: 0.55 on the 158 where it has a value); **every paired difference with IDW is a tie** (none is computed for the time-based fill).

<details>
<summary>Validation winter (2023-24) main table</summary>

| Method | MAE ↓ | IoU ↑ | IoU band ↑ | IoU at 0.534 ↑ |
|---|---:|---:|---:|---:|
| Nearest neighbour | 0.0264 | 0.533 | 0.651 | 0.418 |
| IDW | 0.0244 | 0.552 | 0.704 | 0.459 |
| Time-based fill | 0.0887 | 0.108 | 0.088 | 0.070 |
| Time + IDW | 0.0843 | 0.120 | 0.103 | 0.087 |
| CAMS + offset | 0.0436 | 0.237 | 0.291 | 0.107 |
| CAMS-anchored IDW | 0.0233 | 0.559 | 0.720 | **0.468** |
| U-Net fill | **0.0218** | 0.580 | 0.769 | 0.447 |
| U-Net segment | – | 0.567 | 0.746 | – |
| U-Net fill (heavy) | 0.0224 | 0.572 | 0.758 | 0.433 |
| U-Net fill (CAMS base) | 0.0220 | **0.581** | **0.781** | 0.463 |
| *"Everything is high"* | – | *≈ 0.10* | – | – |

Cut-offs were tuned on this winter, so these numbers are optimistic. IoU cannot be compared across winters (11 % vs 49 % of hidden pixels are high).

IoU of the spatial methods uses 11 of the 17 dates (the time-based fills 15); "everything is high" is 0.10 on those 11 dates and 0.06 over all 17. These rows are from `valcheck_results.csv`; the U-Net segment row in `val_results.csv` (0.5645) is the earlier positive-weight-10 model, not the frozen one.
</details>

### v2 extension: four training winters (leave-one-winter-out, 95 dates)

MAE uses all 95 dates; IoU uses the 74 on which it is defined (second look: 23 of 28).

v2 is not part of the pre-registered study: its protocol was frozen after the v1 test opening ([03_multiwinter_extension/](03_multiwinter_extension/README.md)). 2024-25 is used only as a labelled post-hoc second look.

| Method | MAE ↓ | IoU ↑ | 2024-25 second look IoU |
|---|---:|---:|---:|
| **U-Net fill** | **0.0261** | **0.520** | 0.755 |
| U-Net fill (CAMS base) | 0.0268 | 0.514 | **0.756** |
| U-Net fill + time | 0.0270 | 0.504 | 0.744 |
| CAMS-anchored IDW | 0.0286 | 0.503 | 0.741 |
| U-Net segment | – | 0.501 | 0.742 |
| IDW | 0.0293 | 0.490 | 0.735 |

Paired differences (same dates and cases):
* U-Net fill − IDW: **+0.030 [+0.022, +0.040]**, positive in all four held-out winters. On 2024-25: +0.020 [+0.013, +0.028] (v1: +0.006). The two are not matched: threshold, cases and training steps differ. At the v1 threshold 0.462 the v2 margin is about +0.013; that figure uses the untuned cut-off 0.462 on 26 dates, while the v1 +0.006 uses the tuned cut-off 0.452.
* U-Net fill − U-Net segment: +0.019 [+0.012, +0.027].
* Time input − U-Net fill: no clear difference (−0.016 with seed 42; −0.004 [−0.010, +0.003] with seed 7).

Absolute IoU differs between winters mainly because of how many pixels are truly high, so compare only paired differences.

## Start here

| If you want to… | Go to |
|---|---|
| Understand the idea in 5 minutes | [docs/01_big_picture.md](docs/01_big_picture.md) |
| Review the exploratory NCA results on validation cases | [Neural cellular automata](experiments/nca/README.md) |
| See it work, with pictures, on your laptop | [notebooks/demo_end_to_end.ipynb](notebooks/demo_end_to_end.ipynb) (CPU, a few minutes, no API keys) |
| Read every detail, from data to results | [docs/](docs/README.md): data → benchmark → methods → results |
| See the multi-winter extension (v2) | [docs/09_v2_multiwinter.md](docs/09_v2_multiwinter.md), code in [03_multiwinter_extension/](03_multiwinter_extension/README.md) |
| Re-run the whole pipeline | [docs/06_reproduce.md](docs/06_reproduce.md) |
| Find which script does what | [docs/07_code_map.md](docs/07_code_map.md) |
| Đọc bằng tiếng Việt (giải thích từ đầu, nhiều hình) | [docs/vi/Vietnamese.md](docs/vi/Vietnamese.md) |
| Đọc cập nhật v2 bằng tiếng Việt (ca đúng/sai, phân tích phê phán) | [docs/vi/v2_capnhat.md](docs/vi/v2_capnhat.md) |

## Quick start

```bash
git clone https://github.com/thaobui2004/hanoi-aod-gap-mapping.git && cd hanoi-aod-gap-mapping
python -m venv .venv && source .venv/bin/activate      # Python 3.11 or newer
pip install -r requirements.txt
jupyter lab notebooks/demo_end_to_end.ipynb             # run all cells
```

The notebook rebuilds the CAMS forecast arrays from the two small NetCDF files in `data/CAMS/` (about 15 s; the result is bit-identical to the frozen file) and then recomputes the validation results. On an Apple M1 with the locked environment (`requirements-lock.txt`) the overall (all-distance) validation values match the stored tables at 4 decimals and no paired verdict changes (`02_core_study/results/traced_numbers_darwin_arm64.csv`). On other platforms expect small differences; see the tolerance note in [docs/06_reproduce.md](docs/06_reproduce.md).

## What is in this repository

```
hanoi-aod-gap-mapping/
├── README.md                 you are here
├── docs/                     plain-language documents, from the big picture to every detail
├── notebooks/                end-to-end demo with images (and the script that generates it)
├── data/
│   ├── Hanoi_AOD/            MAIAC AOD arrays for the Hanoi box (derived from NASA MCD19A2, 31 MB)
│   ├── CAMS/                 CAMS forecast AOD at 550 nm (5 NetCDF files, one per winter, 19 MB)
│   └── raw/maiac/            v2: file lists with SHA-256 checksums for the 5 MAIAC winters (HDF files not included)
├── 01_preliminary_analysis/       stage 1: data audit, threshold, splits, benchmark cases, simple baselines (notebook)
├── 02_core_study/       stage 2: U-Nets, evaluation, real-cloud and PM2.5 analyses (numbered scripts)
│   ├── checkpoints/          the 6 trained U-Nets (7.8 MB each)
│   ├── results/              every result table (CSV/JSON) behind the paper
│   ├── frozen_config.json    thresholds, cut-offs, checkpoint hashes and decision rules fixed before the test
│   └── figures/              report figures (PNG)
├── 03_multiwinter_extension/        v2: four training winters, leave-one-winter-out (protocol, code, results, 4 final U-Nets)
├── DATA_LICENSES.md          where each data set comes from and how it may be reused
├── LICENSE                   MIT licence for the code
├── CITATION.cff              how to cite this work
└── requirements.txt
```

The three stage folders were renamed for release v1.1.0. In v1.0.0 they were `week1_aod_pipeline/`, `week2_aod_pipeline/` and (v2) `week3_multiwinter/`. The rename changes only path strings inside the code, so the original freeze record (`02_core_study/results/freeze_record.json`) is kept unchanged.
* `python verify_freeze.py` proves that every frozen file still matches its frozen SHA-256 once the documented renames are reversed.
* The `v1.0.0` tag keeps the byte-exact frozen tree.

## Data and licences (short version)

* **MAIAC AOD** (NASA LP DAAC, MCD19A2 v6.1): open, no restrictions on reuse or redistribution; please cite. Shipped as derived arrays.
* **CAMS forecasts** (Copernicus, CC BY 4.0): redistributed with attribution and a note on our changes. *Generated using Copernicus Atmosphere Monitoring Service information 2026.*
* **PM2.5 stations** (OpenAQ): most station records carry no stated licence, so **they are not redistributed**. `02_core_study/11_openaq_stations.py` downloads them with your own free OpenAQ key. Only summary statistics are included.
* Trained models, results and figures: CC BY 4.0. Code: MIT.

Full details: [DATA_LICENSES.md](DATA_LICENSES.md).

## Citation

See [CITATION.cff](CITATION.cff).

## Acknowledgements

Generated using Copernicus Atmosphere Monitoring Service information 2026. MAIAC MCD19A2 data courtesy of NASA LP DAAC. PM2.5 data from the Hanoi Air Quality Monitoring Network, AirNow (U.S. EPA / U.S. Department of State) and other providers, accessed through OpenAQ.
