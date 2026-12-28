# 3 · Benchmark and protocol

## 3.1 How one test case is built

We need cases where we **know the truth behind the cloud**. So we take a clear patch and hide part of it ourselves, using a **real cloud shape from another day** (a *donor mask*).

![How a case is built](../02_core_study/figures/fig_r2_gap_simulation.png)

1. **Target:** a 64 × 64 km patch inside the box with at least 70 % valid pixels (patches start every 32 km).
2. **Hole:** 3 donor masks per target, with 20–65 % cloud cover, from other dates.
3. **Extra input:** the CAMS forecast for that overpass.
4. **Scoring:** only hidden pixels that have a valid value (so the truth is known), grouped by distance to the nearest visible pixel: **0–4 km, 4–16 km, more than 16 km**.

| Split | Winter | Where | Cases | Dates | Hidden pixels |
|---|---|---|---:|---:|---:|
| Training | 2023-24 | outside the box | 5,340 patches × 3 masks | – | – |
| Validation | 2023-24 | Hanoi box | 999 | 17 | 1.64 M |
| Test | 2024-25 | Hanoi box | 1,419 | 28 | 2.31 M |

The fixed list of validation and test cases is `01_preliminary_analysis/results/cases.csv`.

## 3.2 Leakage controls

```mermaid
flowchart TB
    DP[Donor cloud shapes, split by DATE into 3 pools] --> TR & VA & TE
    TR[Train: 5,340 clear patches OUTSIDE the box, winter 2023-24]
    VA[Validation: Hanoi box, 17 dates, winter 2023-24]
    TE[Test: Hanoi box, 28 dates, winter 2024-25]
    VA -->|tune cut-offs, pick checkpoints| FZ[(Freeze: config + SHA-256 hash codes)]
    TR -->|train| FZ
    FZ --> OP[Open the test set once: hash check → score → log]
    TE --> OP
```

The split by location does not separate dates for training and validation: all 17 validation dates also appear in the training patches outside the box.

## 3.3 Metrics

| Metric | Meaning |
|---|---|
| **IoU** (main) | Overlap of predicted and true high areas inside the hole: \|pred ∧ true\| / \|pred ∨ true\|. Uses each method's cut-off tuned on validation. |
| Tolerance-band IoU | IoU that ignores pixels whose true AOD is within ±0.05 of the threshold (those are within noise). |
| IoU at C | IoU with the stricter threshold 0.534. |
| MAE | Mean absolute error of filled values (methods that predict values only). |

## 3.4 Statistics

* **Pooling:** for each date, pool all hidden pixels of that date and compute the metric; then average over dates. Days are the independent units.
* **Dates with an empty union:** IoU is undefined when neither the truth nor the map has a high pixel. Such dates are dropped **for each method separately**, so methods can be averaged over different dates (test: the spatial methods use 26 of 28, the time-based fills 28; validation: the spatial methods use 11 of 17). `02_core_study/22_empty_date_sensitivity.py` gives the post-hoc alternatives (common dates; empty union = 1).
* **95 % confidence intervals:** bootstrap over dates, 2,000 resamples, seed 42.
* **Paired verdict:** for methods A and B, compute the per-date difference A − B and its bootstrap CI. If the CI is entirely above 0 → **better**; entirely below → **worse**; otherwise **tie**. This rule was fixed in the preliminary analysis (stage 1), before any model was trained.

## 3.5 Rules fixed in advance

```mermaid
timeline
    title Rules fixed before the data that tests them
    Stage 1 : threshold 0.462 from the 2023-24 Hanoi box : splits and donor pools : paired verdict rule
    16 Dec : CAMS go / no-go rule → GO
    17 Dec : U-Net settings : cut-offs tuned on validation
    18 Dec : segmentation fairness check : PM2.5 gate (r ≥ 0.3) : real-cloud bins : extra-model rules : freeze + git tag
    19 Dec : single test opening (hash-checked, logged)
```

All of them are written in `02_core_study/frozen_config.json`. The freeze record `02_core_study/results/freeze_record.json` stores SHA-256 hash codes for the config, 8 scripts, 6 checkpoints and 8 input files. `10_evaluate_test.py` recomputes every hash before opening the test set and refuses to run if any changed; the opening is logged in `results/test_opened.json`.

## 3.6 Real-cloud analyses (secondary, also fixed in advance)

* **A. Occurrence:** for every 64 × 64 window with at least 50 % of its pixels observed (cloudy or valid), compute the cloud share.
* **B. Real-shaped holes:** cover each target with a real Hanoi cloud window from another date of the same winter, in three bins: 20–65 %, 65–90 %, 90–99 %. Scored like the main benchmark with frozen cut-offs.
* **C. Full cloud:** hide every pixel. Only methods that need no visible pixels can run: CAMS raw, CAMS + the offset from the latest earlier overpass (≤ 72 h), time-based fill, time-based fill else CAMS.
* **PM2.5 gate:** methods are compared against PM2.5 under real cloud **only if** clear-sky AOD tracks PM2.5 in that winter (Spearman r ≥ 0.3 with CI above 0).

Next: [04_methods.md](04_methods.md).
