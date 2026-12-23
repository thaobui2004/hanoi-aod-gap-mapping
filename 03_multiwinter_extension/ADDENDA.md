# v2 protocol addenda and deviations

Copied unchanged from the project log (`docs/27_v2_progress_log.md`, not part of the release). Each addendum was written into the log **before** its result existed; the time stamps are those of the log entries.

## Deviations from the frozen protocol
- **19 Dec, 23:00 — `09_summarise.py` reporting fix (no effect on training, cut-offs or per-date sums).** U-Net segment has no AOD values, but empty MAE sums were added as 0. That gave segment MAE = 0 and a false "segment better on MAE" verdict. MAE is now set to missing for segment. The script's hash in `protocol_v2.json` is therefore outdated for this one file.

## Addendum A1: seed repeat (logged 23 Dec 2026, before any training)

* **Why:** the time-input U-Net was worse than U-Net fill by −0.016 [−0.025, −0.008] (seed 42). We check
  that this is not seed noise.
* **What:** retrain U-Net fill and U-Net fill + time on all 4 leave-one-winter-out folds with seed **7**.
  * Same data, cases, 5,000 steps, checkpoint rule, cut-off tuning and scoring.
  * The frozen scripts 07/08/09 are imported unchanged by `03_multiwinter_extension/11_seed_repeat.py`.
  * Outputs go to `03_multiwinter_extension/seed7/`; the seed-42 files are never touched.
* **Decision rule (fixed now):**
  * "time input hurts" is reported only if the pooled paired IoU difference (tuned cut-off) of
    time − fill has a 95% CI below 0 with **both** seeds;
  * if seed 7 crosses 0, the report says "no clear difference / seed-dependent";
  * the seed-42 numbers stay the main v2 numbers; seed 7 is reported next to them.
* **No 2024-25 second look with seed 7.** That winter has already been used twice.

## Result A1: seed repeat (24 Dec 2026, 00:36)

Pooled over the 4 held-out winters (95 dates; IoU paired over 74 dates). The values are differences with 95% CIs.

| Paired difference | Seed 42 | Seed 7 |
|---|---|---|
| U-Net fill − IDW, IoU | +0.030 [+0.022, +0.040] | +0.028 [+0.019, +0.037] |
| U-Net fill − IDW, MAE | −0.0032 [−0.0035, −0.0029] | −0.0031 [−0.0034, −0.0027] |
| fill + time − fill, IoU | −0.016 [−0.025, −0.008] | **−0.004 [−0.010, +0.003]** |
| fill + time − fill, MAE | +0.0009 [+0.0006, +0.0012] | −0.0000 [−0.0004, +0.0002] |

* **Rule A1 verdict:** with seed 7 the CI of time − fill crosses 0, so the report must say **"no clear difference;
  the seed-42 deficit is seed-dependent"**, not "the time input hurts".
* **Robust result:** U-Net fill beats IDW with both seeds, in every winter, by about the same margin.
* **Interpretation:**
  * the seed-to-seed variation of a single U-Net (about 0.01 IoU) is as large as the time effect;
  * so v2 shows only that the time input does **not help**, not that it hurts;
  * a single-seed comparison of two architectures is not enough evidence for this question.

## Addendum A2: real-cloud scenarios with the v2 models (logged 23 Dec 2026, before any scenario result)

This is the v2 repeat of the v1 O2 analysis (v1 `13_cloud_scenarios.py`, rule `cloud_scenarios_rule`). It
uses only the four leave-one-winter-out folds; 2024-25 is not scored.

* **A, occurrence:** cloud-share bins of all 64×64 Hanoi-box windows (stride 32) for all 5 winters. Only
  cloud flags are counted; no AOD values are scored.
* **B, real-shaped masks:**
  * **Targets:** the eval target patches of the held-out winter.
  * **Masks:** real cloud-flag windows from the Hanoi box of the same winter, other dates only, in the
    bins 0.20–0.65, 0.65–0.90 and 0.90–0.99; one mask per target per bin (seed 42); at least 50 hidden and
    20 visible valid pixels.
  * **Methods:** IDW, CAMS + offset, CAMS-anchored IDW and the seed-42 fold U-Nets (fill, fill CAMS base,
    fill + time, segment).
  * **Bases:** IDW and the anchored base are computed with the v1 functions, as in `06_build_cases.py`.
  * **Cut-offs:** each fold's tuned cut-offs from `results/eval/<fold>_cutoffs.json`, from inner
    validation. There is **no new tuning**.
  * **Scoring:** as in 08/09 (per-date sums, dates averaged, bootstrap over dates, paired against IDW).
* **C, full cloud:** every valid pixel of the target is hidden.
  * **Methods:** CAMS raw; CAMS + previous offset (mean MAIAC − CAMS in the same window at the latest
    earlier pass within 72 h with ≥ 20 valid pixels, else 0); and the "everything is high" reference.
  * **Cut-offs:** the fold's tuned cut-off for CAMS + offset (no new tuning).
* **Script:** `03_multiwinter_extension/12_real_cloud_v2.py`. Outputs: `results/realcloud_v2_*.csv`.

## Addendum A3: case gallery (rules logged 23 Dec 2026, before any image was viewed)

`03_multiwinter_extension/15_case_gallery.py` is descriptive only: it shows examples and scores nothing new.
* **Cases:** the eval cases of the 4 held-out winters, with the seed-42 fold models and each fold's tuned cut-offs.
* **Eligibility:** at least 150 truly high and 150 not-high hidden pixels, so every chosen case has a boundary to find.
* **Groups, 2 cases each, top of a fixed ranking:**
  1. **correct:** highest U-Net fill IoU, at most one per winter;
  2. **false alarm:** highest false-positive share;
  3. **missed:** highest false-negative share;
  4. **U-Net helps:** largest IoU gain over IDW;
  5. **U-Net hurts:** largest IoU loss against IDW;
  6. **far gap:** largest mean distance to a visible pixel (only the ≥ 150 high-pixel rule applies).
* **Outputs:**
  * figures: `final_report/figures_v2/fig_v7_gallery_*.png`;
  * tables: `results/case_gallery.csv` and `results/case_stats.csv`. `case_stats.csv` has every case, so the examples can
    be checked against the whole distribution.
