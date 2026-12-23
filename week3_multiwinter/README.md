# v2: multi-winter extension

v2 asks whether v1 was limited by training data. It adds three MODIS MAIAC winters (2020-21, 2021-22, 2022-23) to
the v1 winters and evaluates **leave-one-winter-out (LOWO)** over the four development winters 2020-21 to 2023-24.

* v1 (folders `week1_aod_pipeline/` and `week2_aod_pipeline/`) remains the pre-registered study, and v2 changes no
  v1 file or number.
* The v1 test winter 2024-25 is used only once, as a labelled **post-hoc second look**.

Results and discussion: [docs/09_v2_multiwinter.md](../docs/09_v2_multiwinter.md).

## Protocol

[`protocol_v2.json`](protocol_v2.json) was frozen on 19 Dec 2026, before any v2 training. It records:
* the decisions and fold design;
* the threshold rule: the 90th percentile of the training winters;
* the training budget: 5,000 steps, as in v1;
* the scoring rules;
* SHA-256 hashes of the scripts and derived data.

**One logged deviation.** On 19 Dec at 23:00, `09_summarise.py` received a reporting-only fix: U-Net segment has no
AOD values, so its MAE is now missing instead of 0. Training, cut-offs and per-date sums are unaffected, but the
hash of this one file no longer matches `protocol_v2.json`. All other frozen scripts match.

**Addenda, each with its rule written before its result:**
* **A1:** second-seed repeat of U-Net fill and U-Net fill + time (`11_seed_repeat.py`, `run_seed7.sh`; results in
  `seed7/results/`).
* **A2:** real-cloud scenarios with the fold models (`12_real_cloud_v2.py`).
* **A3:** rule-based case gallery (`15_case_gallery.py`).

`13_time_diagnosis.py` is descriptive.

## Scripts

| Step | Script | Output |
|---|---|---|
| Step 0: learning curve on v1 data | `00_learning_curve.py` | `results/learning_curve.csv` |
| Raw data layout and manifests | `01_organise_raw.py` | `data/raw/maiac/winter_<yyyy_yyyy>/` |
| Per-winter arrays (Hanoi box, outside patches, frames) | `02_build_winter_arrays.py` | `data/derived/v2/` |
| CAMS forecasts for the new winters | `03_download_cams.py` (needs an ADS key in `~/.cdsapirc`) | `data/CAMS/cams_aod550_<winter>.nc` (included) |
| Previous/next-pass patches | `04_neighbour_patches.py` | `data/derived/v2/` |
| CAMS on the MAIAC grid | `05_map_cams_v2.py` | `data/derived/v2/` |
| Training and evaluation cases | `06_build_cases.py` | `data/derived/v2/` |
| Train one model of one fold | `07_train_fold.py` | `checkpoints/`, `results/train/` |
| Score one fold | `08_evaluate_fold.py` | `results/eval/` |
| Pool and compare | `09_summarise.py` | `results/v2_results.csv`, `v2_paired.csv` (`--second-look`: `v2_secondlook_*`) |
| Full queue (16 fold models and 4 final models) | `run_all.sh` | – |
| Figures | `10_progress_figures.py`, `14_v2_figures.py`, `15_case_gallery.py` | `final_report/…` (created on demand) |

## What is included

**Included:**
* code;
* every result table (`results/`, `seed7/results/`);
* the four final models trained on all development winters (`checkpoints/alldev_*.pt`; U-Net
  fill, fill with CAMS base, segment, fill + time);
* CAMS files for all five winters (`data/CAMS/`).

**Not included:**
* the 16 fold models (download them from the v1.1.0 release assets);
* the MAIAC raw files and the derived arrays (about 2 GB).

To rebuild:
1. Download MCD19A2.061 for tile h27v06 with a free NASA Earthdata login, as described in
   [docs/06_reproduce.md](../docs/06_reproduce.md).
   * `data/raw/maiac/winter_<yyyy_yyyy>/manifest.csv` lists every file used: 446 daily files in total, with dates, overpass
     counts and SHA-256 checksums.
   * Put each file in `data/raw/maiac/winter_<yyyy_yyyy>/<yyyy-mm>/`, and check it against the manifest.
2. Run `02`, `04`, `05` and `06`.
3. Run `run_all.sh` (about 11 h on an Apple M1).

`02_build_winter_arrays.py --verify` checks that the rebuilt 2023-24 arrays match v1.
