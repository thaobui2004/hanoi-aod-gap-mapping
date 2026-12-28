# 7 · Code map

## How the pieces connect

```mermaid
flowchart LR
    subgraph D[data/]
        H[Hanoi_AOD: hanoi.npz, outside.npz, frames.csv]
        C[CAMS: 5 NetCDF files]
    end
    W1[preliminary-analysis notebook<br/>audit, threshold, splits,<br/>cases.csv, baselines]
    H --> W1
    C --> M02[02 map CAMS] --> M04[04 / 04b / 04c<br/>build samples]
    H --> M04
    W1 --> M04 --> M05[05 train U-Nets] --> CK[(checkpoints/)]
    CK --> M10[10 evaluate<br/>val / test]
    M10 --> R[(results/)]
    CK --> M13[13 real-cloud scenarios] --> R
    O[11 OpenAQ download<br/>own key] --> M12[12 PM2.5 check] --> R
    R --> M16[16 tables] & F[14, 17, 19 figures] & P[20, 21 vector figures]
```

## Stage 1 · `01_preliminary_analysis/`

| File | What it does |
|---|---|
| `preliminary_analysis.ipynb` | Data audit, QA breakdown, how often Hanoi is visible, time persistence, the 0.462 threshold, train/val/test splits and donor pools, the benchmark case list, four simple baselines, results by gap condition. Runs locally or on Colab. |
| `results/cases.csv` | **The fixed benchmark cases** (split, frame, patch position, donor mask, date, gap size). Used by every stage-2 script. |
| `splits/preliminary_config.json`, `preliminary_splits.npz` | Threshold, settings, and the train/val/test donor pools. |
| `results/*.csv`, `figures/` | Stage 1 tables and figures (the baseline test scores here were computed before the freeze; no later decision used them). |
| `data/mcd19a2_h27v06_urls.txt` | NASA download links for the raw HDF files. |

## Stage 2 · `02_core_study/`

**Frozen** = part of the freeze record; the file must stay byte-identical, or the guarded test run refuses to start. Comments in these files were left as they were on 18 Dec 2026 for that reason.

| Script | Frozen | What it does | Main outputs |
|---|:-:|---|---|
| `01_download_cams.py` | | Download CAMS forecasts (needs `~/.cdsapirc`) | `data/CAMS/*.nc` |
| `02_map_cams.py` | | CAMS → each overpass time and 1 km pixel | `data/CAMS/cams_hanoi.npz`, `cams_outside_patches.npz` |
| `03_go_no_go_cams.py` | | Pre-set check: does CAMS help deep inside gaps? (GO) | `results/cams_go_no_go_*` |
| `04_build_cases.py` | ✔ | U-Net training and validation samples; IDW and distance maps | `data/unet/*.npz` |
| `04b_build_heavy_cases.py` | | Training samples with heavy (65–99 %) gaps | `data/unet/train_cases_heavy.npz` |
| `04c_build_anchored_cases.py` | ✔ | Samples with the CAMS-anchored base map | `data/unet/*_anchored.npz` |
| `05_train_unet.py` | ✔ | The U-Net and its training (`--task fill/segment`) | `checkpoints/*.pt`, `results/unet_*_history.csv` |
| `06_evaluate_val.py` | | Validation evaluation and cut-off tuning | `results/val_*.csv` |
| `07_report_figures.py` | | Training curves, CAMS vs MAIAC, a validation example | `figures/` |
| `08_segment_fairness.py` | | Fairness check of three segmentation versions | `results/val_segment_fairness*.csv` |
| `09_fairness_diff_figure.py` | | Forest plot for the fairness check | `figures/fig_segment_fairness_diff.png` |
| `10_evaluate_test.py` | ✔ | **Final evaluation** with frozen settings; `--split val` dry run; guarded `--split test` | `results/{valcheck,test}_*.csv` |
| `11_openaq_stations.py` | | Find stations and download PM2.5 (needs your OpenAQ key) | `data/OpenAQ/` (git-ignored) |
| `12_real_cloud_check.py` | ✔ | PM2.5 gate and method comparison under real cloud | `results/real_cloud_*` |
| `13_cloud_scenarios.py` | ✔ | Real-cloud occurrence, real-shaped holes, full cloud | `results/scenario_*` |
| `14_scenario_figure.py` | ✔ | IoU vs real cloud cover figure | `figures/fig_cloud_scenarios_*.png` |
| `15_freeze_heavy.py` | | Tune and freeze the two extra U-Nets | `frozen_config.json` entries |
| `16_report_tables.py` | ✔ | Result CSVs → Markdown tables | `tables_{val,test}.md` |
| `17_report_figures.py` | | Illustration figures (validation only) | `figures/fig_r*.png` |
| `18_freeze_record.py` | | Write SHA-256 hash codes of everything the test run uses | `results/freeze_record.json` |
| `19_test_figures.py` | | Figures from saved test results | `figures/fig_t*.png` |
| `20_paper_figures.py` | | Re-export all figures as vector PDFs in one style | `paper/figures/*.pdf` (created on demand) |
| `21_overview_figure.py` | | Figure 1 of the paper, from one real case | `paper/figures/fig_overview.pdf` (created on demand) |
| `22_empty_date_sensitivity.py` | | Post hoc: main-table IoU under other rules for empty-union dates (stored CSVs only) | `results/sensitivity_empty_dates.csv` |
| `23_high_everywhere_reference.py` | | Post hoc: "everything is high" reference per date; paired with CAMS raw under full cloud | `results/sensitivity_high_everywhere.csv` |
| `24_traced_numbers.py` | | Post hoc: numbers quoted in the documents; with `--rerun`, this machine's validation against the stored tables | `results/traced_data_facts.csv`; with `--rerun`, `results/traced_numbers_<system>_<machine>.csv` |

| Other file | Meaning |
|---|---|
| `frozen_config.json` | Threshold, tolerance band, tuned and fixed cut-offs, checkpoint hashes, U-Net settings and every pre-registered rule, in words |
| `results/freeze_record.json` | Hash codes checked before the test run |
| `results/test_opened.json` | Log of the single test opening (time, commit, config hash) |
| `results/*.log` | Console logs of training and of the test run |

## Stage 3 · `03_multiwinter_extension/` (v2, added in v1.1.0)

| File | What it does |
|---|---|
| `protocol_v2.json`, `ADDENDA.md` | Frozen v2 protocol with hashes; logged deviation and addenda A1–A3 |
| `v2lib.py` | Shared loaders, dataset (5 or 9 channels), loss, model list |
| `01`–`06` | Raw layout, per-winter arrays, CAMS download/mapping, previous/next passes, cases |
| `07_train_fold.py`, `08_evaluate_fold.py`, `09_summarise.py`, `run_all.sh` | Leave-one-winter-out training, scoring and pooling |
| `11_seed_repeat.py`, `run_seed7.sh` | Second-seed repeat (A1) |
| `12_real_cloud_v2.py`, `13_time_diagnosis.py`, `15_case_gallery.py` | Real cloud (A2), time-input diagnosis, case gallery (A3) |
| `00`, `10`, `14` | Step-0 learning curve and figures |
| `../Hanoi_AOD/maiac_data.py` | Dependency-free HDF4 reader for the MAIAC tiles |

## Exploratory · `experiments/nca/`

A neural cellular automaton (120 weights), contributed by Fraser Harrison. Its README covers the replay, the
comparison with v1 under identical settings, and an independent cross-check with the frozen v1 scorer.

## Results files you are most likely to need

| File | Content |
|---|---|
| `test_results.csv`, `valcheck_results.csv` | Every metric with 95 % CIs, by method and distance group |
| `test_paired.csv`, `valcheck_paired.csv` | Paired differences and verdicts |
| `test_per_date.csv` | Per-date metrics (the unit of the bootstrap) |
| `scenario_{val,test}_*.csv` | Real-cloud occurrence, real-shaped holes, full cloud |
| `real_cloud_{val,test}.csv`, `*_gate.json` | PM2.5 correlations (station readings themselves are not shipped) |

## Notebooks and paper

| File | What it is |
|---|---|
| `notebooks/demo_end_to_end.ipynb` | Picture-by-picture demo; recomputes validation numbers (equal at stored precision on an Apple M1 with the locked environment; in one Linux CPU run up to about 0.001 apart, more for the nearest-neighbour baseline; see [06_reproduce.md](06_reproduce.md)) |
| `notebooks/make_demo_notebook.py` | Generates the demo notebook |
