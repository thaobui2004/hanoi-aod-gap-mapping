# Changelog


## Unreleased

* The `paper/` folder was removed while the paper is being revised. It will be added again when it is ready.
  Earlier versions remain in tags `v1.0.0` and `v1.1.0`.

**29 Dec 2026**

These changes add new files and correct text. Frozen files, checkpoints and stored result tables of v1.1.0 are not
changed.

**Added: post-hoc checks** (written after the test winter had been opened; they tune nothing)
* `02_core_study/22_empty_date_sensitivity.py`: main-table IoU under other rules for dates with an empty union
  (`results/sensitivity_empty_dates.csv`).
* `02_core_study/23_high_everywhere_reference.py`: the "everything is high" map scored per date, and paired with
  CAMS raw under full cloud (`results/sensitivity_high_everywhere.csv`).
* `02_core_study/24_traced_numbers.py`: recomputes numbers quoted in the documents
  (`results/traced_data_facts.csv`). With `--rerun` it re-runs validation on this machine and writes
  `results/traced_numbers_<system>_<machine>.csv`, with library versions and the SHA-256 of `cams_hanoi.npz`; it
  does not replace an existing re-run file without `--force`. Stored re-runs: `traced_numbers_darwin_arm64.csv`
  (Apple M1, locked environment) and `traced_numbers_linux_x86_64.csv` (Linux CPU, library versions not recorded).
* `03_multiwinter_extension/checkpoints_alldev.sha256`: SHA-256 codes of the four all-development models. They were
  recorded after release and are not part of the protocol freeze. Check with `shasum -a 256 -c checkpoints_alldev.sha256`
  (GNU coreutils alternative: `grep -v '^#' checkpoints_alldev.sha256 | sha256sum -c`).
* `tests/test_fixes.py`: tests for the new scripts and guards (needs `pytest`).

**Changed: safety guards**
* `run_all.sh` and `run_seed7.sh` stop before running anything if a training log exists but its checkpoint is
  missing. Before, the model was left out and the stored per-date tables were overwritten.
* Both accept another interpreter through `PY`.
* `.gitignore` now excludes station-level PM2.5 pair files (`real_cloud_*_pairs.csv`), the locally written
  `02_core_study/results/traced_data_facts.csv` and `final_report/` (created on demand).

**Corrected claims** (the stored results are the same; the wording changed)
* The 0.462 threshold is the 90th percentile of the Hanoi box in winter 2023-24, not of all training retrievals
  (the training patches outside the box give 0.357).
* All 17 validation dates also appear in the training patches outside the box.
* IoU drops empty-union dates separately for each method. The date sets are now stated.
* Under full cloud, the paired comparison with "everything is high" was computed for CAMS raw only. On the test
  winter it is a tie under both ways of treating empty-union dates; on validation CAMS raw is higher.
* Several IoU differences with IDW under real cloud shapes are ties.
* v2 training used at least 5,000 steps (5,448–6,130), not exactly 5,000.
* The v1 and v2 margins on 2024-25 are not matched comparisons. The "about 8 km" statement is descriptive, not
  tested. The explanation for the time input not helping is not tested.
* The NCA comparison with U-Net fill (CAMS base) is not matched.

**Reproducibility**
* On an Apple M1 with the locked environment, a re-run reproduces the overall (all-distance) values of the stored validation tables at 4 decimals
  with no paired verdict changed (`traced_numbers_darwin_arm64.csv`). In one Linux x86_64 CPU re-run (library
  versions not recorded), overall IoU differed by up to about 0.0012, the nearest-neighbour band IoU was 0.59
  against 0.65, and 5 + 7 borderline paired verdicts on validation changed. A likely cause, not isolated, is the
  order of ties among equally distant neighbours and platform-dependent floating-point arithmetic.
* Under full cloud on validation, CAMS raw beats "everything is high", but the CAMS cut-off was tuned on that winter.
* The ~40 % other-satellite share of neighbouring passes was checked for 2023-24 and 2024-25 only.
* `docs/06_reproduce.md` now says which scripts overwrite stored or frozen files; run them in a copy.

## v1.1.0 (24 Dec 2026)

v1 models, data and results are unchanged.

**Changed: folder names.**
* The stage folders were renamed: `week1_aod_pipeline/` → `01_preliminary_analysis/`, `week2_aod_pipeline/` →
  `02_core_study/`, and (v2) `03_multiwinter_extension/`. Three file names and the wording "Week 1/2" → "Stage 1/2"
  changed with them.
* Inside the code only path strings changed, plus one documented line in the test guard. `python verify_freeze.py`
  proves that every frozen file still matches its original freeze hash once these renames are reversed. Tag
  `v1.0.0` keeps the byte-exact tree.
* The demo notebook was regenerated and re-executed, and `paper/main.pdf` was recompiled. Its text is unchanged
  except "Week 1" → "Stage 1".

**Added: v2 multi-winter extension** (`03_multiwinter_extension/`, [docs/09](docs/09_v2_multiwinter.md))
* Three more MAIAC winters (2020-21, 2021-22, 2022-23) and a leave-one-winter-out evaluation over four development
  winters (95 dates).
* Protocol frozen before training (`protocol_v2.json`). One logged reporting-only deviation, and three addenda with
  their rules written before their results (`ADDENDA.md`).
* Results tables for:
  * all folds;
  * a second-seed repeat;
  * real-cloud scenarios;
  * a time-input diagnosis;
  * a rule-based case gallery;
  * a post-hoc second look at 2024-25.
* The four final U-Nets trained on all development winters (`checkpoints/alldev_*.pt`). The 16 fold models are
  attached to the GitHub release.
* CAMS forecast files for the three new winters (`data/CAMS/`).
* MAIAC file manifests with SHA-256 checksums for all five winters (`data/raw/maiac/*/manifest.csv`).
* English results page `docs/09_v2_multiwinter.md` and Vietnamese update `docs/vi/v2_capnhat.md`.

**Added: exploratory NCA experiment** (`experiments/nca/`, contributed by Fraser Harrison)
* A 120-weight neural cellular automaton.
* Compared with the frozen v1 U-Nets on the same validation cases under identical settings.

## v1.0.0 (19 Dec 2026)

First artifact release: code, data, trained models, results, documents (English and Vietnamese), demo notebook and
paper.
