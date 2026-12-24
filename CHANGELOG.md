# Changelog


## Unreleased

* The `paper/` folder was removed while the paper is being revised. It will be added again when it is ready.
  Earlier versions remain in tags `v1.0.0` and `v1.1.0`.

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
