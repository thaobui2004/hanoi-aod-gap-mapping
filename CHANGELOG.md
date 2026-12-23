# Changelog

## v1.1.0 (unreleased)

v1 code, models, data and results are unchanged. The frozen v1 files are byte-identical to v1.0.0.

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
