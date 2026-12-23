# Stage 2 · U-Nets, evaluation and real-cloud analyses

Numbered scripts, run from this folder. What each one does, and which ones are frozen (must stay byte-identical for the guarded test run): `../docs/07_code_map.md`. Commands and run order: `../docs/06_reproduce.md`.

* `frozen_config.json`: every threshold, cut-off, checkpoint hash and pre-registered rule.
* `checkpoints/`: the trained U-Nets (the four used in the paper plus two fairness-check variants).
* `results/`: every result behind the paper, including the freeze record and the test-opening log. PM2.5 station readings are not included (licences; see `../DATA_LICENSES.md`).
