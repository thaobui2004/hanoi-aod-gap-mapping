#!/bin/bash
# Addendum A1 queue (docs/27): seed 7, U-Net fill and fill+time, 4 LOWO folds, then evaluation and summary.
# Resumable: a model whose seed7/results/train/<fold>_<model>.json exists is skipped.
# Another interpreter: PY=/path/to/python ./run_seed7.sh. It writes into seed7/results/: run it in a copy.
cd "$(dirname "$0")"
PY=${PY:-../01_preliminary_analysis/.venv/bin/python}
# Same guard as run_all.sh: a skipped model without its checkpoint would be left out of the evaluation.
missing=0
for hold in 2023_2024 2022_2023 2021_2022 2020_2021; do
  for m in fill fill_time; do
    if [ -f seed7/results/train/hold${hold}_${m}.json ] && [ ! -f seed7/checkpoints/hold${hold}_${m}.pt ]; then
      echo "MISSING seed7/checkpoints/hold${hold}_${m}.pt (its training log exists, so it would not be retrained)"
      missing=1
    fi
  done
done
if [ $missing = 1 ]; then
  echo "Nothing was run. Restore the seed-7 checkpoints, or, in a copy of the repository, delete the matching"
  echo "seed7/results/train/*.json files to retrain them."
  exit 1
fi
mkdir -p logs/seed7
for hold in 2023_2024 2022_2023 2021_2022 2020_2021; do
  for m in fill fill_time; do
    if [ -f seed7/results/train/hold${hold}_${m}.json ]; then echo "skip hold${hold}_${m}"; continue; fi
    echo "$(date '+%F %T') train hold${hold}_${m}"
    $PY 11_seed_repeat.py train --holdout $hold --model $m > logs/seed7/train_hold${hold}_${m}.log 2>&1 || { echo "FAILED hold${hold}_${m}"; exit 1; }
  done
  echo "$(date '+%F %T') evaluate hold${hold}"
  $PY 11_seed_repeat.py eval --holdout $hold > logs/seed7/eval_hold${hold}.log 2>&1 || { echo "FAILED eval ${hold}"; exit 1; }
done
$PY 11_seed_repeat.py summarise > logs/seed7/summary.log 2>&1
echo "$(date '+%F %T') all done"
