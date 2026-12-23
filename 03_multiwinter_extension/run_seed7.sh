#!/bin/bash
# Addendum A1 queue (docs/27): seed 7, U-Net fill and fill+time, 4 LOWO folds, then evaluation and summary.
# Resumable: a model whose seed7/results/train/<fold>_<model>.json exists is skipped.
cd "$(dirname "$0")"
PY=../01_preliminary_analysis/.venv/bin/python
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
