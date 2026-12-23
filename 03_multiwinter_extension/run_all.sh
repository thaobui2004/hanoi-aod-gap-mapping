#!/bin/bash
# v2 queue (protocol_v2.json). Resumable: a model whose results/train/<fold>_<model>.json exists is skipped.
# Order: per fold, 4 models then evaluation; then the 4 final all-development models (no evaluation here:
# the 2024-25 second look is run ONCE by hand: python 08_evaluate_fold.py --holdout none --second-look).
cd "$(dirname "$0")"
PY=../01_preliminary_analysis/.venv/bin/python
for hold in 2023_2024 2022_2023 2021_2022 2020_2021 none; do
  fold=$([ "$hold" = none ] && echo alldev || echo hold$hold)
  for m in fill segment fill_cams fill_time; do
    if [ -f results/train/${fold}_${m}.json ]; then echo "skip ${fold}_${m}"; continue; fi
    echo "$(date '+%F %T') train ${fold}_${m}"
    $PY 07_train_fold.py --holdout $hold --model $m > logs/train_${fold}_${m}.log 2>&1 || { echo "FAILED ${fold}_${m}"; exit 1; }
  done
  if [ "$hold" != none ]; then
    echo "$(date '+%F %T') evaluate ${fold}"
    $PY 08_evaluate_fold.py --holdout $hold > logs/eval_${fold}.log 2>&1 || { echo "FAILED eval ${fold}"; exit 1; }
    $PY 09_summarise.py > logs/summary.log 2>&1
  fi
done
echo "$(date '+%F %T') all done"
