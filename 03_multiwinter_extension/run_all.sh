#!/bin/bash
# v2 queue (protocol_v2.json). Resumable: a model whose results/train/<fold>_<model>.json exists is skipped.
# Order: per fold, 4 models then evaluation; then the 4 final all-development models (no evaluation here:
# the 2024-25 second look is run ONCE by hand: python 08_evaluate_fold.py --holdout none --second-look).
# Another interpreter: PY=/path/to/python ./run_all.sh
# It writes into results/: run it in a copy of the repository if you want to keep the shipped tables.
cd "$(dirname "$0")"
PY=${PY:-../01_preliminary_analysis/.venv/bin/python}
# Stop before doing anything if a model would be skipped (its training log exists) but its checkpoint is absent:
# 08 would leave that model out and overwrite the stored per-date tables with incomplete ones.
missing=0
for fold in hold2023_2024 hold2022_2023 hold2021_2022 hold2020_2021 alldev; do
  for m in fill segment fill_cams fill_time; do
    if [ -f results/train/${fold}_${m}.json ] && [ ! -f checkpoints/${fold}_${m}.pt ]; then
      echo "MISSING checkpoints/${fold}_${m}.pt (results/train/${fold}_${m}.json exists, so it would not be retrained)"
      missing=1
    fi
  done
done
if [ $missing = 1 ]; then
  echo "Nothing was run. Put the fold models from the v1.1.0 release assets into checkpoints/, or, in a copy of"
  echo "the repository, delete the matching results/train/*.json files to retrain them."
  exit 1
fi
mkdir -p logs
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
