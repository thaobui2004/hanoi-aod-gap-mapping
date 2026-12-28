"""Post-hoc sensitivity: how dates with an empty union change the main-table tuned IoU.

IoU is undefined on a date where neither the truth nor the prediction has a high pixel. The published
tables drop such dates separately for each method, so methods can be averaged over different dates.
This script reads ONLY the stored per-date tables (stratum "All") and reports, per split and method:

    published    mean over the dates where this method's IoU is defined (the published rule)
    common       mean over the dates where every method's IoU is defined
    empty_is_1   all dates, an empty union counted as IoU = 1

Nothing is tuned or re-scored.
    python 22_empty_date_sensitivity.py [--out FILE]     # default: results/sensitivity_empty_dates.csv
"""
from pathlib import Path
import argparse

import pandas as pd

RES = Path(__file__).resolve().parent / 'results'
SPLITS = {'test': 'test_per_date.csv', 'val': 'valcheck_per_date.csv'}


def sensitivity(split):
    d = pd.read_csv(RES / SPLITS[split])
    d = d[d.stratum == 'All']
    iou = d[[c for c in d.columns if c.startswith('iou_tuned|')]]
    iou.columns = [c.split('|', 1)[1] for c in iou.columns]
    common = iou.dropna()
    return pd.DataFrame([dict(split=split, method=m, dates=len(iou), dates_published=int(iou[m].notna().sum()),
                              dates_common=len(common), published=iou[m].mean(), common=common[m].mean(),
                              empty_is_1=iou[m].fillna(1.0).mean()) for m in iou.columns])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--out', type=Path, default=RES / 'sensitivity_empty_dates.csv')
    args = ap.parse_args()
    table = pd.concat([sensitivity(s) for s in SPLITS], ignore_index=True)
    table.round(4).to_csv(args.out, index=False)
    print(table.round(4).to_string(index=False))


if __name__ == '__main__':
    main()
