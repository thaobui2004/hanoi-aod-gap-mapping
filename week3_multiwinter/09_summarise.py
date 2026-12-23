"""Summarise v2 fold results (protocol_v2.json): per held-out winter and pooled over all held-out winters.

Per date: pooled sums -> MAE and IoU; dates averaged; 95% bootstrap over dates (2000, seed 42).
Pooled over winters: dates of all held-out winters together (each date once), plus the range of the
per-winter values. Paired differences: each method vs IDW, U-Net fill + time vs U-Net fill,
U-Net fill vs U-Net segment (O1), same dates.
  python 09_summarise.py               -> results/v2_results.csv, results/v2_paired.csv
  python 09_summarise.py --second-look -> results/v2_secondlook_*.csv  (2024-25, labelled post-hoc)
"""
from pathlib import Path
import argparse

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
METRICS = {'mae': None, 'iou_fixed': 'fixed', 'iou_tuned': 'tuned', 'iou_band': 'band', 'iou_v1thr': 'v1thr'}
PAIRS = [('U-Net fill', 'IDW'), ('U-Net fill (CAMS base)', 'IDW'), ('CAMS-anchored IDW', 'IDW'),
         ('U-Net fill + time', 'U-Net fill'), ('U-Net fill', 'U-Net segment'), ('U-Net fill (CAMS base)', 'CAMS-anchored IDW')]


def per_date(df):
    out = df[['winter', 'date', 'method']].copy()
    out['mae'] = df['abs_err'] / df['n'] if 'abs_err' in df else np.nan
    out.loc[df['method'] == 'U-Net segment', 'mae'] = np.nan   # no AOD values: no MAE (sum of empty = 0 otherwise)
    for k, t in METRICS.items():
        if t:
            cols = [f'tp_{t}', f'fp_{t}', f'fn_{t}']
            if all(c in df for c in cols):
                den = df[cols].sum(axis=1)
                out[k] = (df[f'tp_{t}'] / den).where(den > 0)
    return out


def boot(values, rng, n=2000):
    v = values[np.isfinite(values)]
    if not len(v):
        return np.nan, np.nan, np.nan, 0
    b = [v[rng.integers(len(v), size=len(v))].mean() for _ in range(n)]
    return v.mean(), np.percentile(b, 2.5), np.percentile(b, 97.5), len(v)


def verdict(metric, lo, hi):
    if lo <= 0 <= hi or not np.isfinite(lo):
        return 'no clear difference'
    a_better = hi < 0 if metric == 'mae' else lo > 0
    return 'a better' if a_better else 'b better'


def main():
    ap = argparse.ArgumentParser(); ap.add_argument('--second-look', action='store_true'); a = ap.parse_args()
    files = sorted((HERE / 'results' / 'eval').glob('alldev_secondlook_per_date.csv' if a.second_look else 'hold*_per_date.csv'))
    d = per_date(pd.concat([pd.read_csv(f) for f in files], ignore_index=True))
    rng = np.random.default_rng(42)
    rows = []
    for scope, g0 in [('pooled', d)] + [(w, g) for w, g in d.groupby('winter')]:
        for m, g in g0.groupby('method'):
            r = dict(scope=scope, method=m)
            for k in METRICS:
                r[k], r[f'{k}_lo'], r[f'{k}_hi'], r[f'{k}_dates'] = boot(g[k].to_numpy(dtype=float), rng)
            r['dates'] = g.date.nunique()
            rows.append(r)
    res = pd.DataFrame(rows)
    if not a.second_look:     # between-winter range of each metric
        per_w = res[res.scope != 'pooled']
        for k in ('mae', 'iou_fixed', 'iou_tuned'):
            rng_w = per_w.groupby('method')[k].agg(['min', 'max'])
            res.loc[res.scope == 'pooled', f'{k}_winter_min'] = res.loc[res.scope == 'pooled', 'method'].map(rng_w['min'])
            res.loc[res.scope == 'pooled', f'{k}_winter_max'] = res.loc[res.scope == 'pooled', 'method'].map(rng_w['max'])
    paired = []
    for scope, g0 in [('pooled', d)] + [(w, g) for w, g in d.groupby('winter')]:
        wide = {k: g0.pivot_table(index=['winter', 'date'], columns='method', values=k) for k in METRICS}
        for x, y in PAIRS:
            for k, w in wide.items():
                if x in w and y in w:
                    diff = (w[x] - w[y]).to_numpy(dtype=float)
                    m, lo, hi, n = boot(diff, rng)
                    paired.append(dict(scope=scope, a=x, b=y, metric=k, diff=m, lo=lo, hi=hi, dates=n,
                                       verdict=verdict(k, lo, hi)))
    tag = 'v2_secondlook' if a.second_look else 'v2'
    res.round(4).to_csv(HERE / 'results' / f'{tag}_results.csv', index=False)
    pd.DataFrame(paired).round(4).to_csv(HERE / 'results' / f'{tag}_paired.csv', index=False)
    show = res[res.scope == 'pooled'][['method', 'dates', 'mae', 'iou_fixed', 'iou_fixed_lo', 'iou_fixed_hi', 'iou_tuned', 'iou_v1thr']]
    print(('2024-25 SECOND LOOK (post-hoc)\n' if a.second_look else f'{len(files)} folds pooled\n') + show.round(4).to_string(index=False))
    pp = pd.DataFrame(paired)
    print(pp[(pp.scope == 'pooled') & pp.metric.isin(['mae', 'iou_tuned'])].round(4).to_string(index=False))


if __name__ == '__main__':
    main()
