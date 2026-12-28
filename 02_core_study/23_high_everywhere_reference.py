"""Post-hoc sensitivity: the "everything is high" reference, scored like the methods (per date, dates averaged).

Two sets of hidden pixels, for validation (2023-24) and test (2024-25):
    benchmark    the hidden pixels of the fixed benchmark cases
    full_cloud   every valid pixel of the target patches (13_cloud_scenarios.py, part C)
For full cloud it also gives the paired difference CAMS raw - everything high (frozen cut-off 0.422).
"all_dates" averages every date on which a score is defined; "cams_dates" only the dates on which the
CAMS raw full-cloud IoU is defined (the truth or CAMS has a high pixel); "table_dates" (benchmark only)
only the dates on which every method of the main table has a defined IoU (11 validation, 26 test).
"all_dates_empty_is_1" (full cloud only) keeps every date and counts an empty union as IoU = 1. The
full-cloud comparison depends on this convention, so both are reported and neither is preferred.

The intervals of CAMS raw differ slightly from results/scenario_*_full_cloud.csv although the means agree:
13_cloud_scenarios.py draws every bootstrap from one generator that advances from row to row, and this
script restarts the generator (seed 42) for each row.

No method is tuned or selected here. It was written after the test winter had been opened.
    python 23_high_everywhere_reference.py [--cams FILE] [--out FILE]
Needs cams_hanoi.npz (rebuilt by 02_map_cams.py). Default output: results/sensitivity_high_everywhere.csv
"""
from pathlib import Path
import argparse, json

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
CASES = ROOT / '01_preliminary_analysis' / 'results' / 'cases.csv'
FROZEN = json.loads((HERE / 'frozen_config.json').read_text())
THRESHOLD, CAMS_CUT, PATCH, SEED = FROZEN['threshold'], 0.422, 64, 42


def iou(truth, pred):
    union = (truth | pred).sum()
    return (truth & pred).sum() / union if union else np.nan


def boot(a):
    """Mean and 95% interval over dates (2000 resamples, seed 42), ignoring undefined dates."""
    a = np.asarray(a, float)
    a = a[np.isfinite(a)]
    rng = np.random.default_rng(SEED)
    b = [a[rng.integers(len(a), size=len(a))].mean() for _ in range(2000)]
    return dict(value=a.mean(), lo=np.percentile(b, 2.5), hi=np.percentile(b, 97.5), dates=len(a))


def per_date(split, aod, cams, masks):
    """Per date: everything-high IoU on benchmark and full-cloud pixels, and CAMS raw IoU under full cloud."""
    cases = pd.read_csv(CASES)
    cases = cases[cases.split == split]
    crop = lambda a, c: a[c.frame, c.row:c.row + PATCH, c.col:c.col + PATCH]
    bench, full = {}, {}
    for c in cases.itertuples():
        ref = crop(aod, c)
        gap = np.isfinite(ref) & masks[c.mask]
        bench.setdefault(c.date[:10], []).append(ref[gap])
    for c in cases.drop_duplicates(['frame', 'row', 'col']).itertuples():
        ref = crop(aod, c)
        valid = np.isfinite(ref)
        full.setdefault(c.date[:10], []).append((ref[valid], crop(cams, c)[valid]))
    rows = []
    for date in sorted(full):
        b = np.concatenate(bench[date]) >= THRESHOLD
        truth = np.concatenate([t for t, _ in full[date]]) >= THRESHOLD
        pred = np.concatenate([p for _, p in full[date]]) >= CAMS_CUT
        everywhere = np.ones_like(truth)
        rows.append(dict(date=date, benchmark_high=iou(b, np.ones_like(b)),
                         full_high=iou(truth, everywhere), full_cams=iou(truth, pred)))
    return pd.DataFrame(rows)


def table_dates(split):
    """Dates on which every method of the stored main table has a defined tuned IoU."""
    d = pd.read_csv(HERE / 'results' / {'val': 'valcheck_per_date.csv', 'test': 'test_per_date.csv'}[split])
    d = d[d.stratum == 'All']
    return set(d[d.filter(like='iou_tuned|').notna().all(axis=1)].date)


def summarise(split, d):
    rows = []
    for date_set, g in (('all_dates', d), ('cams_dates', d[d.full_cams.notna()])):
        for pixels, quantity, values in (
                ('benchmark', 'everything high', g.benchmark_high),
                ('full_cloud', 'everything high', g.full_high),
                ('full_cloud', 'CAMS raw', g.full_cams),
                ('full_cloud', 'CAMS raw - everything high', g.full_cams - g.full_high)):
            rows.append(dict(split=split, pixels=pixels, quantity=quantity, date_set=date_set, **boot(values)))
    cams_1, high_1 = d.full_cams.fillna(1.0), d.full_high.fillna(1.0)
    for quantity, values in (('everything high', high_1), ('CAMS raw', cams_1),
                             ('CAMS raw - everything high', cams_1 - high_1)):
        rows.append(dict(split=split, pixels='full_cloud', quantity=quantity, date_set='all_dates_empty_is_1',
                         **boot(values)))
    g = d[d.date.isin(table_dates(split))]
    rows.append(dict(split=split, pixels='benchmark', quantity='everything high', date_set='table_dates',
                     **boot(g.benchmark_high)))
    return rows


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--cams', type=Path, default=ROOT / 'data' / 'CAMS' / 'cams_hanoi.npz')
    ap.add_argument('--out', type=Path, default=HERE / 'results' / 'sensitivity_high_everywhere.csv')
    args = ap.parse_args()
    if not args.cams.exists():
        raise SystemExit(f'{args.cams} is missing: rebuild it with 02_map_cams.py (run in a copy of the repository).')
    with np.load(ROOT / 'data' / 'Hanoi_AOD' / 'hanoi.npz') as d:
        aod = d['aod']
    with np.load(ROOT / 'data' / 'Hanoi_AOD' / 'outside.npz') as d:
        masks = d['mask']
    with np.load(args.cams) as d:
        cams = d['cams']
    rows = []
    for split in ('val', 'test'):
        rows += summarise(split, per_date(split, aod, cams, masks))
    table = pd.DataFrame(rows).round(4)
    table.to_csv(args.out, index=False)
    print(table.to_string(index=False))


if __name__ == '__main__':
    main()
