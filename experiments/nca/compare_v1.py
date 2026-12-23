"""Compare the NCA with the team's frozen v1 models under identical settings.

Both sides are scored on the same 999 validation cases of winter 2023-24 with the same rules:
pixels pooled within each date, dates weighted equally, true and predicted high AOD at 0.462
(iou), prediction cut-off 0.452 (iou452 = the v1 "tuned" cut-off of U-Net fill and U-Net fill
(CAMS base)), MAE over 17 dates, IoU over the 11 dates with a nonempty union.

v1 per-date scores come from week2_aod_pipeline/results/valcheck_per_date.csv (frozen, release v1.0.0).
Before comparing, the script checks that the IDW baseline is identical date by date on both
sides, so both tables come from the same inputs. Paired intervals resample the common dates
10,000 times (seed 42), as in the other NCA tables.

    python experiments/nca/compare_v1.py            # uses results/full_results/daily.csv
    python experiments/nca/compare_v1.py --work     # uses a fresh replay in work/
Output: results/compare_v1.csv, results/compare_v1_paired.csv
"""
import argparse
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
V1 = HERE.parents[1] / 'week2_aod_pipeline' / 'results' / 'valcheck_per_date.csv'
METRICS = {'mae': 'mae', 'iou': 'iou_fixed', 'iou452': 'iou_tuned'}     # NCA column -> v1 column
V1_MODELS = {'U-Net fill': 'U-Net fill', 'U-Net fill (CAMS base)': 'U-Net fill (CAMS base)',
             'IDW': 'IDW', 'CAMS-anchored IDW': 'CAMS-anchored IDW'}
NCA_MODELS = {'NCA one winter, IDW start': 'one', 'NCA one winter, CAMS start': 'one_CAMS',
              'NCA four winters, IDW start': 'four', 'NCA four winters, CAMS start': 'four_CAMS'}
SETTINGS = {   # training data, optimiser updates, starting map, how the final weights were chosen
    'IDW': ('none', '-', '-', '-'),
    'CAMS-anchored IDW': ('none', '-', '-', '-'),
    'U-Net fill': ('2023-24 outside patches x 3 masks (16,020)', '5,000', 'IDW',
                   'lowest loss on these validation cases'),
    'U-Net fill (CAMS base)': ('2023-24 outside patches, heavy masks, anchored base', '20 epochs x batch 64', 'CAMS-anchored IDW',
                               'lowest loss on these validation cases'),
    'NCA one winter, IDW start': ('2023-24 outside patches x 3 masks (16,020)', '5,020', 'IDW',
                                  'final epoch; design chosen after viewing validation'),
    'NCA one winter, CAMS start': ('same weights as above', '5,020', 'CAMS-anchored IDW', 'as above'),
    'NCA four winters, IDW start': ('2020-21 to 2023-24 outside patches x 3 masks (78,477)', '24,540', 'IDW',
                                    'final epoch; design chosen after viewing validation'),
    'NCA four winters, CAMS start': ('same weights as above', '24,540', 'CAMS-anchored IDW', 'as above'),
}
PAIRS = [   # (a, b, matched?) a - b
    ('NCA one winter, IDW start', 'U-Net fill', 'matched: same data, same number of updates, same start map'),
    ('NCA one winter, CAMS start', 'U-Net fill (CAMS base)', 'same data and start map; training differs (NCA trained on IDW start)'),
    ('NCA four winters, CAMS start', 'U-Net fill', 'not matched: 4 winters and about 5x more updates'),
    ('NCA four winters, CAMS start', 'U-Net fill (CAMS base)', 'not matched: 4 winters and about 5x more updates'),
]


def boot(x, rng, n=10_000):
    x = x[np.isfinite(x)]
    b = rng.choice(x, (n, len(x))).mean(1)
    return x.mean(), np.percentile(b, 2.5), np.percentile(b, 97.5), len(x)


def main():
    ap = argparse.ArgumentParser(description=__doc__.split('\n')[0])
    ap.add_argument('--work', action='store_true', help='read the NCA scores from work/ instead of results/')
    a = ap.parse_args()
    src = (HERE / 'work' if a.work else HERE / 'results') / 'full_results' / 'daily.csv'
    nca = pd.read_csv(src); nca = nca[nca.band == 'all'].set_index('date').sort_index()
    v1 = pd.read_csv(V1); v1 = v1[v1.stratum == 'All'].set_index('date').reindex(nca.index)
    assert (v1.n.values == nca.pixels.values).all(), 'different cases'
    for m, c in METRICS.items():   # same inputs: IDW must be identical on every date
        x, y = nca[f'{m}_IDW'].to_numpy(float), v1[f'{c}|IDW'].to_numpy(float)
        assert (np.isnan(x) == np.isnan(y)).all() and np.allclose(x[~np.isnan(x)], y[~np.isnan(y)], atol=1e-6), \
            f'IDW {m} differs from frozen v1; re-run replay.py in the release environment (requirements-lock.txt)'
    cols = {}
    for name, key in V1_MODELS.items():
        cols[name] = {m: v1[f'{c}|{key}'].to_numpy(float) for m, c in METRICS.items()}
    for name, key in NCA_MODELS.items():
        cols[name] = {m: nca[f'{m}_{key}'].to_numpy(float) for m in METRICS}
    rows = []
    for name, d in cols.items():
        tr, up, start, pick = SETTINGS[name]
        rows.append(dict(method=name, training_data=tr, updates=up, start_map=start, weights_chosen_by=pick,
                         **{m: np.nanmean(v) for m, v in d.items()}, mae_dates=int(np.isfinite(d['mae']).sum()),
                         iou_dates=int(np.isfinite(d['iou']).sum())))
    table = pd.DataFrame(rows)
    rng = np.random.default_rng(42); paired = []
    for x, y, note in PAIRS:
        for m in METRICS:
            mean, lo, hi, n = boot(cols[x][m] - cols[y][m], rng)
            better = (hi < 0 if m == 'mae' else lo > 0)
            worse = (lo > 0 if m == 'mae' else hi < 0)
            paired.append(dict(a=x, b=y, comparison=note, metric=m, dates=n, difference=mean, lo=lo, hi=hi,
                               verdict='a better' if better else 'b better' if worse else 'no clear difference'))
    paired = pd.DataFrame(paired)
    out = HERE / ('work' if a.work else 'results')
    table.to_csv(out / 'compare_v1.csv', index=False)
    paired.to_csv(out / 'compare_v1_paired.csv', index=False)
    print(table[['method', 'updates', 'start_map', 'mae', 'iou', 'iou452']].round(5).to_string(index=False))
    print(paired[['a', 'b', 'metric', 'difference', 'lo', 'hi', 'verdict']].round(5).to_string(index=False))


if __name__ == '__main__':
    main()
