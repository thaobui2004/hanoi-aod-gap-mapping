"""Independent cross-check: score the NCA with the team's FROZEN v1 scorer, next to the v1 methods.

`compare_v1.py` compares the NCA's own scores with the v1 score files. This script goes one step further:
1. It runs the frozen v1 pipeline (`week2_aod_pipeline/10_evaluate_test.py`: predictions() and score()) on
   the 999 validation cases. This produces every v1 method's value for each hidden pixel.
2. It checks pixel by pixel that the NCA inputs belong to the same pixels: the hidden truth must be identical, and
   so must the IDW base.
3. It adds the NCA predictions as extra methods and scores everything in ONE call of the frozen v1 score().
   For every method this uses the same dates, pooling, bootstrap and cut-off rules: fixed 0.462, and tuned 0.452,
   which is v1's tuned cut-off for IDW and U-Net fill.
4. It asserts that the v1 methods reproduce the frozen validation table (`valcheck_results.csv`), and that the NCA
   numbers match `results/compare_v1.csv`.

Needs a completed replay (work/cache/cams_val.npz) and data/CAMS/cams_hanoi.npz, which the demo notebook rebuilds.
    python experiments/nca/crosscheck_v1.py
Output: work/crosscheck_v1.csv
"""
from pathlib import Path
import importlib.util
import sys

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
W2 = HERE.parents[1] / 'week2_aod_pipeline'
sys.path.insert(0, str(HERE))
from nca import evolve  # noqa: E402

spec = importlib.util.spec_from_file_location('ev', W2 / '10_evaluate_test.py')
ev = importlib.util.module_from_spec(spec); spec.loader.exec_module(ev)

NCA = {'NCA one winter, IDW start': ('one', 'base'), 'NCA one winter, CAMS start': ('one', 'anchored'),
       'NCA four winters, IDW start': ('four', 'base'), 'NCA four winters, CAMS start': ('four', 'anchored')}


def predict(x, d, model):
    y = np.empty_like(x)
    for i in range(0, len(x), 8):
        y[i:i + 8] = evolve(x[i:i + 8], d[i:i + 8], model)[0]
    return y


def main():
    px = ev.predictions('val', 'cpu')
    with np.load(HERE / 'work' / 'cache' / 'cams_val.npz') as a:
        data = {k: a[k] for k in ('base', 'anchored', 'dist', 'truth', 'dates')}
    gap = np.isfinite(data['truth'])
    assert gap.sum() == len(px), 'different number of hidden pixels'
    assert np.array_equal(data['truth'][gap].astype('float32'), px.truth.to_numpy('float32')), 'different truth pixels'
    nb, vb = data['base'][gap], px['IDW'].to_numpy()
    idw_diff = np.abs(nb - vb).max()
    n_diff = int((nb != vb).sum())
    flips = int(((nb >= 0.462) != (vb >= 0.462)).sum() + ((nb >= 0.452) != (vb >= 0.452)).sum())
    # Both sides store IDW in float16 and may round the same value one float16 step apart.
    assert idw_diff <= 2 ** -11 and flips == 0, f'IDW base differs by {idw_diff} ({flips} threshold flips)'
    print(f'IDW: {n_diff:,} of {len(nb):,} pixels differ by one float16 rounding step (max {idw_diff:.5f}); '
          f'{flips} of them change side of 0.462 or 0.452')
    anch_diff = np.abs(data['anchored'][gap] - px['CAMS-anchored IDW'].to_numpy()).max()
    print(f'pixels {len(px):,}; truth identical; '
          f'CAMS-anchored start vs v1 CAMS-anchored IDW: max diff {anch_diff:.4f} (float16 storage)')
    for name, (run, start) in NCA.items():
        with np.load(HERE / 'models' / 'full_results' / run / 'epoch20.npz') as a:
            model = a['w'], a['v']
        px[name] = predict(data[start], data['dist'], model)[gap]
        ev.FILL.append(name); ev.ALL.insert(-1, name)
        ev.CUT[name], ev.FIXED[name] = 0.452, ev.THRESHOLD
    _, table, diffs = ev.score(px)
    allr = table[table.stratum == 'All'].set_index('method')

    frozen = pd.read_csv(W2 / 'results' / 'valcheck_results.csv').query("stratum == 'All'").set_index('method')
    for m in ['IDW', 'CAMS-anchored IDW', 'U-Net fill', 'U-Net fill (CAMS base)']:
        for k in ('mae', 'iou_fixed', 'iou_tuned'):
            assert abs(allr.loc[m, k] - frozen.loc[m, k]) < 6e-5, (m, k, allr.loc[m, k], frozen.loc[m, k])
    print('v1 methods reproduce the frozen validation table (valcheck_results.csv)')

    reported = pd.read_csv(HERE / 'results' / 'compare_v1.csv').set_index('method')
    rows = []
    for m in list(NCA) + ['U-Net fill', 'U-Net fill (CAMS base)', 'IDW', 'CAMS-anchored IDW']:
        r = dict(method=m, mae=allr.loc[m, 'mae'], iou_fixed=allr.loc[m, 'iou_fixed'], iou_tuned=allr.loc[m, 'iou_tuned'],
                 iou_fixed_ci=f"[{allr.loc[m, 'iou_fixed_lo']:.3f}, {allr.loc[m, 'iou_fixed_hi']:.3f}]")
        if m in reported.index:
            r['reported_mae'], r['reported_iou'], r['reported_iou452'] = reported.loc[m, ['mae', 'iou', 'iou452']]
            ok = (abs(r['mae'] - r['reported_mae']) < 1e-6 and abs(r['iou_fixed'] - r['reported_iou']) < 1e-6
                  and abs(r['iou_tuned'] - r['reported_iou452']) < 1e-6)
            r['matches_report'] = ok
        rows.append(r)
    out = pd.DataFrame(rows)
    (HERE / 'work').mkdir(exist_ok=True)
    out.to_csv(HERE / 'work' / 'crosscheck_v1.csv', index=False)
    print(out.round(5).to_string(index=False))
    d = diffs[(diffs.stratum == 'All') & diffs.method.str.startswith('NCA') & (diffs.metric != 'iou_band')]
    print('\nfrozen v1 paired test against IDW (2,000 resamples, as in v1):')
    print(d[['method', 'against', 'metric', 'diff', 'lo', 'hi', 'verdict']].round(4).to_string(index=False))
    nca_rows = out[out.method.str.startswith('NCA')]
    assert nca_rows.matches_report.all(), 'NCA numbers differ from results/compare_v1.csv'
    print('\nALL NCA NUMBERS MATCH results/compare_v1.csv')


if __name__ == '__main__':
    main()
