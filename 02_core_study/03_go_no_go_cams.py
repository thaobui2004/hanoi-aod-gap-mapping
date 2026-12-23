"""Go/no-go check (validation set only): does CAMS help fill AOD deep inside large gaps?

Methods, all scored only on hidden valid pixels of the Stage 1 validation cases:
  IDW                    8 nearest visible pixels, weight 1/d^2 (Stage 1 baseline)
  CAMS + offset          CAMS shifted by the mean (MAIAC - CAMS) of the visible pixels
  CAMS-anchored IDW      IDW of the residual (MAIAC - CAMS), then CAMS added back

Rule (fixed before the check): GO if CAMS-anchored IDW has lower MAE than IDW in the > 16 km stratum
and the 95% bootstrap CI of the per-date paired difference excludes 0.
The test set (winter 2024-25) is NOT used here.
"""
from pathlib import Path
import json

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from scipy.spatial import cKDTree

ROOT = Path(__file__).resolve().parents[1]
DATA, CAMS = ROOT / 'data' / 'Hanoi_AOD', ROOT / 'data' / 'CAMS'
W1 = ROOT / '01_preliminary_analysis'
OUT = Path(__file__).resolve().parent
(OUT / 'figures').mkdir(exist_ok=True)
(OUT / 'results').mkdir(exist_ok=True)

PATCH, SEED = 64, 42
THRESHOLD = json.loads((W1 / 'splits' / 'preliminary_config.json').read_text())['threshold']
NOISE_FLOOR = 0.077                     # median same-day Terra-Aqua difference (Stage 1)
STRATA = [(0, 4, '0–4 km'), (4, 16, '4–16 km'), (16, 999, '> 16 km')]
METHODS = ['IDW', 'CAMS + offset', 'CAMS-anchored IDW']
COLORS = {'IDW': '#f47230', 'CAMS + offset': '#257de0', 'CAMS-anchored IDW': '#00b894'}


def idw(values, visible, gap):
    dist, idx = cKDTree(np.argwhere(visible)).query(np.argwhere(gap), k=8)
    w = 1.0 / dist ** 2
    return (w * values[visible][idx]).sum(1) / w.sum(1), dist[:, 0]


def main():
    with np.load(DATA / 'hanoi.npz') as d:
        aod = d['aod']
    with np.load(DATA / 'outside.npz') as d:
        masks = d['mask']
    with np.load(CAMS / 'cams_hanoi.npz') as d:
        cams = d['cams']
    cases = pd.read_csv(W1 / 'results' / 'cases.csv', parse_dates=['date'])
    cases = cases[cases.split == 'val']

    pixels = []
    for case in cases.itertuples():
        ref = aod[case.frame, case.row:case.row + PATCH, case.col:case.col + PATCH]
        cam = cams[case.frame, case.row:case.row + PATCH, case.col:case.col + PATCH]
        gap = np.isfinite(ref) & masks[case.mask]
        visible = np.isfinite(ref) & ~masks[case.mask]
        plain, dist = idw(ref, visible, gap)
        resid, _ = idw(ref - cam, visible, gap)
        offset = np.mean(ref[visible] - cam[visible])
        preds = {'IDW': plain, 'CAMS + offset': cam[gap] + offset, 'CAMS-anchored IDW': cam[gap] + resid}
        truth = ref[gap]
        frame = pd.DataFrame({'date': case.date, 'dist': dist, 'truth': truth})
        for m, p in preds.items():
            frame[m] = p
        pixels.append(frame)
    px = pd.concat(pixels, ignore_index=True)
    px['stratum'] = pd.cut(px.dist, [s[0] for s in STRATA] + [999], labels=[s[2] for s in STRATA], right=False)
    print(f'{len(cases)} validation cases, {cases.date.nunique()} dates, {len(px):,} hidden pixels')

    rng = np.random.default_rng(SEED)

    def boot(values):
        values = np.asarray(values)
        b = [values[rng.integers(len(values), size=len(values))].mean() for _ in range(2000)]
        return values.mean(), np.percentile(b, 2.5), np.percentile(b, 97.5)

    rows = []
    for (stratum, date), g in px.groupby(['stratum', 'date'], observed=True):
        rec = dict(stratum=stratum, date=date, n=len(g))
        truth_high = g.truth >= THRESHOLD
        for m in METHODS:
            rec[f'mae_{m}'] = np.abs(g[m] - g.truth).mean()
            pred_high = g[m] >= THRESHOLD
            union = (truth_high | pred_high).sum()
            rec[f'iou_{m}'] = (truth_high & pred_high).sum() / union if union else np.nan
        rows.append(rec)
    per_date = pd.DataFrame(rows)
    per_date.to_csv(OUT / 'results' / 'cams_go_no_go_per_date.csv', index=False)

    summary = []
    for stratum, g in per_date.groupby('stratum', observed=True):
        rec = dict(stratum=stratum, dates=len(g), pixels=int(g.n.sum()))
        for m in METHODS:
            mean, lo, hi = boot(g[f'mae_{m}'])
            rec.update({f'MAE {m}': mean, f'MAE {m} lo': lo, f'MAE {m} hi': hi})
            rec[f'IoU {m}'] = g[f'iou_{m}'].mean()
        for m in METHODS[1:]:
            mean, lo, hi = boot(g[f'mae_{m}'] - g['mae_IDW'])
            rec.update({f'diff {m} - IDW': mean, f'diff {m} lo': lo, f'diff {m} hi': hi})
        summary.append(rec)
    summary = pd.DataFrame(summary)
    summary.round(4).to_csv(OUT / 'results' / 'cams_go_no_go_summary.csv', index=False)
    cols = ['stratum', 'dates', 'pixels'] + [f'MAE {m}' for m in METHODS] + \
           ['diff CAMS-anchored IDW - IDW', 'diff CAMS-anchored IDW lo', 'diff CAMS-anchored IDW hi'] + \
           [f'IoU {m}' for m in METHODS]
    print(summary[cols].round(4).to_string(index=False))

    deep = summary.set_index('stratum').loc['> 16 km']
    go = bool(deep['diff CAMS-anchored IDW - IDW'] < 0 and deep['diff CAMS-anchored IDW hi'] < 0)
    decision = dict(
        decision='GO' if go else 'NO-GO',
        deep_mae_idw=round(float(deep['MAE IDW']), 4),
        deep_mae_anchored=round(float(deep['MAE CAMS-anchored IDW']), 4),
        deep_diff=round(float(deep['diff CAMS-anchored IDW - IDW']), 4),
        deep_diff_ci=[round(float(deep['diff CAMS-anchored IDW lo']), 4), round(float(deep['diff CAMS-anchored IDW hi']), 4)],
        deep_dates=int(deep['dates']), noise_floor=NOISE_FLOOR)
    (OUT / 'results' / 'cams_go_no_go_decision.json').write_text(json.dumps(decision, indent=2))
    print('\nDecision:', json.dumps(decision))

    # Figure: MAE by stratum, with 95% CI over dates.
    plt.rcParams.update({'font.size': 9, 'axes.spines.top': False, 'axes.spines.right': False})
    fig, ax = plt.subplots(figsize=(7, 3.2))
    x = np.arange(len(summary))
    width = 0.26
    for k, m in enumerate(METHODS):
        mean = summary[f'MAE {m}']
        err = [mean - summary[f'MAE {m} lo'], summary[f'MAE {m} hi'] - mean]
        ax.bar(x + (k - 1) * width, mean, width * 0.92, color=COLORS[m], label=m)
        ax.errorbar(x + (k - 1) * width, mean, yerr=err, fmt='none', ecolor='#191919', lw=1, capsize=3)
    ax.set_xticks(x, summary.stratum)
    ax.set_xlabel('Distance from hidden pixel to nearest visible pixel')
    ax.set_ylabel('MAE in gap (AOD units)')
    ax.set_title(f'Validation (winter 2023-24): does CAMS help deep inside gaps?  Decision: {decision["decision"]}',
                 loc='left', fontsize=10, fontweight='bold')
    ax.grid(axis='y', color='#eeeeee')
    ax.legend(loc='upper left', frameon=False)
    fig.savefig(OUT / 'figures' / 'fig_cams_go_no_go.png', dpi=200, bbox_inches='tight')
    print('Saved figure and results.')


if __name__ == '__main__':
    main()
