"""Evaluate every method on the VALIDATION set (winter 2023-24) and freeze the settings.

Methods: IDW, CAMS + offset, CAMS-anchored IDW, U-Net fill (then threshold), U-Net segment.
Scores (hidden valid pixels only, pooled within each date, dates averaged, 95% bootstrap CI):
  MAE (fill methods), IoU for AOD >= threshold, by distance stratum and overall,
  per-date paired differences against IDW, and a tolerance-band IoU that ignores
  pixels whose true AOD is within +/- 0.05 of the threshold.
Cut-offs are tuned here (validation) and written to frozen_config.json for the test run.
Validation IoU with tuned cut-offs is in-sample, so it is optimistic; the test set decides.
Order: run this first, then 08_segment_fairness.py, which picks the final segment variant and
updates frozen_config.json (segment checkpoint and cut-off), then 15_freeze_heavy.py. Re-running this alone resets both.
"""
from pathlib import Path
import hashlib, json, importlib.util

import numpy as np
import pandas as pd
import torch
import matplotlib.pyplot as plt

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
spec = importlib.util.spec_from_file_location('train', HERE / '05_train_unet.py')
train = importlib.util.module_from_spec(spec); spec.loader.exec_module(train)

THRESHOLD, BAND, SEED = train.THRESHOLD, 0.05, 42
STRATA = [(0, 4, '0–4 km'), (4, 16, '4–16 km'), (16, 999, '> 16 km')]
FILL = ['IDW', 'CAMS + offset', 'CAMS-anchored IDW', 'U-Net fill']
ALL = FILL + ['U-Net segment']
COLORS = {'IDW': '#f47230', 'CAMS + offset': '#257de0', 'CAMS-anchored IDW': '#00b894',
          'U-Net fill': '#f2a600', 'U-Net segment': '#6a4ce2'}


def predictions(device):
    with np.load(ROOT / 'data' / 'Hanoi_AOD' / 'outside.npz') as d:
        masks = d['mask']
    with np.load(ROOT / 'data' / 'unet' / 'val_cases.npz') as d:
        v = {k: d[k] for k in d.files}
    n = len(v['ref'])
    ds = train.Samples(v['ref'], v['cams'], masks, np.arange(n), v['mask_id'], v['idw'], v['dist'], augment=False)
    models = {}
    for task in ('fill', 'segment'):
        m = train.UNet(base=train.CONFIG['base']).to(device)
        m.load_state_dict(torch.load(HERE / 'checkpoints' / f'unet_{task}.pt', map_location=device))
        models[task] = m.eval()
    rows = []
    with torch.no_grad():
        for i in range(n):
            x, y = ds[i]
            xb = x[None].to(device)
            fill = (x[2] + models['fill'](xb)[0].cpu()).numpy()
            prob = torch.sigmoid(models['segment'](xb)[0]).cpu().numpy()
            ref, cams = np.nan_to_num(v['ref'][i]), v['cams'][i]
            valid = np.isfinite(v['ref'][i]); mask = masks[v['mask_id'][i]]
            visible, gap = valid & ~mask, valid & mask
            resid_idw = train_resid_idw(ref - cams, visible, gap)
            offset = (ref[visible] - cams[visible]).mean()
            rows.append(pd.DataFrame({
                'date': v['date'][i], 'dist': v['dist'][i][gap], 'truth': ref[gap],
                'IDW': x[2].numpy()[gap], 'CAMS + offset': cams[gap] + offset,
                'CAMS-anchored IDW': cams[gap] + resid_idw, 'U-Net fill': fill[gap], 'U-Net segment': prob[gap]}))
    return pd.concat(rows, ignore_index=True)


def train_resid_idw(values, visible, gap):
    from scipy.spatial import cKDTree
    dist, idx = cKDTree(np.argwhere(visible)).query(np.argwhere(gap), k=8)
    w = 1.0 / dist ** 2
    return (w * values[visible][idx]).sum(1) / w.sum(1)


def iou(truth, pred):
    union = (truth | pred).sum()
    return (truth & pred).sum() / union if union else np.nan


def main():
    device = 'cuda' if torch.cuda.is_available() else 'mps' if torch.backends.mps.is_available() else 'cpu'
    px = predictions(device)
    px['stratum'] = pd.cut(px.dist, [0, 4, 16, 999], labels=[s[2] for s in STRATA], right=False)
    truth_high = px.truth >= THRESHOLD
    print(f'{px.date.nunique()} dates, {len(px):,} hidden pixels, high share {truth_high.mean():.3f}')

    # Tune cut-offs on validation (pooled IoU); the truth always uses the fixed threshold.
    def best_cut(scores, grid):
        vals = [iou(truth_high.values, (scores >= g).values) for g in grid]
        return float(grid[int(np.nanargmax(vals))])
    cut = {m: best_cut(px[m], np.round(np.arange(THRESHOLD - 0.15, THRESHOLD + 0.151, 0.01), 3)) for m in FILL}
    cut['U-Net segment'] = best_cut(px['U-Net segment'], np.round(np.arange(0.05, 0.96, 0.01), 2))
    fixed = {m: THRESHOLD for m in FILL} | {'U-Net segment': 0.5}
    print('tuned cut-offs:', cut)

    rng = np.random.default_rng(SEED)
    def boot(a):
        a = np.asarray(a, float); a = a[np.isfinite(a)]
        if not len(a):
            return np.nan, np.nan, np.nan
        b = [a[rng.integers(len(a), size=len(a))].mean() for _ in range(2000)]
        return a.mean(), np.percentile(b, 2.5), np.percentile(b, 97.5)

    per_date = []
    for level, sub in [('All', px)] + [(s, g) for s, g in px.groupby('stratum', observed=True)]:
        for date, g in sub.groupby('date'):
            th = (g.truth >= THRESHOLD).values
            band = (g.truth - THRESHOLD).abs().values >= BAND
            rec = dict(stratum=level, date=date, n=len(g))
            for m in ALL:
                if m in FILL:
                    rec[f'mae|{m}'] = np.abs(g[m] - g.truth).mean()
                rec[f'iou_fixed|{m}'] = iou(th, (g[m] >= fixed[m]).values)
                rec[f'iou_tuned|{m}'] = iou(th, (g[m] >= cut[m]).values)
                rec[f'iou_band|{m}'] = iou(th[band], (g[m] >= cut[m]).values[band])
            per_date.append(rec)
    per_date = pd.DataFrame(per_date)
    (HERE / 'results').mkdir(exist_ok=True)
    per_date.to_csv(HERE / 'results' / 'val_per_date.csv', index=False)

    rows = []
    for level, g in per_date.groupby('stratum', sort=False):
        for m in ALL:
            rec = dict(stratum=level, method=m, dates=len(g), pixels=int(g.n.sum()))
            for metric in ('mae', 'iou_fixed', 'iou_tuned', 'iou_band'):
                col = f'{metric}|{m}'
                if col not in g:
                    continue
                rec[metric], rec[f'{metric}_lo'], rec[f'{metric}_hi'] = boot(g[col])
                if m != 'IDW':
                    rec[f'{metric}_diff_vs_IDW'], rec[f'{metric}_diff_lo'], rec[f'{metric}_diff_hi'] = boot(
                        g[col] - g[f'{metric}|IDW'])
            rows.append(rec)
    table = pd.DataFrame(rows)
    table.round(4).to_csv(HERE / 'results' / 'val_results.csv', index=False)
    show = ['stratum', 'method', 'mae', 'mae_diff_vs_IDW', 'mae_diff_lo', 'mae_diff_hi', 'iou_tuned',
            'iou_tuned_diff_vs_IDW', 'iou_tuned_diff_lo', 'iou_tuned_diff_hi', 'iou_band']
    print(table[show].round(4).to_string(index=False))

    # Main research question: direct segmentation vs fill-then-threshold (paired by date).
    head = []
    for level, g in per_date.groupby('stratum', sort=False):
        for metric in ('iou_tuned', 'iou_fixed', 'iou_band'):
            mean, lo, hi = boot(g[f'{metric}|U-Net segment'] - g[f'{metric}|U-Net fill'])
            head.append(dict(stratum=level, metric=metric, segment_minus_fill=mean, lo=lo, hi=hi,
                             verdict='segment better' if lo > 0 else 'fill better' if hi < 0 else 'tie'))
    head = pd.DataFrame(head)
    head.round(4).to_csv(HERE / 'results' / 'val_segment_vs_fill.csv', index=False)
    print('\nU-Net segment minus U-Net fill (per-date paired, 95% CI):')
    print(head.round(4).to_string(index=False))

    # Freeze everything the test run needs.
    sha = {t: hashlib.sha256((HERE / 'checkpoints' / f'unet_{t}.pt').read_bytes()).hexdigest()[:16]
           for t in ('fill', 'segment')}
    frozen = dict(threshold=THRESHOLD, tolerance_band=BAND, tuned_cutoffs=cut, fixed_cutoffs=fixed,
                  checkpoint_sha256_16=sha, unet_config=train.CONFIG, noise_floor=0.077,
                  strata_km=[s[:2] for s in STRATA], note='Frozen on validation. Do not change before the test run.')
    (HERE / 'frozen_config.json').write_text(json.dumps(frozen, indent=2))

    # Figure: MAE and tuned IoU by stratum.
    plt.rcParams.update({'font.size': 9, 'axes.spines.top': False, 'axes.spines.right': False})
    fig, axes = plt.subplots(1, 2, figsize=(10, 3.4))
    strata = [s[2] for s in STRATA]
    for ax, metric, methods, label in ((axes[0], 'mae', FILL, 'MAE in gap (lower is better)'),
                                       (axes[1], 'iou_tuned', ALL, 'IoU, tuned cut-off (higher is better)')):
        w = 0.8 / len(methods)
        for k, m in enumerate(methods):
            t = table[(table.method == m) & table.stratum.isin(strata)].set_index('stratum').loc[strata]
            xs = np.arange(len(strata)) + (k - (len(methods) - 1) / 2) * w
            ax.bar(xs, t[metric], w * 0.92, color=COLORS[m], label=m)
            ax.errorbar(xs, t[metric], yerr=[t[metric] - t[f'{metric}_lo'], t[f'{metric}_hi'] - t[metric]],
                        fmt='none', ecolor='#191919', lw=0.8, capsize=2)
        ax.set_xticks(range(len(strata)), strata); ax.set_ylabel(label)
        ax.set_xlabel('Distance to nearest visible pixel'); ax.grid(axis='y', color='#eeeeee')
    axes[1].legend(loc='upper left', bbox_to_anchor=(1, 1), frameon=False)
    fig.suptitle('Validation (winter 2023-24, Hanoi box): all methods by distance into the gap',
                 x=0.01, ha='left', fontweight='bold')
    fig.tight_layout()
    (HERE / 'figures').mkdir(exist_ok=True)
    fig.savefig(HERE / 'figures' / 'fig_val_methods_by_distance.png', dpi=200, bbox_inches='tight')
    print('Saved results, figure and frozen_config.json')


if __name__ == '__main__':
    main()
