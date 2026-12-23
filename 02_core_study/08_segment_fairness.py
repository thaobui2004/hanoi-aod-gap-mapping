"""Fairness check for the direct-segmentation U-Net (VALIDATION only; the test set is not touched).

Question: was U-Net segment worse than U-Net fill only because of one untuned choice
(positive weight 10 in the BCE loss)? Three segment variants, same architecture/data/epochs:
  pw10  original: weighted BCE, positive weight 10     checkpoints/unet_segment.pt
  pw1   plain BCE, positive weight 1                   checkpoints/unet_segment_pw1.pt
  dice  BCE (weight 1) + soft Dice loss                checkpoints/unet_segment_dice.pt
Each variant gets its own probability cut-off tuned on validation, exactly like the fill model.
The variant with the highest validation IoU (tuned, all distances) becomes the frozen segment model.
Choosing the best of three on validation favours segmentation, so if fill still wins, the
conclusion is conservative.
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
VARIANTS = {'Segment pw10 (original)': 'unet_segment', 'Segment pw1': 'unet_segment_pw1',
            'Segment Dice+BCE': 'unet_segment_dice'}
METHODS = ['U-Net fill'] + list(VARIANTS)
COLORS = {'U-Net fill': '#f2a600', 'Segment pw10 (original)': '#6a4ce2', 'Segment pw1': '#257de0',
          'Segment Dice+BCE': '#00b894'}
STRATA = ['0–4 km', '4–16 km', '> 16 km']


def iou(truth, pred):
    union = (truth | pred).sum()
    return (truth & pred).sum() / union if union else np.nan


def predictions(device):
    with np.load(ROOT / 'data' / 'Hanoi_AOD' / 'outside.npz') as d:
        masks = d['mask']
    with np.load(ROOT / 'data' / 'unet' / 'val_cases.npz') as d:
        v = {k: d[k] for k in d.files}
    n = len(v['ref'])
    ds = train.Samples(v['ref'], v['cams'], masks, np.arange(n), v['mask_id'], v['idw'], v['dist'], augment=False)
    models = {}
    for name, ckpt in {'U-Net fill': 'unet_fill', **VARIANTS}.items():
        m = train.UNet(base=train.CONFIG['base']).to(device)
        m.load_state_dict(torch.load(HERE / 'checkpoints' / f'{ckpt}.pt', map_location=device))
        models[name] = m.eval()
    rows = []
    with torch.no_grad():
        for i in range(n):
            x, _ = ds[i]
            xb = x[None].to(device)
            valid = np.isfinite(v['ref'][i]); gap = valid & masks[v['mask_id'][i]]
            rec = {'date': v['date'][i], 'dist': v['dist'][i][gap], 'truth': v['ref'][i][gap],
                   'U-Net fill': (x[2] + models['U-Net fill'](xb)[0].cpu()).numpy()[gap]}
            for name in VARIANTS:
                rec[name] = torch.sigmoid(models[name](xb)[0]).cpu().numpy()[gap]
            rows.append(pd.DataFrame(rec))
    return pd.concat(rows, ignore_index=True)


def main():
    device = 'cuda' if torch.cuda.is_available() else 'mps' if torch.backends.mps.is_available() else 'cpu'
    px = predictions(device)
    px['stratum'] = pd.cut(px.dist, [0, 4, 16, 999], labels=STRATA, right=False)
    truth_high = (px.truth >= THRESHOLD).values

    def best_cut(scores, grid):
        vals = [iou(truth_high, (scores >= g).values) for g in grid]
        return float(grid[int(np.nanargmax(vals))])
    cut = {'U-Net fill': best_cut(px['U-Net fill'], np.round(np.arange(THRESHOLD - 0.15, THRESHOLD + 0.151, 0.01), 3))}
    for name in VARIANTS:
        cut[name] = best_cut(px[name], np.round(np.arange(0.05, 0.96, 0.01), 2))
    fixed = {'U-Net fill': THRESHOLD} | {name: 0.5 for name in VARIANTS}
    print('tuned cut-offs:', cut)

    per_date = []
    for level, sub in [('All', px)] + [(s, g) for s, g in px.groupby('stratum', observed=True)]:
        for date, g in sub.groupby('date'):
            th = (g.truth >= THRESHOLD).values
            band = (g.truth - THRESHOLD).abs().values >= BAND
            rec = dict(stratum=level, date=date)
            for m in METHODS:
                pred = (g[m] >= cut[m]).values
                rec[f'iou_tuned|{m}'] = iou(th, pred)
                rec[f'iou_fixed|{m}'] = iou(th, (g[m] >= fixed[m]).values)
                rec[f'iou_band|{m}'] = iou(th[band], pred[band])
                tp, fp, fn = (th & pred).sum(), (~th & pred).sum(), (th & ~pred).sum()
                rec[f'precision|{m}'] = tp / (tp + fp) if tp + fp else np.nan
                rec[f'recall|{m}'] = tp / (tp + fn) if tp + fn else np.nan
            per_date.append(rec)
    per_date = pd.DataFrame(per_date)

    rng = np.random.default_rng(SEED)
    def boot(a):
        a = np.asarray(a, float); a = a[np.isfinite(a)]
        b = [a[rng.integers(len(a), size=len(a))].mean() for _ in range(2000)]
        return a.mean(), np.percentile(b, 2.5), np.percentile(b, 97.5)

    rows, diffs = [], []
    for level, g in per_date.groupby('stratum', sort=False):
        for m in METHODS:
            rec = dict(stratum=level, method=m, cutoff=cut[m])
            for metric in ('iou_tuned', 'iou_fixed', 'iou_band', 'precision', 'recall'):
                rec[metric], rec[f'{metric}_lo'], rec[f'{metric}_hi'] = boot(g[f'{metric}|{m}'])
            rows.append(rec)
            if m == 'U-Net fill':
                continue
            for metric in ('iou_tuned', 'iou_band'):
                mean, lo, hi = boot(g[f'{metric}|{m}'] - g[f'{metric}|U-Net fill'])
                diffs.append(dict(stratum=level, variant=m, metric=metric, segment_minus_fill=mean, lo=lo, hi=hi,
                                  verdict='segment better' if lo > 0 else 'fill better' if hi < 0 else 'tie'))
    table, diffs = pd.DataFrame(rows), pd.DataFrame(diffs)
    table.round(4).to_csv(HERE / 'results' / 'val_segment_fairness.csv', index=False)
    diffs.round(4).to_csv(HERE / 'results' / 'val_segment_fairness_vs_fill.csv', index=False)
    print(table[['stratum', 'method', 'cutoff', 'iou_tuned', 'iou_band', 'precision', 'recall']].round(3).to_string(index=False))
    print('\nSegment variant minus U-Net fill (per-date paired, 95% CI):')
    print(diffs.round(4).to_string(index=False))

    # Pick the best segment variant on validation and freeze it.
    allrows = table[(table.stratum == 'All') & table.method.isin(VARIANTS)]
    winner = allrows.sort_values('iou_tuned', ascending=False).method.iloc[0]
    print('best segment variant on validation:', winner)
    frozen = json.loads((HERE / 'frozen_config.json').read_text())
    ckpt = VARIANTS[winner]
    frozen['tuned_cutoffs']['U-Net segment'] = cut[winner]
    frozen['segment_checkpoint'] = f'checkpoints/{ckpt}.pt'
    frozen['segment_variant'] = winner
    frozen['checkpoint_sha256_16']['segment'] = hashlib.sha256((HERE / 'checkpoints' / f'{ckpt}.pt').read_bytes()).hexdigest()[:16]
    frozen['segment_fairness_check'] = ('3 segment variants (pos_weight 10, pos_weight 1, Dice+BCE) compared on validation; '
                                        'best by tuned IoU kept. See results/val_segment_fairness*.csv')
    (HERE / 'frozen_config.json').write_text(json.dumps(frozen, indent=2))

    # Figure: tuned IoU by distance, fill vs the three segment variants.
    plt.rcParams.update({'font.size': 9, 'axes.spines.top': False, 'axes.spines.right': False})
    fig, ax = plt.subplots(figsize=(8.5, 3.4))
    levels = ['All'] + STRATA
    w = 0.8 / len(METHODS)
    for k, m in enumerate(METHODS):
        t = table[table.method == m].set_index('stratum').loc[levels]
        xs = np.arange(len(levels)) + (k - (len(METHODS) - 1) / 2) * w
        ax.bar(xs, t.iou_tuned, w * 0.92, color=COLORS[m], label=m)
        ax.errorbar(xs, t.iou_tuned, yerr=[t.iou_tuned - t.iou_tuned_lo, t.iou_tuned_hi - t.iou_tuned],
                    fmt='none', ecolor='#191919', lw=0.8, capsize=2)
    ax.set_xticks(range(len(levels)), ['All distances'] + STRATA)
    ax.set_ylabel('IoU, tuned cut-off (higher is better)'); ax.set_xlabel('Distance to nearest visible pixel')
    ax.grid(axis='y', color='#eeeeee'); ax.legend(loc='upper left', bbox_to_anchor=(1, 1), frameon=False)
    ax.set_title('Validation: fill-then-threshold vs three versions of direct segmentation',
                 loc='left', fontweight='bold')
    fig.tight_layout()
    fig.savefig(HERE / 'figures' / 'fig_segment_fairness.png', dpi=200, bbox_inches='tight')
    print('saved results, figure and updated frozen_config.json')


if __name__ == '__main__':
    main()
