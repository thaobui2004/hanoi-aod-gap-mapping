"""Extra figures for the Stage 2 report (validation data only; the test set is not touched).

  fig_training_curves.png     training/validation loss per epoch for both U-Nets
  fig_cams_vs_maiac.png       one clear Hanoi pass: MAIAC vs CAMS on the same 1 km grid
  fig_val_example_unet.png    one validation case: input, truth and every method's output
"""
from pathlib import Path
import json, importlib.util

import numpy as np
import pandas as pd
import torch
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap, ListedColormap
from matplotlib.patches import Patch

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
spec = importlib.util.spec_from_file_location('train', HERE / '05_train_unet.py')
train = importlib.util.module_from_spec(spec); spec.loader.exec_module(train)
FROZEN = json.loads((HERE / 'frozen_config.json').read_text())
T = FROZEN['threshold']
BLUE, ORANGE, AQUA, YELLOW, INK2 = '#257de0', '#f47230', '#00b894', '#f2a600', '#666666'
AOD_CMAP = LinearSegmentedColormap.from_list(
    'aod', ['#cce3fd', '#9dc8f7', '#6aabf1', '#338ced', '#2370cd', '#1757ac', '#0e3d7e'])
AOD_CMAP.set_bad('#e7e7e7')
plt.rcParams.update({'font.size': 9, 'axes.spines.top': False, 'axes.spines.right': False})
FIG = HERE / 'figures'


def training_curves():
    fig, axes = plt.subplots(1, 2, figsize=(9, 3))
    for ax, task, title, ylabel in ((axes[0], 'fill', 'U-Net fill', 'L1 loss (AOD error)'),
                                    (axes[1], 'segment', 'U-Net segment', 'Weighted BCE loss')):
        h = pd.read_csv(HERE / 'results' / f'unet_{task}_history.csv')
        ax.plot(h.epoch, h.train_loss, color=BLUE, marker='o', ms=4, label='Training')
        ax.plot(h.epoch, h.val_loss, color=ORANGE, marker='o', ms=4, label='Validation')
        best = h.loc[h.val_loss.idxmin()]
        ax.plot(best.epoch, best.val_loss, 'o', ms=11, mfc='none', mec='#191919')
        ax.annotate(f'kept: epoch {int(best.epoch)}', (best.epoch, best.val_loss), xytext=(-8, -18),
                    textcoords='offset points', ha='right', fontsize=8)
        ax.set_xticks(range(0, 21, 5))
        if task == 'fill':
            ax.axhline(0.0294, color=INK2, ls='--', lw=1)
            ax.text(8, 0.0299, 'IDW on validation (0.0294)', fontsize=8, color=INK2)
        ax.set_title(title, loc='left', fontweight='bold'); ax.set_xlabel('Epoch'); ax.set_ylabel(ylabel)
        ax.grid(color='#eeeeee'); ax.legend(frameon=False)
    fig.tight_layout(); fig.savefig(FIG / 'fig_training_curves.png', dpi=200, bbox_inches='tight')


def cams_vs_maiac():
    frames = pd.read_csv(ROOT / 'data' / 'Hanoi_AOD' / 'frames.csv')
    with np.load(ROOT / 'data' / 'Hanoi_AOD' / 'hanoi.npz') as d:
        aod = d['aod']
    with np.load(ROOT / 'data' / 'CAMS' / 'cams_hanoi.npz') as d:
        cams = d['cams']
    w1 = (pd.to_datetime(frames.utc).dt.tz_localize(None) < '2024-07-01').values
    frac = np.isfinite(aod).mean((1, 2)) * w1
    f = int(frac.argmax())
    vmax = np.nanpercentile(aod[f], 99)
    fig, axes = plt.subplots(1, 2, figsize=(7.5, 3.6), layout='constrained')
    for ax, img, title in ((axes[0], aod[f], 'MAIAC satellite AOD (1 km, holes = no data)'),
                           (axes[1], cams[f], 'CAMS forecast AOD (≈44 km, mapped to 1 km)')):
        im = ax.imshow(img, cmap=AOD_CMAP, vmin=0, vmax=vmax)
        ax.set_title(title, fontsize=9); ax.set_xticks([]); ax.set_yticks([])
        ax.plot(100, 100, '+', color=ORANGE, ms=10, mew=2)
    fig.colorbar(im, ax=list(axes), orientation='horizontal', shrink=0.6, label='AOD 550 nm')
    fig.suptitle(f'Same pass, same grid: {frames.utc[f][:16]} UTC (winter 2023-24)', x=0.01, ha='left', color=INK2)
    fig.savefig(FIG / 'fig_cams_vs_maiac.png', dpi=200, bbox_inches='tight')


def example_case():
    with np.load(ROOT / 'data' / 'Hanoi_AOD' / 'outside.npz') as d:
        masks = d['mask']
    with np.load(ROOT / 'data' / 'unet' / 'val_cases.npz') as d:
        v = {k: d[k] for k in d.files}
    n = len(v['ref'])
    # Pick a case whose gap holds both high and low pixels and reaches > 16 km from visible pixels.
    best, score = 0, -1
    for i in range(n):
        ref = v['ref'][i]; gap = np.isfinite(ref) & masks[v['mask_id'][i]]
        high = (ref[gap] >= T).mean()
        s = min(high, 1 - high) + 0.02 * (v['dist'][i][gap] > 16).mean() * 10
        if 0.15 < high < 0.85 and s > score:
            best, score = i, s
    ds = train.Samples(v['ref'], v['cams'], masks, np.arange(n), v['mask_id'], v['idw'], v['dist'], augment=False)
    x, _ = ds[best]
    device = 'mps' if torch.backends.mps.is_available() else 'cpu'
    out = {}
    for task in ('fill', 'segment'):
        m = train.UNet(base=train.CONFIG['base']).to(device)
        ckpt = HERE / 'checkpoints' / 'unet_fill.pt' if task == 'fill' else HERE / FROZEN['segment_checkpoint']  # frozen models
        m.load_state_dict(torch.load(ckpt, map_location=device)); m.eval()
        with torch.no_grad():
            out[task] = m(x[None].to(device))[0].cpu().numpy()
    ref = v['ref'][best]; mask = masks[v['mask_id'][best]]
    valid = np.isfinite(ref); visible, gap = valid & ~mask, valid & mask
    idw, camsoff = x[2].numpy(), x[3].numpy()
    fill = np.where(visible, ref, idw + out['fill'])   # visible pixels keep their real values
    prob = 1 / (1 + np.exp(-out['segment']))
    cut = FROZEN['tuned_cutoffs']
    show = lambda img: np.where(valid, img, np.nan)
    vmin, vmax = np.nanpercentile(ref, [2, 98])
    fig, axes = plt.subplots(2, 4, figsize=(10.5, 5.6), layout='constrained')
    top = [('Truth (hidden from methods)', ref), ('Input: what is visible', np.where(visible, ref, np.nan)),
           ('IDW fill', show(idw)), ('U-Net fill', show(fill))]
    for ax, (title, img) in zip(axes[0], top):
        im = ax.imshow(img, cmap=AOD_CMAP, vmin=vmin, vmax=vmax)
        ax.contour(mask, [0.5], colors=[ORANGE], linewidths=0.8); ax.set_title(title)
    fig.colorbar(im, ax=list(axes[0]), shrink=0.8, label='AOD')
    status_cmap = ListedColormap(['#ffffff', '#e7e7e7', BLUE, ORANGE, AQUA])
    truth = gap & (ref >= T)
    maps = [('CAMS + offset', camsoff >= cut['CAMS + offset']), ('IDW', idw >= cut['IDW']),
            ('U-Net fill', fill >= cut['U-Net fill']), ('U-Net segment', prob >= cut['U-Net segment'])]
    for ax, (title, pred) in zip(axes[1], maps):
        pred = pred & gap
        status = np.where(gap, 1, 0).astype(float)
        status[truth & pred], status[~truth & pred], status[truth & ~pred] = 2, 3, 4
        tp, fp, fn = (status == 2).sum(), (status == 3).sum(), (status == 4).sum()
        ax.imshow(status, cmap=status_cmap, vmin=0, vmax=4)
        ax.set_title(f'{title}\nIoU {tp / max(tp + fp + fn, 1):.2f}')
    for ax in axes.ravel():
        ax.set_xticks([]); ax.set_yticks([])
    fig.legend(handles=[Patch(color=BLUE, label='Correct high'), Patch(color=ORANGE, label='False high'),
                        Patch(color=AQUA, label='Missed high'), Patch(color='#e7e7e7', label='Correct low')],
               loc='lower center', ncol=4, bbox_to_anchor=(0.45, -0.05), frameon=False)
    fig.suptitle(f'Validation example: {v["date"][best]}, gap = orange outline. Bottom row: high-AOD map inside the gap',
                 x=0.01, ha='left', color=INK2)
    fig.savefig(FIG / 'fig_val_example_unet.png', dpi=200, bbox_inches='tight')
    print('example case', best, v['date'][best])


if __name__ == '__main__':
    training_curves(); cams_vs_maiac(); example_case()
    print('saved 3 figures')
