"""Overview figure for the paper (paper/figures/fig_overview.pdf).

One real validation case walks through the whole idea with images, not text:
(a) truth + real cloud shape -> visible input (+ CAMS forecast) -> one U-Net -> two heads:
    fill-then-threshold and direct segmentation -> high-AOD maps scored against the truth;
(b) real Hanoi cloud windows at growing cover, how often each occurs, and test IoU per cover level.
Uses validation data and saved test results only (no re-scoring, the test set is not re-opened).
"""
from pathlib import Path
import importlib.util

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.colors import ListedColormap
from matplotlib.patches import FancyBboxPatch, Rectangle, FancyArrowPatch, Patch

HERE = Path(__file__).resolve().parent
OUT = HERE.parent / 'paper' / 'figures'
spec = importlib.util.spec_from_file_location('paperfig', HERE / '20_paper_figures.py')
pf = importlib.util.module_from_spec(spec); spec.loader.exec_module(pf)
r = pf.load('17_report_figures.py')
pf.paper_style()

BLUE, ORANGE, AQUA, YELLOW, PURPLE, GRAY, INK, INK2 = '#257de0', '#f47230', '#00b894', '#f2a600', '#6a4ce2', '#e7e7e7', '#191919', '#666666'
BROWN = '#8f5a1f'
STATUS = ListedColormap(['#ffffff', GRAY, BLUE, ORANGE, AQUA])
W, H = 7.0, 4.9


def img_ax(fig, x, y, w, title=None, color=INK):
    ax = fig.add_axes([x, y, w, w * W / H])
    ax.set_xticks([]); ax.set_yticks([])
    for sp in ax.spines.values():
        sp.set_visible(True); sp.set_color('#9c9c9c'); sp.set_linewidth(0.6)
    if title:
        ax.set_title(title, fontsize=7.5, color=color, pad=2.5, fontweight='normal', loc='center')
    return ax


def arrow(fig, p, q, color=INK2, lw=1.1, style='-|>', rad=0.0):
    fig.patches.append(FancyArrowPatch(p, q, transform=fig.transFigure, arrowstyle=style, mutation_scale=8,
                                       color=color, lw=lw, connectionstyle=f'arc3,rad={rad}', zorder=5))


def box(fig, x, y, w, h, color, alpha=0.10, lw=0.8):
    fig.patches.append(FancyBboxPatch((x, y), w, h, boxstyle='round,pad=0.004,rounding_size=0.012', transform=fig.transFigure,
                                      facecolor=color, alpha=alpha, edgecolor='none', zorder=0))
    fig.patches.append(FancyBboxPatch((x, y), w, h, boxstyle='round,pad=0.004,rounding_size=0.012', transform=fig.transFigure,
                                      facecolor='none', edgecolor=color, lw=lw, zorder=0))


def unet_icon(fig, x, y, w, h):
    """A U-Net drawn as feature blocks: encoder shrinks, decoder grows, skips across."""
    ax = fig.add_axes([x, y, w, h]); ax.set_xlim(0, 7); ax.set_ylim(0, 1); ax.axis('off')
    heights = [0.9, 0.62, 0.4, 0.24, 0.4, 0.62, 0.9]
    cols = ['#9dc8f7', '#6aabf1', '#338ced', '#1757ac', '#338ced', '#6aabf1', '#9dc8f7']
    for k, (hh, c) in enumerate(zip(heights, cols)):
        ax.add_patch(Rectangle((k + 0.18, 0.5 - hh / 2),
                               0.64, hh, facecolor=c, edgecolor=INK, lw=0.5))
    for a, b, hh in ((0, 6, 0.9), (1, 5, 0.62), (2, 4, 0.4)):
        yy = 0.5 + hh / 2 + 0.04
        ax.plot([a + 0.5, a + 0.5, b + 0.5, b + 0.5], [yy - 0.02, yy + 0.03, yy + 0.03, yy - 0.02], color=INK2, lw=0.6, ls=(0, (2, 1)))
    return ax


def main():
    v = dict(np.load(r.ROOT / 'data' / 'unet' / 'val_cases.npz'))
    cut = r.ev.FROZEN['tuned_cutoffs']
    import torch
    n = len(v['ref'])
    ds = r.ev.train.Samples(v['ref'], v['cams'], r.donors, np.arange(n), v['mask_id'], v['idw'], v['dist'], augment=False)
    X = torch.stack([ds[i][0] for i in range(n)])
    with torch.no_grad():
        RF = torch.cat([r.MODELS['fill'](X[k:k + 128].to(r.DEVICE)).cpu() for k in range(0, n, 128)]).numpy()
        LG = torch.cat([r.MODELS['segment'](X[k:k + 128].to(r.DEVICE)).cpu() for k in range(0, n, 128)]).numpy()

    def case_scores(i):
        ref, mask = v['ref'][i], r.donors[v['mask_id'][i]]
        gap = np.isfinite(ref) & mask
        fill = X[i, 2].numpy() + RF[i, 0] if RF.ndim == 4 else X[i, 2].numpy() + RF[i]
        prob = 1 / (1 + np.exp(-(LG[i, 0] if LG.ndim == 4 else LG[i])))
        return gap, fill, prob, r.status(ref, fill >= cut['U-Net fill'], gap)[1], r.status(ref, prob >= cut['U-Net segment'], gap)[1]

    # Example rule (fixed, not tuned on the message): a hole of 35-60% of the patch, 30-70% of hidden pixels high,
    # and fill ahead of segment by 0.02-0.06 IoU (the size of the validation effect); among those, the deepest hole.
    best, depth = None, -1
    for i in range(n):
        gap, _, _, i_f, i_s = case_scores(i)
        ref = v['ref'][i]; hi = (ref[gap] >= r.ev.THRESHOLD).mean() if gap.any() else 0
        d = (v['dist'][i][gap] > 8).mean() if gap.any() else 0
        if 0.35 < gap.mean() < 0.60 and 0.3 < hi < 0.7 and 0.02 <= i_f - i_s <= 0.06 and d > depth:
            best, depth = i, d
    CASE = best
    ref, cw, mask = v['ref'][CASE], v['cams'][CASE], r.donors[v['mask_id'][CASE]]
    gap, fillmap, prob, _, _ = case_scores(CASE)
    valid0 = np.isfinite(ref); visible = valid0 & ~mask
    out = {'U-Net fill': fillmap, 'U-Net segment': prob}
    print('example case', CASE, v['date'][CASE])
    valid = np.isfinite(ref)
    vmin, vmax = np.nanpercentile(ref, [2, 98])
    fill = np.where(visible, ref, out['U-Net fill'])
    s_fill, iou_fill = r.status(ref, out['U-Net fill'] >= cut['U-Net fill'], gap)
    s_seg, iou_seg = r.status(ref, out['U-Net segment'] >= cut['U-Net segment'], gap)
    truth_map = np.zeros(ref.shape); truth_map[gap] = 1; truth_map[gap & (ref >= r.ev.THRESHOLD)] = 2

    fig = plt.figure(figsize=(W, H))
    fig = plt.figure(figsize=(W, H))
    # ---------------- (a) benchmark pipeline ----------------
    fig.text(0.005, 0.985, '(a)  One case, step by step: hide part of a clear patch, then map the high-AOD area inside the hole',
             fontsize=8.5, fontweight='bold', va='top')
    s = 0.098                       # image width (figure fraction)
    hy = s * W / H                  # image height
    ym = 0.705                      # bottom of the input row
    a1 = img_ax(fig, 0.010, ym, s, 'True AOD\n(clear day)'); a1.imshow(ref, cmap=r.AOD, vmin=vmin, vmax=vmax)
    fig.text(0.010 + s + 0.0115, ym + hy / 2, '+', fontsize=13, ha='center', va='center', color=INK2)
    a2 = img_ax(fig, 0.131, ym, s, 'Real cloud shape\n(another day)'); a2.imshow(mask, cmap=ListedColormap(['#ffffff', '#9c9c9c']))
    arrow(fig, (0.131 + s + 0.004, ym + hy / 2), (0.252 - 0.004, ym + hy / 2))
    a3 = img_ax(fig, 0.252, ym, s, 'Input:\nvisible AOD'); a3.imshow(np.where(visible, ref, np.nan), cmap=r.AOD, vmin=vmin, vmax=vmax)
    cy = ym - hy - 0.075
    a4 = img_ax(fig, 0.252, cy, s, 'Extra input:\nCAMS forecast'); a4.imshow(cw, cmap=r.AOD)
    # U-Net
    ux, uy, uw, uh = 0.385, ym - 0.10, 0.105, 0.24
    arrow(fig, (0.252 + s + 0.004, ym + hy / 2), (ux - 0.002, uy + uh * 0.62))
    arrow(fig, (0.252 + s + 0.004, cy + hy / 2), (ux - 0.002, uy + uh * 0.38))
    unet_icon(fig, ux, uy, uw, uh)
    fig.text(ux + uw / 2, uy - 0.008, 'one shared U-Net\n(same inputs,\ndata and budget)', fontsize=6.8, ha='center', va='top', color=INK2)
    # two heads
    bx = 0.530
    top_y, bot_y = ym + 0.055, cy - 0.010
    box(fig, bx - 0.012, top_y - 0.012, 0.345, hy + 0.062, YELLOW)
    box(fig, bx - 0.012, bot_y - 0.012, 0.345, hy + 0.062, PURPLE)
    fig.text(bx - 0.004, top_y + hy + 0.046, 'Fill then threshold  (better on test)', fontsize=7.8, fontweight='bold', color='#9a6b00', va='top')
    fig.text(bx - 0.004, bot_y + hy + 0.046, 'Direct segmentation', fontsize=7.8, fontweight='bold', color=PURPLE, va='top')
    arrow(fig, (ux + uw + 0.002, uy + uh * 0.62), (bx - 0.004, top_y + hy / 2), rad=-0.12)
    arrow(fig, (ux + uw + 0.002, uy + uh * 0.38), (bx - 0.004, bot_y + hy / 2), rad=0.12)
    b1 = img_ax(fig, bx, top_y, s, 'Predicted AOD'); b1.imshow(np.where(valid, fill, np.nan), cmap=r.AOD, vmin=vmin, vmax=vmax)
    b1.contour(mask, [0.5], colors=[ORANGE], linewidths=0.4)
    b2 = img_ax(fig, bx, bot_y, s, 'Predicted P(high)'); b2.imshow(np.where(gap, out['U-Net segment'], np.nan), cmap='Purples', vmin=0, vmax=1)
    cx = bx + s + 0.125
    for yy, lab in ((top_y, 'AOD ≥ 0.452'), (bot_y, 'P(high) ≥ 0.34')):
        arrow(fig, (bx + s + 0.006, yy + hy / 2), (cx - 0.006, yy + hy / 2))
        fig.text((bx + s + cx) / 2, yy + hy / 2 + 0.014, lab, fontsize=6.6, ha='center', color=INK2)
    c1 = img_ax(fig, cx, top_y, s, f'High map, IoU {iou_fill:.2f}'); c1.imshow(s_fill, cmap=STATUS, vmin=0, vmax=4)
    c2 = img_ax(fig, cx, bot_y, s, f'High map, IoU {iou_seg:.2f}'); c2.imshow(s_seg, cmap=STATUS, vmin=0, vmax=4)
    # truth on the right
    tx, ty = 0.895, (top_y + bot_y) / 2 + 0.01
    d1 = img_ax(fig, tx, ty, s, 'True high area'); d1.imshow(truth_map, cmap=ListedColormap(['#ffffff', GRAY, BLUE]), vmin=0, vmax=2)
    arrow(fig, (tx - 0.004, ty + hy * 0.75), (cx + s + 0.006, top_y + hy / 2), color='#9c9c9c', style='<|-|>', rad=0.15)
    arrow(fig, (tx - 0.004, ty + hy * 0.25), (cx + s + 0.006, bot_y + hy / 2), color='#9c9c9c', style='<|-|>', rad=-0.15)
    fig.legend(handles=[Patch(color=BLUE, label='correct high'), Patch(color=ORANGE, label='false high'),
                        Patch(color=AQUA, label='missed high'), Patch(color=GRAY, label='correct low')],
               loc='upper left', bbox_to_anchor=(0.888, ty - 0.012), ncol=1, fontsize=6.6, frameon=False, handlelength=1, labelspacing=0.3)
    fig.text(0.005, 0.432, 'Test winter (28 days): fill-then-threshold beats direct segmentation, IoU 0.734 vs 0.728 '
             '(paired difference −0.006 [−0.010, −0.003]).', fontsize=7, color=INK2, va='bottom')
    fig.add_artist(plt.Line2D([0.005, 0.995], [0.418, 0.418], transform=fig.transFigure, color='#cccccc', lw=0.6))
    # ---------------- (b) real clouds ----------------
    fig.text(0.005, 0.402, '(b)  Real clouds over Hanoi: the benchmark range is rare, and skill fades as cover grows',
             fontsize=8.5, fontweight='bold', va='top')
    occ = pd.read_csv(HERE / 'results' / 'scenario_test_occurrence.csv').set_index('cloud_share').share
    levels = [((0.2, 0.65), '20–65%', occ['20–65% (main benchmark)']), ((0.65, 0.9), '65–90%', occ['65–90%']),
              ((0.9, 0.99), '90–99%', occ['90–99%']), ((0.99, 1.01), '100%', occ['≥ 99%'])]
    vf = np.where(r.VAL)[0]
    rng = np.random.default_rng(1)
    sw = 0.083
    for k, ((lo, hi), lab, share) in enumerate(levels):
        while True:
            f, rr, cc = rng.choice(vf), rng.integers(0, 4) * 32, rng.integers(0, 4) * 32
            cwin = r.cloud[f, rr:rr + 64, cc:cc + 64]; vwin = np.isfinite(r.aod[f, rr:rr + 64, cc:cc + 64])
            if (cwin | vwin).mean() > 0.5 and lo <= cwin.sum() / (cwin | vwin).sum() < hi:
                break
        x0 = 0.012 + k * (sw + 0.022)
        a = img_ax(fig, x0, 0.165, sw, f'{lab} cloud')
        a.imshow(np.where(cwin, 1, np.where(vwin, 2, 0)), cmap=ListedColormap(['#ffffff', '#9c9c9c', '#6aabf1']), vmin=0, vmax=2)
        bar = fig.add_axes([x0, 0.085, sw, 0.05]); bar.set_xlim(0, 1); bar.axis('off')
        bar.barh(0, 1, color='#eeeeee', height=0.8); bar.barh(0, share, color=INK if lab == '100%' else '#6aabf1', height=0.8)
        fig.text(x0 + sw / 2, 0.052, f'{share:.0%} of windows', fontsize=6.8, ha='center', fontweight='bold' if lab == '100%' else 'normal')
    fig.text(0.012, 0.012, 'Example real windows: gray = cloud, blue = visible AOD. Shares are from the test winter.', fontsize=6.2, color=INK2)
    # IoU vs cover (test)
    res = pd.read_csv(HERE / 'results' / 'scenario_test_results.csv').query("stratum == 'All'")
    full = pd.read_csv(HERE / 'results' / 'scenario_test_full_cloud.csv').set_index('method')
    scen = ['Real 20–65%', 'Heavy 65–90%', 'Very heavy 90–99%']
    ax = fig.add_axes([0.505, 0.085, 0.30, 0.265])
    for m, c, mk in (('IDW', ORANGE, 'o'), ('U-Net fill', YELLOW, 's'), ('U-Net segment', PURPLE, '^'), ('U-Net fill (CAMS base)', BROWN, 'D')):
        t = res[res.method == m].set_index('scenario').reindex(scen)
        ax.plot([0, 1, 2], t.iou_tuned, marker=mk, ms=3.5, lw=1.3, color=c, label=m)
    ax.plot([3], [full.loc['CAMS raw', 'iou_tuned']], marker='*', ms=7, color=BLUE, ls='none', label='CAMS raw (only option)')
    ax.axhline(0.49, color=INK2, ls=(0, (3, 2)), lw=0.9)
    ax.text(0.02, 0.475, '“everything is high” map', fontsize=6.3, color=INK2, va='top')
    ax.set_xticks(range(4), ['20–65%', '65–90%', '90–99%', '100%'], fontsize=7)
    ax.set_xlim(-0.3, 3.3); ax.set_ylim(0.40, 0.73); ax.tick_params(labelsize=6.8)
    ax.set_ylabel('IoU (test)', fontsize=7.2); ax.set_xlabel('real cloud cover of the patch', fontsize=7.2)
    ax.grid(axis='y', alpha=0.25)
    ax.legend(loc='upper left', bbox_to_anchor=(1.02, 1.02), fontsize=6.5, frameon=False, handlelength=1.5)
    fig.savefig(OUT / 'fig_overview.pdf')
    print('saved fig_overview', round(iou_fill, 3), round(iou_seg, 3))


if __name__ == '__main__':
    main()
