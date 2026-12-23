"""Figures from the one-time test run (19 Dec). Reads saved results only; nothing is re-scored.

t1 real-cloud scenarios on test (y-axis fitted to the hazier test winter)
t2 key paired differences: validation vs test side by side
t3 test IoU by distance, main methods
t4 PM2.5 on test: clear-sky gate and per-method correlation under real cloud
"""
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
RES, FIG = HERE / 'results', HERE / 'figures'
COL = {'IDW': '#f47230', 'CAMS-anchored IDW': '#00b894', 'U-Net fill': '#f2a600', 'U-Net segment': '#6a4ce2',
       'U-Net fill (heavy)': '#ee7fac', 'U-Net fill (CAMS base)': '#8f5a1f', 'CAMS + offset': '#257de0',
       'Nearest neighbour': '#9c9c9c'}
plt.rcParams.update({'font.size': 9, 'axes.spines.top': False, 'axes.spines.right': False, 'savefig.dpi': 200,
                     'savefig.bbox': 'tight', 'axes.titlesize': 9.5, 'axes.titleweight': 'bold'})


def t1():
    res = pd.read_csv(RES / 'scenario_test_results.csv').query("stratum == 'All'")
    full = pd.read_csv(RES / 'scenario_test_full_cloud.csv')
    occ = pd.read_csv(RES / 'scenario_test_occurrence.csv').set_index('cloud_share').share
    levels = ['Real 20–65%', 'Heavy 65–90%', 'Very heavy 90–99%']
    occs = [occ['20–65% (main benchmark)'], occ['65–90%'], occ['90–99%'], occ['≥ 99%']]
    fig, ax = plt.subplots(figsize=(10, 4.2))
    x = np.arange(4)
    series = ['IDW', 'CAMS-anchored IDW', 'U-Net fill', 'U-Net segment', 'U-Net fill (heavy)', 'U-Net fill (CAMS base)', 'CAMS + offset']
    for k, m in enumerate(series):
        t = res[res.method == m].set_index('scenario').reindex(levels)
        y, lo, hi = list(t.iou_tuned), list(t.iou_tuned_lo), list(t.iou_tuned_hi)
        if m == 'CAMS + offset':
            for name, mk in (('CAMS raw', 'D'), ('CAMS + previous offset', 'o')):
                f = full[full.method == name].iloc[0]
                xs = 3 + (0.08 if mk == 'D' else -0.08)
                ax.errorbar(xs, f.iou_tuned, yerr=[[f.iou_tuned - f.iou_tuned_lo], [f.iou_tuned_hi - f.iou_tuned]], fmt=mk,
                            color=COL[m], ms=6, capsize=2, label=f'{name} (100% only)' if mk == 'D' else None)
        xs = x[:3] + (k - 3) * 0.055
        ax.plot(xs, y, marker='o', ms=6, lw=2, color=COL[m], label=m)
        ax.errorbar(xs, y, yerr=[np.array(y) - lo, np.array(hi) - y], fmt='none', ecolor=COL[m], lw=1, capsize=2, alpha=0.6)
    ax.set_xticks(x, [f'{l}\n({o:.0%} of real\ncloud-seen windows)' for l, o in zip(['20–65%', '65–90%', '90–99%', '100%'], occs)])
    ax.set_ylim(0.25, 0.85); ax.grid(axis='y', color='#eeeeee')
    ax.set_ylabel('IoU for high AOD (higher is better)'); ax.set_xlabel('Cloud cover of the 64 × 64 km patch (real Hanoi cloud shapes)')
    ax.legend(loc='upper center', bbox_to_anchor=(0.5, -0.27), ncol=3, frameon=False)
    ax.set_title('Test (winter 2024-25): high-AOD mapping as real cloud cover grows', loc='left')
    fig.savefig(FIG / 'fig_t1_cloud_scenarios_test.png'); plt.close(fig)


def t2():
    rows = [('U-Net fill', 'IDW'), ('CAMS-anchored IDW', 'IDW'), ('U-Net fill (CAMS base)', 'IDW'),
            ('U-Net fill', 'CAMS-anchored IDW'), ('U-Net segment', 'U-Net fill')]
    v = pd.read_csv(RES / 'valcheck_paired.csv').query("stratum == 'All' and metric == 'iou_tuned'")
    t = pd.read_csv(RES / 'test_paired.csv').query("stratum == 'All' and metric == 'iou_tuned'")
    fig, ax = plt.subplots(figsize=(8, 3.6))
    for k, (m, b) in enumerate(rows):
        for d, color, off, lab in ((v, '#9c9c9c', -0.15, 'Validation (cut-offs tuned here)'), (t, '#191919', 0.15, 'Test (held out)')):
            r = d[(d.method == m) & (d.against == b)].iloc[0]
            ax.errorbar(r['diff'], k + off, xerr=[[r['diff'] - r.lo], [r.hi - r['diff']]], fmt='o', color=color, capsize=3,
                        label=lab if k == 0 else None)
    ax.axvline(0, color='#666666', lw=1)
    ax.set_yticks(range(len(rows)), [f'{m}\n− {b}' for m, b in rows]); ax.invert_yaxis()
    ax.set_xlabel('Paired difference in tuned IoU (95% CI over dates); right of 0 = first method better')
    ax.grid(axis='x', color='#eeeeee'); ax.legend(frameon=False, loc='lower right', fontsize=8)
    ax.set_title('Key comparisons, all distances: validation vs test', loc='left')
    fig.savefig(FIG / 'fig_t2_val_vs_test.png'); plt.close(fig)


def t3():
    t = pd.read_csv(RES / 'test_results.csv')
    levels = ['All', '0–4 km', '4–16 km', '> 16 km']
    methods = ['IDW', 'CAMS-anchored IDW', 'U-Net fill', 'U-Net segment', 'U-Net fill (CAMS base)']
    fig, axes = plt.subplots(1, 2, figsize=(11, 3.6))
    for ax, metric, lab in ((axes[0], 'mae', 'MAE in gap (lower is better)'), (axes[1], 'iou_tuned', 'IoU, frozen cut-off (higher is better)')):
        ms = [m for m in methods if not (metric == 'mae' and m == 'U-Net segment')]
        w = 0.8 / len(ms)
        for k, m in enumerate(ms):
            d = t[t.method == m].set_index('stratum').loc[levels]
            xs = np.arange(4) + (k - (len(ms) - 1) / 2) * w
            ax.bar(xs, d[metric], w * 0.92, color=COL[m], label=m)
            ax.errorbar(xs, d[metric], yerr=[d[metric] - d[f'{metric}_lo'], d[f'{metric}_hi'] - d[metric]], fmt='none', ecolor='#191919', lw=0.7, capsize=1.5)
        ax.set_xticks(range(4), ['All distances', '0–4 km', '4–16 km', '> 16 km']); ax.set_ylabel(lab); ax.grid(axis='y', color='#eeeeee')
    axes[1].set_ylim(0.4, 0.9)
    axes[1].legend(loc='upper left', bbox_to_anchor=(1, 1), frameon=False)
    fig.suptitle('Test (winter 2024-25): main benchmark by distance into the gap', x=0.01, ha='left', fontweight='bold')
    fig.tight_layout()
    fig.savefig(FIG / 'fig_t3_test_by_distance.png'); plt.close(fig)


def t4():
    m = pd.read_csv(ROOT / 'data' / 'OpenAQ' / 'station_overpass.csv', parse_dates=['time'])
    st = pd.read_csv(ROOT / 'data' / 'OpenAQ' / 'stations.csv').drop_duplicates('location_id').set_index('location_id')
    with np.load(ROOT / 'data' / 'Hanoi_AOD' / 'hanoi.npz') as f:
        aod = f['aod']
    m = m[(m.winter == '2024-25') & m.pm25.notna()].copy()
    m['aod_obs'] = aod[m.frame, st.loc[m.location_id, 'row'].values, st.loc[m.location_id, 'col'].values]
    c = m[np.isfinite(m.aod_obs)]
    r = pd.read_csv(RES / 'real_cloud_test.csv')
    fig, axes = plt.subplots(1, 2, figsize=(11, 3.8), gridspec_kw=dict(width_ratios=[1, 1.3]))
    axes[0].scatter(c.aod_obs, c.pm25, s=10, color='#f2a600', edgecolors='#191919', lw=0.2, alpha=0.8)
    axes[0].set_xlabel('MAIAC AOD at station pixel (clear sky)'); axes[0].set_ylabel('PM2.5 (µg/m³, ±1 h)')
    axes[0].set_title('Gate, winter 2024-25: r = 0.58 [0.35, 0.71], 385 pairs → passed', loc='left'); axes[0].grid(color='#eeeeee')
    r = r.sort_values('spearman_r')
    y = np.arange(len(r))
    axes[1].errorbar(r.spearman_r, y, xerr=[r.spearman_r - r.lo, r.hi - r.spearman_r], fmt='o', color='#257de0', capsize=2)
    axes[1].set_yticks(y, [f'{a} (n={n})' for a, n in zip(r.method, r.n)], fontsize=8)
    axes[1].axvline(r.loc[r.method == 'IDW', 'spearman_r'].iloc[0], color='#f47230', ls='--', lw=1, label='IDW')
    axes[1].set_xlabel('Spearman r of filled AOD with PM2.5 under REAL cloud (95% CI)')
    axes[1].set_title('Every paired comparison with IDW is a tie', loc='left'); axes[1].legend(frameon=False, fontsize=8)
    axes[1].grid(axis='x', color='#eeeeee')
    fig.tight_layout()
    fig.savefig(FIG / 'fig_t4_pm25_test.png'); plt.close(fig)


if __name__ == '__main__':
    t1(); t2(); t3(); t4()
    print('saved t1-t4')
