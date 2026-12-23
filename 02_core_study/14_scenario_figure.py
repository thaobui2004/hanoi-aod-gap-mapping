"""Figure: IoU (tuned, frozen cut-offs) as real cloud cover grows, with how often each level occurs."""
from pathlib import Path
import sys

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

HERE = Path(__file__).resolve().parent
split = sys.argv[1] if len(sys.argv) > 1 else 'val'
res = pd.read_csv(HERE / 'results' / f'scenario_{split}_results.csv').query("stratum == 'All'")
full = pd.read_csv(HERE / 'results' / f'scenario_{split}_full_cloud.csv')
occ = pd.read_csv(HERE / 'results' / f'scenario_{split}_occurrence.csv').set_index('cloud_share').share

LEVELS = ['Real 20–65%', 'Heavy 65–90%', 'Very heavy 90–99%', 'Full 100%']
SHORT = ['20–65%', '65–90%', '90–99%', '100%']
OCC = [occ['20–65% (main benchmark)'], occ['65–90%'], occ['90–99%'], occ['≥ 99%']]
SERIES = {'IDW': ('#f47230', 'IDW'), 'CAMS-anchored IDW': ('#00b894', 'CAMS-anchored IDW'),
          'U-Net fill': ('#f2a600', 'U-Net fill'), 'U-Net segment': ('#6a4ce2', 'U-Net segment'),
          'U-Net fill (heavy)': ('#ee7fac', 'U-Net fill (heavy gaps)'),
          'U-Net fill (CAMS base)': ('#8f5a1f', 'U-Net fill (CAMS base)'),
          'CAMS + offset': ('#257de0', 'CAMS + offset (100%: offset from previous overpass)')}

plt.rcParams.update({'font.size': 9, 'axes.spines.top': False, 'axes.spines.right': False})
fig, ax = plt.subplots(figsize=(10, 4.2))
x = np.arange(len(LEVELS))
for m, (color, label) in SERIES.items():
    if m not in set(res.method):
        continue
    t = res[res.method == m].set_index('scenario').reindex(LEVELS[:3])
    y, lo, hi = list(t.iou_tuned), list(t.iou_tuned_lo), list(t.iou_tuned_hi)
    if m == 'CAMS + offset':
        f = full[full.method == 'CAMS + previous offset'].iloc[0]
        y, lo, hi = y + [f.iou_tuned], lo + [f.iou_tuned_lo], hi + [f.iou_tuned_hi]
    xs = x[:len(y)] + (list(SERIES).index(m) - 3) * 0.055
    ax.plot(xs, y, marker='o', ms=6, lw=2, color=color, label=label)
    ax.errorbar(xs, y, yerr=[np.array(y) - lo, np.array(hi) - y], fmt='none', ecolor=color, lw=1, capsize=2, alpha=0.6)
ax.set_xticks(x, [f'{l}\n({o:.0%} of real\ncloud-seen windows)' for l, o in zip(SHORT, OCC)])
ax.set_ylabel('IoU for high AOD (higher is better)')
ax.set_xlabel('Cloud cover of the 64 × 64 km patch (real Hanoi cloud shapes)')
ax.set_ylim(0, 0.65); ax.grid(axis='y', color='#eeeeee')
ax.text(3, 0.42, 'only CAMS can run\n(no visible pixels)', ha='center', fontsize=8, color='#666666')
ax.legend(loc='upper center', bbox_to_anchor=(0.5, -0.38), ncol=3, frameon=False)
ax.set_title(f'{"Validation" if split == "val" else "Test"}: high-AOD mapping fades as real cloud cover grows',
             loc='left', fontweight='bold')
fig.tight_layout()
fig.savefig(HERE / 'figures' / f'fig_cloud_scenarios_{split}.png', dpi=200, bbox_inches='tight')
print('saved')
