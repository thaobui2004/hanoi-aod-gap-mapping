"""Forest plot of segment-variant minus U-Net fill IoU (validation). Run after 08_segment_fairness.py."""
import pandas as pd, numpy as np, matplotlib.pyplot as plt
from pathlib import Path
H = Path('.')
d = pd.read_csv(H/'results'/'val_segment_fairness_vs_fill.csv'); d = d[d.metric=='iou_tuned']
plt.rcParams.update({'font.size': 9, 'axes.spines.top': False, 'axes.spines.right': False})
C = {'Segment pw10 (original)': '#6a4ce2', 'Segment pw1': '#257de0', 'Segment Dice+BCE': '#00b894'}
levels = ['All', '0–4 km', '4–16 km', '> 16 km']; labels = ['All distances', '0–4 km', '4–16 km', '> 16 km']
fig, ax = plt.subplots(figsize=(8.5, 3.4))
for k, (v, c) in enumerate(C.items()):
    t = d[d.variant == v].set_index('stratum').loc[levels]
    ys = np.arange(len(levels)) + (k - 1) * 0.22
    ax.errorbar(t.segment_minus_fill, ys, xerr=[t.segment_minus_fill - t.lo, t.hi - t.segment_minus_fill],
                fmt='o', color=c, ms=7, lw=2, capsize=0, label=v)
ax.axvline(0, color='#191919', lw=1)
ax.set_yticks(range(len(levels)), labels); ax.set_ylim(3.45, -0.75)
ax.set_xlabel('IoU of segment variant minus IoU of U-Net fill (paired by date, 95% CI)')
ax.text(-0.003, -0.55, '← fill better', ha='right', color='#666666'); ax.text(0.003, -0.55, 'segment better →', color='#666666')
ax.grid(axis='x', color='#eeeeee'); ax.legend(loc='upper left', bbox_to_anchor=(1, 1), frameon=False)
ax.set_title('No segment version beats fill anywhere; all three lose overall', loc='left', fontweight='bold')
fig.tight_layout(); fig.savefig(H/'figures'/'fig_segment_fairness_diff.png', dpi=200, bbox_inches='tight')
