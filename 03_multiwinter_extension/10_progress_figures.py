"""Figures for the progress report (final_report/figures_progress/): v1 test result, v2 data per winter, step-0 learning curve."""
from pathlib import Path
import matplotlib; matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / 'final_report' / 'figures_progress'; OUT.mkdir(parents=True, exist_ok=True)
plt.rcParams.update({'font.family': 'serif', 'font.serif': ['Times New Roman', 'Times', 'DejaVu Serif'], 'font.size': 9,
                     'axes.spines.top': False, 'axes.spines.right': False, 'axes.grid': True, 'grid.alpha': 0.2,
                     'savefig.dpi': 200, 'savefig.bbox': 'tight'})
BLUE, ORANGE, GRAY, INK = '#257de0', '#f47230', '#9aa5b1', '#2c2c2c'

# 1. v1 test result: tuned IoU with 95% CI, best method highlighted.
t = pd.read_csv(ROOT / '02_core_study' / 'results' / 'test_results.csv')
t = t[t.stratum == 'All'].sort_values('iou_tuned')
fig, ax = plt.subplots(figsize=(5.2, 3.0))
y = np.arange(len(t))
best = t.method == 'U-Net fill (CAMS base)'
ax.barh(y, t.iou_tuned, color=np.where(best, ORANGE, GRAY), height=0.6)
ax.errorbar(t.iou_tuned, y, xerr=[t.iou_tuned - t.iou_tuned_lo, t.iou_tuned_hi - t.iou_tuned], fmt='none', ecolor=INK, lw=0.8, capsize=2)
for yy, v in zip(y, t.iou_tuned):
    ax.text(0.02, yy, f'{v:.3f}', va='center', color='white', fontsize=7.5, fontweight='bold')
ax.set_yticks(y, t.method); ax.set_xlim(0, 0.9); ax.grid(axis='y', visible=False)
ax.set_xlabel('IoU of the high-AOD map (tuned cut-off), test winter 2024-25')
ax.set_title('v1 test result: 28 dates, whiskers = 95% CI over dates', loc='left', fontsize=9)
fig.savefig(OUT / 'fig_p1_v1_test_iou.png'); plt.close(fig)

# 2. Data per winter (v2): training patches and evaluation dates.
w = pd.DataFrame({'winter': ['2020-21', '2021-22', '2022-23', '2023-24', '2024-25'],
                  'patches': [6755, 4949, 9115, 5340, 4856], 'dates': [27, 18, 33, 17, 28],
                  'role': ['new', 'new', 'new', 'v1 development', 'v1 test']})
fig, axes = plt.subplots(1, 2, figsize=(6.6, 2.5))
col = [BLUE if r == 'new' else GRAY if r == 'v1 development' else ORANGE for r in w.role]
for ax, k, lab in ((axes[0], 'patches', 'Clear training patches outside Hanoi'), (axes[1], 'dates', 'Evaluation dates in the Hanoi box')):
    ax.bar(w.winter, w[k], color=col, width=0.65)
    for i, v in enumerate(w[k]):
        ax.text(i, v, f'{v:,}', ha='center', va='bottom', fontsize=7.5)
    ax.set_title(lab, loc='left', fontsize=9); ax.grid(axis='x', visible=False); ax.tick_params(axis='x', labelsize=7.5)
from matplotlib.patches import Patch
fig.legend(handles=[Patch(color=BLUE, label='new winters'), Patch(color=GRAY, label='v1 development'), Patch(color=ORANGE, label='v1 test (second look only)')],
           loc='lower center', ncol=3, frameon=False, bbox_to_anchor=(0.5, -0.08), fontsize=7.5)
fig.tight_layout(); fig.savefig(OUT / 'fig_p2_data_per_winter.png'); plt.close(fig)

# 3. Step 0 learning curve.
lc = pd.read_csv(ROOT / '03_multiwinter_extension' / 'results' / 'learning_curve.csv')
u = lc[lc.model == 'U-Net fill'].copy()
v1 = lc[lc.model.str.startswith('U-Net fill (v1')].iloc[0]
u = pd.concat([u, pd.DataFrame([dict(model='U-Net fill', fraction=1.0, seed=42, iou_fixed=v1.iou_fixed, mae=v1.mae)])])
idw = lc[lc.model == 'IDW'].iloc[0]
fig, ax = plt.subplots(figsize=(4.2, 2.7))
for s, mk in ((42, 'o'), (7, 's')):
    g = u[u.seed == s].sort_values('fraction')
    ax.plot(g.fraction * 100, g.iou_fixed, marker=mk, color=BLUE, lw=1.4, label=f'U-Net fill, seed {s}', alpha=1 if s == 42 else 0.6)
ax.axhline(idw.iou_fixed, color=ORANGE, ls='--', lw=1.2, label='IDW')
ax.set_xticks([25, 50, 100]); ax.set_xlabel('Share of 2023-24 training patches (%), equal training steps')
ax.set_ylabel('Validation IoU'); ax.set_ylim(0.53, 0.59); ax.legend(frameon=False, fontsize=7.5, loc='lower right')
ax.set_title('Step 0: more same-winter data does not help', loc='left', fontsize=9)
fig.savefig(OUT / 'fig_p3_learning_curve.png'); plt.close(fig)
print('saved', sorted(p.name for p in OUT.iterdir()))

# 4. v2 leave-one-winter-out: tuned IoU per held-out winter and pooled, main methods.
r = pd.read_csv(ROOT / '03_multiwinter_extension' / 'results' / 'v2_results.csv')
methods = ['IDW', 'CAMS-anchored IDW', 'U-Net segment', 'U-Net fill + time', 'U-Net fill (CAMS base)', 'U-Net fill']
colors = {'IDW': GRAY, 'CAMS-anchored IDW': '#00b894', 'U-Net segment': '#6a4ce2', 'U-Net fill + time': '#f2a600',
          'U-Net fill (CAMS base)': BLUE, 'U-Net fill': ORANGE}
scopes = ['2020_2021', '2021_2022', '2022_2023', '2023_2024', 'pooled']
labels = ['2020-21', '2021-22', '2022-23', '2023-24', 'All 4 winters\n(95 dates)']
fig, ax = plt.subplots(figsize=(6.8, 2.9))
wd = 0.8 / len(methods)
for i, m in enumerate(methods):
    v = [r[(r.scope == s) & (r.method == m)].iou_tuned.iloc[0] for s in scopes]
    ax.bar(np.arange(len(scopes)) + (i - len(methods) / 2 + 0.5) * wd, v, wd * 0.92, color=colors[m], label=m)
pooled = r[r.scope == 'pooled'].set_index('method')
for i, m in enumerate(methods):
    x = len(scopes) - 1 + (i - len(methods) / 2 + 0.5) * wd
    ax.errorbar(x, pooled.loc[m, 'iou_tuned'], yerr=[[pooled.loc[m, 'iou_tuned'] - pooled.loc[m, 'iou_tuned_lo']],
                [pooled.loc[m, 'iou_tuned_hi'] - pooled.loc[m, 'iou_tuned']]], fmt='none', ecolor=INK, lw=0.7, capsize=1.5)
ax.set_xticks(range(len(scopes)), labels, fontsize=8); ax.set_ylim(0.3, 0.65); ax.grid(axis='x', visible=False)
ax.set_ylabel('IoU, high-AOD map (tuned)')
ax.set_title('v2 leave-one-winter-out: each winter scored by models trained on the other three', loc='left', fontsize=9)
ax.legend(ncol=3, fontsize=7, frameon=False, loc='upper left')
fig.savefig(OUT / 'fig_p4_v2_lowo_iou.png'); plt.close(fig)

# 5. Margins on the 2024-25 winter: v1 test (1 training winter) vs v2 second look (4 winters, post-hoc).
p2 = pd.read_csv(ROOT / '03_multiwinter_extension' / 'results' / 'v2_secondlook_paired.csv')
p2 = p2[(p2.scope == 'pooled') & (p2.metric == 'iou_tuned')].set_index(['a', 'b'])
t1 = pd.read_csv(ROOT / '02_core_study' / 'results' / 'test_results.csv'); t1 = t1[t1.stratum == 'All'].set_index('method').iou_tuned
pairs = [('U-Net fill', 'IDW'), ('U-Net fill (CAMS base)', 'IDW'), ('U-Net fill', 'U-Net segment')]
fig, ax = plt.subplots(figsize=(5.6, 2.5))
y = np.arange(len(pairs))
v1m = [t1[a] - t1[b] for a, b in pairs]
v2m = [p2.loc[(a, b), 'diff'] for a, b in pairs]
lo = [p2.loc[(a, b), 'diff'] - p2.loc[(a, b), 'lo'] for a, b in pairs]
hi = [p2.loc[(a, b), 'hi'] - p2.loc[(a, b), 'diff'] for a, b in pairs]
ax.barh(y + 0.18, v1m, 0.34, color=GRAY, label='v1 test (trained on 2023-24 only)')
ax.barh(y - 0.18, v2m, 0.34, color=ORANGE, label='v2 second look (trained on 4 winters; post-hoc)')
ax.errorbar(v2m, y - 0.18, xerr=[lo, hi], fmt='none', ecolor=INK, lw=0.8, capsize=2)
for yy, a, b, h in zip(y, v1m, v2m, hi):
    ax.text(a + 0.0006, yy + 0.18, f'+{a:.4f}', va='center', fontsize=7.5)
    ax.text(b + h + 0.0006, yy - 0.18, f'+{b:.4f}', va='center', fontsize=7.5)
ax.set_yticks(y, [f'{a}\nvs {b}' for a, b in pairs], fontsize=7.5); ax.invert_yaxis()
ax.axvline(0, color=INK, lw=0.6); ax.set_xlim(0, 0.034); ax.grid(axis='y', visible=False)
ax.set_xlabel('IoU difference on winter 2024-25 (higher = first method better)')
ax.set_title('More winters widen the U-Net margin on the test winter', loc='left', fontsize=9)
ax.legend(fontsize=7, frameon=False, loc='lower right')
fig.savefig(OUT / 'fig_p5_v1_vs_v2_margins.png'); plt.close(fig)
print('figures written to', OUT)
