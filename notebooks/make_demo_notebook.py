"""Generate notebooks/demo_end_to_end.ipynb. Usage: python make_demo_notebook.py demo_end_to_end.ipynb"""
import sys
import nbformat as nbf

out = sys.argv[1]
cells = []
md = lambda s: cells.append(nbf.v4.new_markdown_cell(s.strip()))
code = lambda s: cells.append(nbf.v4.new_code_cell(s.strip()))

md(r"""
# Mapping high-AOD areas under cloud gaps — end-to-end demo

This notebook walks through the whole study with **pictures at every step**. It runs on a laptop CPU in a few minutes and needs **no API keys**.

| Step | What you will see |
|---|---|
| 1 | The data: one satellite overpass over Hanoi, with clouds |
| 2 | How rarely we can see Hanoi in winter |
| 3 | What "high AOD" means |
| 4 | How one benchmark case is built (hide part of a clear patch with a real cloud shape) |
| 5 | Simple gap-filling methods (baselines) |
| 6 | The two U-Net designs: *fill then threshold* vs *direct segmentation* |
| 7 | Scoring the high-AOD map inside the hole (IoU) |
| 8 | All 999 validation cases: recompute the validation numbers of the paper |
| 9 | Real clouds: how often each cloud level occurs |
| 10 | The held-out test results (read from saved files, not recomputed) |

**Words used:** *AOD* (aerosol optical depth) is a haziness score per 1 km pixel. A *hole* (gap) is a set of pixels we hide on purpose with a real cloud shape from another day, so we know the true values behind it. *IoU* (intersection over union) measures how well a predicted "high" area overlaps the true "high" area (1 = perfect).
""")

md("## 0 · Setup")
code(r"""
from pathlib import Path
import importlib.util, json, subprocess, sys, hashlib

import numpy as np
import pandas as pd
import torch
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap, ListedColormap
from matplotlib.patches import Patch

ROOT = Path.cwd().resolve().parent if Path.cwd().name == 'notebooks' else Path.cwd().resolve()
W1, W2 = ROOT / '01_preliminary_analysis', ROOT / '02_core_study'
DATA, CAMS = ROOT / 'data' / 'Hanoi_AOD', ROOT / 'data' / 'CAMS'

def load_script(name):
    # The pipeline scripts have numbered file names, so we import them by path.
    spec = importlib.util.spec_from_file_location(name.split('_', 1)[1].removesuffix('.py'), W2 / name)
    mod = importlib.util.module_from_spec(spec); spec.loader.exec_module(mod)
    return mod

cases_mod = load_script('04_build_cases.py')   # IDW fill + distance map
train = load_script('05_train_unet.py')        # U-Net and input builder
FROZEN = json.loads((W2 / 'frozen_config.json').read_text())
T = FROZEN['threshold']                        # 0.462: the "high AOD" threshold
CUT = FROZEN['tuned_cutoffs']                  # cut-offs tuned on validation, frozen before the test

# The CAMS forecast arrays are rebuilt from the two small NetCDF files in data/CAMS (about 15 s, bit-identical).
if not (CAMS / 'cams_hanoi.npz').exists():
    subprocess.run([sys.executable, '02_map_cams.py'], cwd=W2, check=True)

# Plot style used in the paper
plt.rcParams.update({'font.family': 'serif', 'font.serif': ['Times New Roman', 'Times', 'DejaVu Serif'],
                     'font.size': 10, 'axes.spines.top': False, 'axes.spines.right': False, 'figure.dpi': 110})
AOD = LinearSegmentedColormap.from_list('aod', ['#cce3fd', '#9dc8f7', '#6aabf1', '#338ced', '#2370cd', '#1757ac', '#0e3d7e'])
AOD.set_bad('#e7e7e7')
BLUE, ORANGE, AQUA, YELLOW, PURPLE, GRAY = '#257de0', '#f47230', '#00b894', '#f2a600', '#6a4ce2', '#e7e7e7'
STATUS = ListedColormap(['#ffffff', GRAY, BLUE, ORANGE, AQUA])
LEGEND = [Patch(color=BLUE, label='correct high'), Patch(color=ORANGE, label='false high'),
          Patch(color=AQUA, label='missed high'), Patch(color=GRAY, label='correct low')]

def clean(ax, title=None):
    ax.set_xticks([]); ax.set_yticks([])
    if title: ax.set_title(title, fontsize=9)

print('repository:', ROOT.name, '| threshold:', T, '| tuned cut-offs:', CUT)
""")

md(r"""
## 1 · The data: one overpass over Hanoi

`hanoi.npz` holds MAIAC AOD for a 200 × 200 km box around Hanoi (1 km pixels) for 625 Terra/Aqua overpasses in two winters (Dec–Feb 2023-24 and 2024-25). `NaN` means no valid value. `cloud` is True where the cloud mask says *cloudy*.
""")
code(r"""
frames = pd.read_csv(DATA / 'frames.csv')
times = pd.to_datetime(frames.utc).dt.tz_localize(None)
with np.load(DATA / 'hanoi.npz') as d:
    aod, cloud = d['aod'], d['cloud']
with np.load(CAMS / 'cams_hanoi.npz') as d:
    cams_all = d['cams']
print('aod array:', aod.shape, '(overpass, row, column)')

visible_share = np.isfinite(aod).mean(axis=(1, 2))
dev = (times < '2024-07-01').to_numpy()
f = int(np.where(dev)[0][np.argmax(visible_share[dev])])   # the clearest overpass of the development winter
fig, axes = plt.subplots(1, 3, figsize=(11, 3.6))
im = axes[0].imshow(aod[f], cmap=AOD, vmin=0.1, vmax=0.9); clean(axes[0], f'MAIAC AOD, {times[f]:%Y-%m-%d %H:%M} UTC')
fig.colorbar(im, ax=axes[0], shrink=0.8)
axes[1].imshow(np.where(cloud[f], 1, np.where(np.isfinite(aod[f]), 2, 0)), cmap=ListedColormap(['#ffffff', '#9c9c9c', '#6aabf1']))
clean(axes[1], f'gray = cloud, blue = valid ({visible_share[f]:.0%} valid)')
im = axes[2].imshow(cams_all[f], cmap=AOD, vmin=0.1, vmax=0.9); clean(axes[2], 'CAMS forecast for the same time')
fig.colorbar(im, ax=axes[2], shrink=0.8)
plt.tight_layout(); plt.show()
""")

md(r"""
## 2 · How rarely can we see Hanoi?

For every overpass we count the share of the box with a valid value. In winter most overpasses see almost nothing.
""")
code(r"""
fig, ax = plt.subplots(figsize=(7, 3))
ax.hist(visible_share * 100, bins=40, color=BLUE)
ax.set_xlabel('% of the 200 × 200 km box with a valid AOD value'); ax.set_ylabel('number of overpasses')
ax.set_title(f'Median overpass: {np.median(visible_share):.1%} visible; mean {visible_share.mean():.1%}', fontsize=10)
plt.show()
""")

md(r"""
## 3 · What does "high AOD" mean?

A pixel is **high** when AOD ≥ 0.462: the 90th percentile of the valid retrievals in the Hanoi box in winter 2023-24, the validation region (fixed before any model was trained). The second winter (the test set) is much hazier, which is why IoU values must not be compared between winters.
""")
code(r"""
val_frames = (times < '2024-07-01').to_numpy()
fig, axes = plt.subplots(1, 2, figsize=(11, 3.4), gridspec_kw=dict(width_ratios=[1.6, 1]))
for sel, lab, c in ((val_frames, 'winter 2023-24 (development)', BLUE), (~val_frames, 'winter 2024-25 (test)', ORANGE)):
    v = aod[sel][np.isfinite(aod[sel])]
    axes[0].hist(v, bins=np.linspace(0, 1.6, 81), density=True, histtype='step', lw=1.6, color=c,
                 label=f'{lab}: {np.mean(v >= T):.0%} high')
axes[0].axvline(T, color='k', ls='--'); axes[0].text(T + 0.02, 2.8, 'high ≥ 0.462')
axes[0].set_xlabel('AOD'); axes[0].set_ylabel('density'); axes[0].legend(frameon=False)
axes[1].imshow(np.where(np.isfinite(aod[f]), (aod[f] >= T).astype(float), np.nan), cmap=ListedColormap([GRAY, BLUE]))
clean(axes[1], 'the overpass above: blue = high, gray = not high')
plt.tight_layout(); plt.show()
""")

md(r"""
## 4 · Build one benchmark case

The benchmark uses fixed cases listed in `01_preliminary_analysis/results/cases.csv`. Each case is a **clear** 64 × 64 km patch (≥ 70 % valid) covered by a **real cloud shape from another day** (a *donor mask*). We then know the truth behind the hole.

We use validation case 716 (27 Dec 2023), the example in Figure 1 of the paper.
""")
code(r"""
PATCH = 64
cases = pd.read_csv(W1 / 'results' / 'cases.csv')
val = cases[cases.split == 'val'].reset_index(drop=True)
with np.load(DATA / 'outside.npz') as d:
    masks = d['mask']                      # donor cloud shapes (True = hidden)

refs = np.stack([aod[c.frame, c.row:c.row + PATCH, c.col:c.col + PATCH] for c in val.itertuples()])
cams = np.stack([cams_all[c.frame, c.row:c.row + PATCH, c.col:c.col + PATCH] for c in val.itertuples()])
mask_ids = val['mask'].to_numpy()
_, IDW_ALL, DIST_ALL = cases_mod.build(refs, cams, np.arange(len(val)), mask_ids, masks)   # IDW + distance, all cases

CASE = 716
ref, cw, mask = refs[CASE], cams[CASE], masks[mask_ids[CASE]]
valid = np.isfinite(ref); visible, gap = valid & ~mask, valid & mask
dist = DIST_ALL[CASE].astype(float)
print(f"{val.date[CASE][:10]}: {gap.sum()} hidden valid pixels to score, {visible.sum()} visible pixels")

vmin, vmax = np.nanpercentile(ref, [2, 98])
strata = np.where(gap, np.digitize(dist, [4, 16]), np.nan)
panels = [('1. truth (clear patch)', ref, AOD, (vmin, vmax)), ('2. real cloud shape\n(another day)', mask.astype(float), ListedColormap(['#ffffff', '#9c9c9c']), (0, 1)),
          ('3. input: visible AOD', np.where(visible, ref, np.nan), AOD, (vmin, vmax)), ('4. CAMS forecast\n(extra input)', cw, AOD, (None, None)),
          ('5. scored pixels by distance\n(0–4 / 4–16 / >16 km)', strata, ListedColormap([AQUA, YELLOW, ORANGE]), (0, 2))]
fig, axes = plt.subplots(1, 5, figsize=(13, 3))
for ax, (t, img, cm, (lo, hi)) in zip(axes, panels):
    ax.imshow(img, cmap=cm, vmin=lo, vmax=hi); clean(ax, t)
plt.tight_layout(); plt.show()
""")

md(r"""
## 5 · Simple gap-filling methods (baselines)

Each baseline predicts an AOD value for every hidden pixel:

* **Nearest neighbour** – copy the closest visible pixel.
* **IDW** – inverse-distance weighting of the 8 nearest visible pixels.
* **CAMS + offset** – the forecast, shifted by its mean error on the visible pixels.
* **CAMS-anchored IDW** – the forecast plus an IDW of its error on the visible pixels (forecast for the large-scale shape, visible pixels for local detail).
""")
code(r"""
from scipy.spatial import cKDTree

def baselines(ref, cw, visible, idw):
    ref0 = np.nan_to_num(ref)
    pts_v, pts_all = np.argwhere(visible), np.argwhere(np.ones_like(visible))
    d, i = cKDTree(pts_v).query(pts_all, k=8)
    w = 1 / np.maximum(d, 1e-6) ** 2
    resid = (ref0 - cw)[visible]
    offset = resid.mean()
    return {'Nearest neighbour': ref0[visible][i[:, 0]].reshape(ref.shape),
            'IDW': idw.astype('float32'),
            'CAMS + offset': cw + offset,
            'CAMS-anchored IDW': cw + ((w * resid[i]).sum(1) / w.sum(1)).reshape(ref.shape)}

fills = baselines(ref, cw, visible, IDW_ALL[CASE])
fig, axes = plt.subplots(1, 5, figsize=(13, 3))
axes[0].imshow(ref, cmap=AOD, vmin=vmin, vmax=vmax); clean(axes[0], 'truth')
for ax, (name, img) in zip(axes[1:], fills.items()):
    mae = np.abs(img[gap] - ref[gap]).mean()
    ax.imshow(np.where(valid, np.where(visible, ref, img), np.nan), cmap=AOD, vmin=vmin, vmax=vmax)
    ax.contour(mask, [0.5], colors=[ORANGE], linewidths=0.6); clean(ax, f'{name}\nMAE in hole {mae:.3f}')
plt.tight_layout(); plt.show()
""")

md(r"""
## 6 · The two U-Net designs

Both designs use **the same U-Net** (1.95 M parameters), the same 5 inputs (masked AOD, visible mask, IDW map, CAMS + offset, distance / 64), the same data and the same training budget. Only the output head and the loss differ:

* **Fill then threshold** (`U-Net fill`): predicts a correction to the IDW map (L1 loss), then applies the AOD cut-off.
* **Direct segmentation** (`U-Net segment`): predicts the probability of "high" (BCE loss), then applies a probability cut-off.

We load the frozen checkpoints and first check their SHA-256 codes against `frozen_config.json`.
""")
code(r"""
CKPT = {'fill': W2 / 'checkpoints' / 'unet_fill.pt', 'segment': W2 / FROZEN['segment_checkpoint']}
models = {}
for task, path in CKPT.items():
    sha = hashlib.sha256(path.read_bytes()).hexdigest()[:16]
    assert sha == FROZEN['checkpoint_sha256_16'][task], f'{path.name} differs from the frozen checkpoint'
    net = train.UNet(base=FROZEN['unet_config']['base'])
    net.load_state_dict(torch.load(path, map_location='cpu')); models[task] = net.eval()
    print(f'{task:8s} {path.name:22s} sha {sha} OK, {sum(p.numel() for p in net.parameters()) / 1e6:.2f} M parameters')

ds = train.Samples(refs, cams, masks, np.arange(len(val)), mask_ids, IDW_ALL, DIST_ALL, augment=False)
x, _ = ds[CASE]
with torch.no_grad():
    unet_fill = (x[2] + models['fill'](x[None])[0]).numpy()
    p_high = torch.sigmoid(models['segment'](x[None])[0]).numpy()

fig, axes = plt.subplots(1, 6, figsize=(15, 2.8))
for ax, (t, img) in zip(axes, [('in 1: masked AOD', x[0]), ('in 2: visible mask', x[1]), ('in 3: IDW map', x[2]),
                               ('in 4: CAMS + offset', x[3]), ('in 5: distance / 64', x[4])]):
    ax.imshow(img, cmap='gray' if 'mask' in t or 'distance' in t else AOD); clean(ax, t)
axes[5].axis('off'); axes[5].text(0, 0.5, '→ one shared U-Net\n→ fill head: AOD\n→ segment head: P(high)', fontsize=11, va='center')
plt.show()

fig, axes = plt.subplots(1, 2, figsize=(7, 3.3))
axes[0].imshow(np.where(valid, np.where(visible, ref, unet_fill), np.nan), cmap=AOD, vmin=vmin, vmax=vmax)
axes[0].contour(mask, [0.5], colors=[ORANGE], linewidths=0.6); clean(axes[0], 'U-Net fill: predicted AOD')
im = axes[1].imshow(np.where(gap, p_high, np.nan), cmap='Purples', vmin=0, vmax=1); clean(axes[1], 'U-Net segment: P(high)')
fig.colorbar(im, ax=axes[1], shrink=0.8); plt.tight_layout(); plt.show()
""")

md(r"""
## 7 · Score the high-AOD map inside the hole

Every method turns its output into a high / not-high map with its frozen cut-off, and we compare with the truth **only on hidden valid pixels**.
""")
code(r"""
def status_map(truth_high, pred_high, gap):
    s = np.where(gap, 1, 0).astype(float)
    s[gap & truth_high & pred_high], s[gap & ~truth_high & pred_high], s[gap & truth_high & ~pred_high] = 2, 3, 4
    tp, fp, fn = (s == 2).sum(), (s == 3).sum(), (s == 4).sum()
    return s, tp / max(tp + fp + fn, 1)

truth_high = np.nan_to_num(ref) >= T
preds = {'IDW': fills['IDW'] >= CUT['IDW'], 'CAMS-anchored IDW': fills['CAMS-anchored IDW'] >= CUT['CAMS-anchored IDW'],
         'U-Net fill': unet_fill >= CUT['U-Net fill'], 'U-Net segment': p_high >= CUT['U-Net segment']}
fig, axes = plt.subplots(1, 5, figsize=(13, 3.2))
axes[0].imshow(np.where(gap, truth_high + 1, 0), cmap=ListedColormap(['#ffffff', GRAY, BLUE])); clean(axes[0], 'true high area in the hole')
for ax, (name, p) in zip(axes[1:], preds.items()):
    s, iou = status_map(truth_high, p, gap)
    ax.imshow(s, cmap=STATUS, vmin=0, vmax=4); clean(ax, f'{name}\nIoU {iou:.2f}')
fig.legend(handles=LEGEND, loc='lower center', ncol=4, frameon=False, bbox_to_anchor=(0.5, -0.06))
plt.tight_layout(); plt.show()
""")

md(r"""
## 8 · All 999 validation cases

One case is only an illustration. Here we score **all 999 validation cases** (17 dates) the way the paper does: pool the hidden pixels of each date, compute IoU, then average over dates. The numbers should be close to `02_core_study/results/valcheck_results.csv` (Table 14 in the paper appendix): equal at stored precision on an Apple M1 with the locked environment; in one Linux CPU run they were up to about 0.001 apart (more for the nearest-neighbour baseline), likely from the order of ties between equally distant neighbours and CPU arithmetic (see `docs/06_reproduce.md`).
""")
code(r"""
rows = []
with torch.no_grad():
    for k in range(0, len(val), 128):
        xb = torch.stack([ds[i][0] for i in range(k, min(k + 128, len(val)))])
        fill_b = (xb[:, 2] + models['fill'](xb)).numpy()
        prob_b = torch.sigmoid(models['segment'](xb)).numpy()
        for j, i in enumerate(range(k, min(k + 128, len(val)))):
            r_, m_ = refs[i], masks[mask_ids[i]]
            g = np.isfinite(r_) & m_; vis = np.isfinite(r_) & ~m_
            b = baselines(r_, cams[i], vis, IDW_ALL[i])
            rows.append(pd.DataFrame({'date': val.date[i][:10], 'truth': r_[g], 'IDW': b['IDW'][g],
                                      'CAMS-anchored IDW': b['CAMS-anchored IDW'][g],
                                      'U-Net fill': fill_b[j][g], 'U-Net segment': prob_b[j][g]}))
px = pd.concat(rows, ignore_index=True)

def iou_per_date(df, method):
    def one(d):
        t, p = d.truth >= T, d[method] >= CUT[method]
        u = (t | p).sum()
        return (t & p).sum() / u if u else np.nan
    return px.groupby('date').apply(one).mean()

ours = pd.Series({m: iou_per_date(px, m) for m in ['IDW', 'CAMS-anchored IDW', 'U-Net fill', 'U-Net segment']}, name='this notebook')
saved = pd.read_csv(W2 / 'results' / 'valcheck_results.csv').query("stratum == 'All'").set_index('method').iou_tuned.rename('saved results')
table = pd.concat([ours, saved.reindex(ours.index)], axis=1).round(4)
display(table)

fig, ax = plt.subplots(figsize=(6, 2.6))
ax.barh(table.index[::-1], table['this notebook'][::-1], color=[PURPLE, YELLOW, AQUA, ORANGE])
for y, v in enumerate(table['this notebook'][::-1]): ax.text(v + 0.003, y, f'{v:.3f}', va='center')
ax.set_xlim(0.5, 0.6); ax.set_xlabel('validation IoU (mean over 17 dates)')
plt.show()
""")

md(r"""
## 9 · Real clouds: how often does each cloud level occur?

The benchmark hides 20–65 % of a patch. How often does the real sky look like that? We slide a 64 × 64 km window over the box for every overpass of the development winter and measure its cloud share.
""")
code(r"""
shares = []
for fr in np.where(val_frames)[0]:
    for r0 in range(0, 200 - PATCH + 1, 32):
        for c0 in range(0, 200 - PATCH + 1, 32):
            cw_, vw_ = cloud[fr, r0:r0 + PATCH, c0:c0 + PATCH], np.isfinite(aod[fr, r0:r0 + PATCH, c0:c0 + PATCH])
            seen = (cw_ | vw_).sum()
            if seen >= 0.5 * PATCH * PATCH:
                shares.append(cw_.sum() / seen)
shares = np.array(shares)
bins = [(0, 0.2, '< 20%'), (0.2, 0.65, '20–65%\n(benchmark)'), (0.65, 0.9, '65–90%'), (0.9, 0.99, '90–99%'), (0.99, 1.01, '≥ 99%')]
occ = [((shares >= lo) & (shares < hi)).mean() for lo, hi, _ in bins]
fig, ax = plt.subplots(figsize=(7, 3))
ax.bar([b[2] for b in bins], np.array(occ) * 100, color=['#cce3fd', YELLOW, '#6aabf1', '#2370cd', '#0e3d7e'])
for k, o in enumerate(occ): ax.text(k, o * 100 + 1.5, f'{o:.1%}', ha='center')
ax.set_ylabel('% of 64 × 64 km windows'); ax.set_ylim(0, 95)
ax.set_title('Development winter: most windows are fully cloudy (paper Table 3: 2.5% / 80.5%)', fontsize=10)
plt.show()
""")

md(r"""
## 10 · The held-out test winter (saved results)

The test winter (2024-25) was opened **once**, on 19 Dec 2026, with every setting frozen and hash-checked (`02_core_study/results/test_opened.json`). To keep that promise, this notebook only **reads** the saved test results; it does not score the test set again. (How to re-run it on purpose is in `docs/06_reproduce.md`.)
""")
code(r"""
test = pd.read_csv(W2 / 'results' / 'test_results.csv').query("stratum == 'All'").set_index('method')
display(test[['mae', 'iou_tuned', 'iou_tuned_lo', 'iou_tuned_hi']].round(4))

res = pd.read_csv(W2 / 'results' / 'scenario_test_results.csv').query("stratum == 'All'")
full = pd.read_csv(W2 / 'results' / 'scenario_test_full_cloud.csv').set_index('method')
scen = ['Real 20–65%', 'Heavy 65–90%', 'Very heavy 90–99%']
fig, ax = plt.subplots(figsize=(7, 3.4))
for m, c, mk in (('IDW', ORANGE, 'o'), ('U-Net fill', YELLOW, 's'), ('U-Net segment', PURPLE, '^'), ('U-Net fill (CAMS base)', '#8f5a1f', 'D')):
    t = res[res.method == m].set_index('scenario').reindex(scen)
    ax.plot([0, 1, 2], t.iou_tuned, marker=mk, color=c, label=m)
ax.plot([3], [full.loc['CAMS raw', 'iou_tuned']], '*', ms=12, color=BLUE, label='CAMS raw (only option at 100%)')
ax.axhline(0.49, color='gray', ls='--'); ax.text(0.05, 0.47, '"everything is high" map', color='gray', va='top')
ax.set_xticks(range(4), ['20–65%', '65–90%', '90–99%', '100%']); ax.set_ylabel('test IoU'); ax.set_xlabel('real cloud cover')
ax.legend(frameon=False, bbox_to_anchor=(1, 1), loc='upper left'); plt.show()
""")

md(r"""
## Summary

* **Q1 – fill or segment?** With the same network, inputs and budget, *fill then threshold* beats *direct segmentation* on the held-out winter (IoU 0.734 vs 0.728, paired difference −0.006 [−0.010, −0.003]).
* **Best method:** the U-Net that corrects a CAMS-anchored base map (IoU 0.739).
* **Q2 – real clouds:** the benchmark's 20–65 % cover is rare (2.5–8 % of windows); 68–81 % of windows are fully cloudy. As real cover grows, learned methods lose their edge, and under full cloud the best method (CAMS raw) does not clearly beat the "everything is high" map on the test winter (on validation the CAMS forecast does; the CAMS cut-off was tuned on this validation winter).
* **Q3 – PM2.5:** filled AOD tracks station PM2.5 about as well as clear-sky AOD (r ≈ 0.6 on the test winter), but PM2.5 cannot rank the methods. (Station data are not redistributed here; see `DATA_LICENSES.md`.)

Next: `docs/01_big_picture.md` for the story and `docs/06_reproduce.md` to re-run every step.
""")

nb = nbf.v4.new_notebook(cells=cells, metadata={'kernelspec': {'display_name': 'Python 3', 'language': 'python', 'name': 'python3'},
                                               'language_info': {'name': 'python'}})
nbf.write(nb, out)
print('wrote', out, len(cells), 'cells')
