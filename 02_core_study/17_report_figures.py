"""Extra illustration figures for the final report (validation winter 2023-24 only; no test data).

r1 stations on the mean-AOD map      r2 how a simulated gap is made       r3 how often real cloud levels occur
r4 one patch under real cloud levels r5 why the CAMS-base U-Net smooths   r6 clear-sky AOD vs PM2.5
r7 a real cloudy overpass at a station
"""
from pathlib import Path
import importlib.util, io, contextlib, sys

import numpy as np
import pandas as pd
import torch
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap, ListedColormap
from matplotlib.patches import Patch

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
FIG = HERE / 'figures'
spec = importlib.util.spec_from_file_location('ev', HERE / '10_evaluate_test.py')
ev = importlib.util.module_from_spec(spec); spec.loader.exec_module(ev)
BLUE, ORANGE, AQUA, YELLOW, PURPLE, GRAY, INK2 = '#257de0', '#f47230', '#00b894', '#f2a600', '#6a4ce2', '#e7e7e7', '#666666'
AOD = LinearSegmentedColormap.from_list('aod', ['#cce3fd', '#9dc8f7', '#6aabf1', '#338ced', '#2370cd', '#1757ac', '#0e3d7e'])
AOD.set_bad(GRAY)
STATUS = ListedColormap(['#ffffff', GRAY, BLUE, ORANGE, AQUA])
LEGEND = [Patch(color=BLUE, label='Correct high'), Patch(color=ORANGE, label='False high'),
          Patch(color=AQUA, label='Missed high'), Patch(color=GRAY, label='Correct low')]
plt.rcParams.update({'font.size': 9, 'axes.spines.top': False, 'axes.spines.right': False, 'savefig.dpi': 200,
                     'savefig.bbox': 'tight', 'axes.titlesize': 9.5, 'axes.titleweight': 'bold'})

frames = pd.read_csv(ROOT / 'data' / 'Hanoi_AOD' / 'frames.csv')
times = pd.to_datetime(frames.utc).dt.tz_localize(None).values
VAL = times < np.datetime64('2024-07-01')
with np.load(ROOT / 'data' / 'Hanoi_AOD' / 'hanoi.npz') as f:
    aod, cloud = f['aod'], f['cloud']
with np.load(ROOT / 'data' / 'CAMS' / 'cams_hanoi.npz') as f:
    cams = f['cams']
with np.load(ROOT / 'data' / 'Hanoi_AOD' / 'outside.npz') as f:
    donors = f['mask']
DEVICE = 'mps' if torch.backends.mps.is_available() else 'cpu'
MODELS = {}
for task, path in ev.CKPT.items():
    net = ev.train.UNet(base=ev.FROZEN['unet_config']['base']).to(DEVICE)
    net.load_state_dict(torch.load(path, map_location=DEVICE)); MODELS[task] = net.eval()


def predict(ref, cw, mask):
    """All key methods for one patch; returns full 64 x 64 maps (NaN outside the gap)."""
    valid = np.isfinite(ref); visible, gap = valid & ~mask, valid & mask
    ref0 = np.nan_to_num(ref)
    idw, dist = ev.cases_mod.idw_and_distance(ref0, visible)
    idw = idw.astype('float16').astype('float32')
    anch = ev.anch_mod.anchored_base(ref, cw, visible).astype('float32')
    off = (ref0[visible] - cw[visible]).mean()
    x = torch.from_numpy(np.stack([np.where(visible, ref0, 0), visible, idw, cw + off,
                                   np.minimum(dist, 255) / 64.0]).astype('float32'))[None].to(DEVICE)
    xa = x.clone(); xa[0, 2] = torch.from_numpy(anch).to(DEVICE)
    with torch.no_grad():
        out = {'IDW': idw, 'CAMS-anchored IDW': anch,
               'U-Net fill': (x[0, 2] + MODELS['fill'](x)[0]).cpu().numpy(),
               'U-Net segment': torch.sigmoid(MODELS['segment'](x)[0]).cpu().numpy(),
               'U-Net fill (CAMS base)': (xa[0, 2] + MODELS['fill_anchored'](xa)[0]).cpu().numpy()}
    return out, visible, gap, dist


def status(truth, pred, gap):
    s = np.zeros(truth.shape); s[gap] = 1
    th, pr = gap & (truth >= ev.THRESHOLD), gap & pred
    s[th & pr] = 2; s[~th & pr] = 3; s[th & ~pr] = 4
    tp, fp, fn = (s == 2).sum(), (s == 3).sum(), (s == 4).sum()
    return s, tp / max(tp + fp + fn, 1)


def clean(ax):
    ax.set_xticks([]); ax.set_yticks([])
    for sp in ax.spines.values():
        sp.set_visible(False)


def r1_stations():
    st = pd.read_csv(ROOT / 'data' / 'OpenAQ' / 'stations.csv').drop_duplicates('location_id')
    cov = pd.read_csv(HERE / 'results' / 'openaq_coverage.csv')
    days = cov[cov.winter == '2023-24'].set_index('location_id').days
    st['days'] = st.location_id.map(days).fillna(0)
    fig, ax = plt.subplots(figsize=(6.6, 5.4))
    im = ax.imshow(np.nanmean(aod[VAL], 0), cmap=AOD, vmin=0.1, vmax=0.5)
    groups = {'US Embassy (AirNow)': st.provider.eq('AirNow'),
              'Hanoi monitoring network': st.provider.str.contains('Hanoi', na=False)}
    groups['Other'] = ~(groups['US Embassy (AirNow)'] | groups['Hanoi monitoring network'])
    for (label, sel), color, mk, z, size in zip(groups.items(), (ORANGE, YELLOW, '#ffffff'), ('*', 'o', 's'), (5, 3, 4),
                                                (lambda d: 260 + 0 * d, lambda d: 25 + 3 * d, lambda d: 30 + 0 * d)):
        g = st[sel]
        ax.scatter(g.col, g.row, s=size(g.days), c=color, marker=mk, edgecolors='#191919', linewidths=0.7,
                   label=f'{label} ({len(g)})', zorder=z)
    ax.plot([68, 132, 132, 68, 68], [68, 68, 132, 132, 68], color='#ffffff', lw=1, ls='--')
    ax.text(70, 66, '64 × 64 km', color='#ffffff', fontsize=8)
    clean(ax)
    fig.colorbar(im, ax=ax, shrink=0.75, label='Mean AOD, winter 2023-24')
    ax.legend(loc='lower left', fontsize=7.5, framealpha=0.9, title='PM2.5 sensors (network: size = days with data, 2023-24)',
              title_fontsize=7)
    ax.set_title('Study area: 200 × 200 km box around Hanoi, 1 km pixels', loc='left')
    fig.savefig(FIG / 'fig_r1_stations_map.png'); plt.close(fig)


def r2_gap_simulation():
    v = dict(np.load(ROOT / 'data' / 'unet' / 'val_cases.npz'))
    far = [(v['dist'][k][np.isfinite(v['ref'][k]) & donors[v['mask_id'][k]]] >= 4).mean() for k in range(len(v['ref']))]
    i = int(np.argmax(far))
    ref, cw, m = v['ref'][i], v['cams'][i], donors[v['mask_id'][i]]
    out, visible, gap, dist = predict(ref, cw, m)
    strata = np.full(ref.shape, np.nan)
    strata[gap] = np.digitize(dist[gap], [4, 16])
    panels = [('1. Clear patch (truth)', ref, AOD), ('2. Donor cloud shape\n(other date)', m.astype(float), ListedColormap(['#ffffff', '#9c9c9c'])),
              ('3. Input: visible pixels', np.where(visible, ref, np.nan), AOD), ('4. CAMS forecast\n(previous-day run)', cw, AOD),
              ('5. Scored pixels by distance\nto visible', strata, ListedColormap([AQUA, YELLOW, ORANGE]))]
    fig, axes = plt.subplots(1, 5, figsize=(12, 3))
    vmin, vmax = np.nanpercentile(ref, [2, 98])
    for ax, (t, img, cm) in zip(axes, panels):
        kw = dict(vmin=vmin, vmax=vmax) if cm is AOD and not t.startswith('4.') else {}
        ax.imshow(img, cmap=cm, **kw); ax.set_title(t, loc='left'); clean(ax)
    axes[4].legend(handles=[Patch(color=AQUA, label='0–4 km'), Patch(color=YELLOW, label='4–16 km'),
                            Patch(color=ORANGE, label='> 16 km')], loc='upper left', bbox_to_anchor=(1, 1), frameon=False)
    fig.suptitle(f'How a test case is built (validation, {v["date"][i]}): a real cloud shape from another day hides part of a clear patch',
                 x=0.01, ha='left', fontsize=9, color=INK2)
    fig.savefig(FIG / 'fig_r2_gap_simulation.png'); plt.close(fig)


def r3_occurrence():
    occ = pd.read_csv(HERE / 'results' / 'scenario_val_occurrence.csv')
    fig = plt.figure(figsize=(11, 3.4))
    ax = fig.add_axes([0.05, 0.18, 0.4, 0.7])
    colors = ['#cce3fd', YELLOW, '#6aabf1', '#2370cd', '#0e3d7e']
    ax.bar(range(len(occ)), occ.share * 100, color=colors, width=0.7)
    for k, s in enumerate(occ.share):
        ax.text(k, s * 100 + 1.5, f'{s:.1%}', ha='center', fontsize=8.5)
    ax.set_xticks(range(len(occ)), ['< 20%', '20–65%\n(benchmark)', '65–90%', '90–99%', '≥ 99%'])
    ax.set_ylabel('Share of 64 × 64 km windows (%)'); ax.set_ylim(0, 92); ax.grid(axis='y', color='#eeeeee')
    ax.set_title('Real cloud cover is all-or-nothing (winter 2023-24)', loc='left')
    vf = np.where(VAL)[0]
    shares = [(0.2, 0.65), (0.65, 0.9), (0.9, 0.99), (0.99, 1.01)]
    rng = np.random.default_rng(1)
    for k, (lo, hi) in enumerate(shares):
        while True:
            f, r, c = rng.choice(vf), rng.integers(0, 4) * 32, rng.integers(0, 4) * 32
            cw = cloud[f, r:r + 64, c:c + 64]; vw = np.isfinite(aod[f, r:r + 64, c:c + 64])
            if (cw | vw).mean() > 0.5 and lo <= cw.sum() / (cw | vw).sum() < hi:
                break
        a = fig.add_axes([0.5 + k * 0.125, 0.18, 0.115, 0.62])
        img = np.where(cw, 1, np.where(vw, 2, 0))
        a.imshow(img, cmap=ListedColormap(['#ffffff', '#9c9c9c', '#6aabf1']), vmin=0, vmax=2); clean(a)
        a.set_title(f'{lo:.0%}–{min(hi, 1):.0%}'.replace('101%', '100%'), fontsize=8.5)
    fig.text(0.5, 0.06, 'Example real windows: gray = cloud flag, blue = valid AOD, white = other missing', fontsize=8, color=INK2)
    fig.savefig(FIG / 'fig_r3_cloud_occurrence.png'); plt.close(fig)


def scenario_cases():
    sc_spec = importlib.util.spec_from_file_location('sc', HERE / '13_cloud_scenarios.py')
    sc = importlib.util.module_from_spec(sc_spec); sc_spec.loader.exec_module(sc)
    cap = {}
    orig = sc.ev.score
    sc.ev.score = lambda g: (cap.__setitem__(len(cap), g.copy()), orig(g))[1]
    sys.argv = ['x', '--split', 'val']
    with contextlib.redirect_stdout(io.StringIO()):
        sc.main()
    return dict(zip(sc.BINS, cap.values())), sc


def r4_real_levels(sc):
    """Same target patch under real cloud windows of the three levels."""
    cases = pd.read_csv(ROOT / '01_preliminary_analysis' / 'results' / 'cases.csv')
    tg = cases[cases.split == 'val'].drop_duplicates(['frame', 'row', 'col'])
    t = tg.iloc[int(np.argmax([(aod[c.frame, c.row:c.row + 64, c.col:c.col + 64] >= ev.THRESHOLD).mean() * (
        0.3 < (aod[c.frame, c.row:c.row + 64, c.col:c.col + 64] >= ev.THRESHOLD).mean() < 0.6) for c in tg.itertuples()]))]
    ref = aod[t.frame, t.row:t.row + 64, t.col:t.col + 64]; cw = cams[t.frame, t.row:t.row + 64, t.col:t.col + 64]
    win = sc.windows(cloud, np.where(VAL)[0]); win = win[times[win.frame].astype('datetime64[D]') != times[t.frame].astype('datetime64[D]')]
    rng = np.random.default_rng(7)
    fig, axes = plt.subplots(3, 5, figsize=(12, 8.6))
    vmin, vmax = np.nanpercentile(ref, [2, 98])
    for row, (lab, (lo, hi)) in enumerate(sc.BINS.items()):
        pool = win[(win.share >= lo) & (win.share < hi)]
        for _ in range(50):
            w = pool.iloc[rng.integers(len(pool))]
            m = cloud[int(w.frame), int(w.row):int(w.row) + 64, int(w.col):int(w.col) + 64]
            if (np.isfinite(ref) & ~m).sum() >= 20 and (np.isfinite(ref) & m).sum() >= 50:
                break
        out, visible, gap, _ = predict(ref, cw, m)
        axes[row, 0].imshow(np.where(visible, ref, np.nan), cmap=AOD, vmin=vmin, vmax=vmax)
        axes[row, 0].set_title(f'{lab}: input', loc='left')
        for k, meth in enumerate(['IDW', 'CAMS-anchored IDW', 'U-Net fill', 'U-Net fill (CAMS base)']):
            s, iou = status(ref, out[meth] >= ev.CUT[meth], gap)
            axes[row, k + 1].imshow(s, cmap=STATUS, vmin=0, vmax=4)
            axes[row, k + 1].set_title(f'{meth}\nIoU {iou:.2f}', fontsize=8.5)
    for ax in axes.ravel():
        clean(ax)
    fig.legend(handles=LEGEND, loc='lower center', ncol=4, bbox_to_anchor=(0.5, -0.01), frameon=False)
    fig.suptitle(f'One validation patch ({str(t.date)[:10]}) hidden by real Hanoi cloud of growing cover: high-AOD maps inside the gap '
                 '(single example; averages in Table 7)',
                 x=0.01, ha='left', fontsize=9, color=INK2)
    fig.tight_layout(rect=(0, 0.03, 1, 0.97))
    fig.savefig(FIG / 'fig_r4_real_cloud_levels.png'); plt.close(fig)


def r5_smoothing(px):
    g = px['Very heavy 90–99%']
    fig, axes = plt.subplots(1, 3, figsize=(12, 3.4), gridspec_kw=dict(width_ratios=[1.3, 1, 1]))
    bins = np.linspace(0, 1, 51)
    axes[0].hist(g.truth, bins, histtype='stepfilled', color=GRAY, label='Truth')
    for m, c in (('CAMS-anchored IDW', AQUA), ('U-Net fill (CAMS base)', '#8f5a1f')):
        axes[0].hist(g[m], bins, histtype='step', lw=2, color=c, label=m)
    axes[0].axvline(ev.THRESHOLD, color='#191919', ls='--', lw=1); axes[0].text(ev.THRESHOLD + 0.01, axes[0].get_ylim()[1] * 0.9, 'high', fontsize=8)
    axes[0].set_xlabel('AOD in the gap'); axes[0].set_ylabel('Pixels'); axes[0].legend(frameon=False, fontsize=8)
    axes[0].set_title('90–99% cloud: the U-Net squeezes the tails', loc='left')
    th = g.truth >= ev.THRESHOLD
    rows = []
    for m in ('CAMS-anchored IDW', 'U-Net fill', 'U-Net fill (CAMS base)'):
        p = g[m] >= ev.CUT[m]; tp = (p & th).sum()
        rows.append((m, tp / p.sum(), tp / th.sum(), p.mean(), np.abs(g[m] - g.truth).mean()))
    names = [r[0].replace(' (CAMS base)', '\n(CAMS base)').replace('CAMS-anchored IDW', 'CAMS-\nanchored IDW') for r in rows]
    cols = [AQUA, YELLOW, '#8f5a1f']
    x = np.arange(3)
    axes[1].bar(x - 0.2, [r[1] for r in rows], 0.38, color=cols, alpha=0.55, label='Precision')
    axes[1].bar(x + 0.2, [r[2] for r in rows], 0.38, color=cols, label='Recall')
    for k, r in enumerate(rows):
        axes[1].text(k - 0.2, r[1] + 0.01, f'{r[1]:.2f}', ha='center', fontsize=7.5); axes[1].text(k + 0.2, r[2] + 0.01, f'{r[2]:.2f}', ha='center', fontsize=7.5)
    axes[1].set_xticks(x, names, fontsize=7.5); axes[1].set_ylim(0.5, 0.8)
    axes[1].set_title('Precision (light) vs recall (dark)', loc='left')
    axes[2].bar(x, [r[4] for r in rows], 0.5, color=cols)
    for k, r in enumerate(rows):
        axes[2].text(k, r[4] + 0.0005, f'{r[4]:.4f}', ha='center', fontsize=7.5)
    axes[2].set_xticks(x, names, fontsize=7.5); axes[2].set_ylim(0.045, 0.056); axes[2].set_title('MAE (pooled pixels; lower is better)', loc='left')
    for ax in axes[1:]:
        ax.grid(axis='y', color='#eeeeee')
    fig.tight_layout()
    fig.savefig(FIG / 'fig_r5_smoothing.png'); plt.close(fig)


def r6_pm25():
    m = pd.read_csv(ROOT / 'data' / 'OpenAQ' / 'station_overpass.csv', parse_dates=['time'])
    v = m[(m.winter == '2023-24') & m.pm25.notna() & m.aod.notna()]
    h = pd.read_csv(ROOT / 'data' / 'OpenAQ' / 'pm25_hourly.csv.gz')
    h['t'] = pd.to_datetime(h.datetime, utc=True).dt.tz_localize(None)
    fig, axes = plt.subplots(1, 2, figsize=(11, 3.6), gridspec_kw=dict(width_ratios=[1, 1.4]))
    emb = v.location_id == 7441
    axes[0].scatter(v.aod[~emb], v.pm25[~emb], s=18, color=YELLOW, edgecolors='#191919', lw=0.3, label='Hanoi network')
    axes[0].scatter(v.aod[emb], v.pm25[emb], s=50, marker='*', color=ORANGE, edgecolors='#191919', lw=0.3, label='US Embassy')
    axes[0].set_xlabel('MAIAC AOD at station pixel (clear sky)'); axes[0].set_ylabel('PM2.5 (µg/m³, ±1 h)')
    axes[0].set_title('Winter 2023-24: Spearman r = −0.10 (n = 55)', loc='left'); axes[0].legend(frameon=False, fontsize=8)
    axes[0].grid(color='#eeeeee')
    d = h[h.t < '2024-07-01'].assign(day=lambda x: x.t.dt.floor('D'))
    daily = d.groupby('day').location_id.nunique()
    axes[1].fill_between(daily.index, daily.values, step='mid', color='#6aabf1')
    emb_days = d[d.location_id == 7441].day.unique()
    axes[1].plot(emb_days, np.full(len(emb_days), -1.2), '|', color=ORANGE, ms=6, label='US Embassy has data')
    axes[1].set_ylabel('Stations reporting'); axes[1].set_title('Few stations before late January 2024', loc='left')
    axes[1].legend(frameon=False, fontsize=8, loc='upper left'); axes[1].grid(axis='y', color='#eeeeee')
    fig.autofmt_xdate()
    fig.tight_layout()
    fig.savefig(FIG / 'fig_r6_pm25.png'); plt.close(fig)


def r7_station_cloud():
    p = pd.read_csv(HERE / 'results' / 'real_cloud_val_pairs.csv')
    o = p.iloc[(p.visible_share - 0.03).abs().argmin()]
    st = pd.read_csv(ROOT / 'data' / 'OpenAQ' / 'stations.csv').drop_duplicates('location_id').set_index('location_id').loc[o.location_id]
    f = int(o.frame); r0, c0 = int(np.clip(st.row - 32, 0, 136)), int(np.clip(st.col - 32, 0, 136))
    a = aod[f, r0:r0 + 64, c0:c0 + 64]; cl = cloud[f, r0:r0 + 64, c0:c0 + 64]; cw = cams[f, r0:r0 + 64, c0:c0 + 64]
    fig, axes = plt.subplots(1, 3, figsize=(10, 3.4))
    axes[0].imshow(np.where(cl, 1, np.where(np.isfinite(a), 2, 0)), cmap=ListedColormap(['#ffffff', '#9c9c9c', '#6aabf1']), vmin=0, vmax=2)
    axes[0].set_title(f'Real overpass {str(o.date)}: {1 - o.visible_share:.0%} hidden', loc='left')
    axes[1].imshow(cw, cmap=AOD, vmin=0.2, vmax=0.9); axes[1].set_title('CAMS forecast: the only field\nthat covers the gap', loc='left')
    axes[2].imshow(np.where(np.isfinite(a), a, np.nan), cmap=AOD, vmin=0.2, vmax=0.9)
    axes[2].set_title(f'Visible MAIAC AOD\n(nearest to station: {o.dist_km:.0f} km)', loc='left')
    for ax in axes:
        ax.plot(st.col - c0, st.row - r0, '*', color=ORANGE, ms=13, mec='#191919'); clean(ax)
    fig.suptitle(f'Station {st["name"]}: PM2.5 {o.pm25:.0f} µg/m³ at the overpass', x=0.01, ha='left', fontsize=9, color=INK2)
    fig.tight_layout()
    fig.savefig(FIG / 'fig_r7_station_cloud.png'); plt.close(fig)


if __name__ == '__main__':
    r1_stations(); r2_gap_simulation(); r3_occurrence(); r6_pm25(); r7_station_cloud()
    px, sc = scenario_cases()
    r4_real_levels(sc); r5_smoothing(px)
    print('saved r1-r7')
