"""Real-cloud scenarios with the v2 fold models (addendum A2, docs/27; rule logged before any result).

A  occurrence of cloud-share bins (cloud flags only), all 5 winters
B  real-shaped masks (same-winter Hanoi cloud windows, other dates) in 3 bins, held-out winter of each fold,
   seed-42 fold U-Nets + baselines, fold cut-offs from results/eval/<fold>_cutoffs.json (no new tuning)
C  full cloud: CAMS raw, CAMS + previous offset (<= 72 h, >= 20 valid pixels), "everything is high"
Outputs: results/realcloud_v2_{occurrence,per_date,results,paired,full_cloud}.csv
"""
from pathlib import Path
import importlib.util, json, sys

import numpy as np
import pandas as pd
import torch

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import v2lib  # noqa: E402

ROOT, DER, RES = v2lib.ROOT, v2lib.DER, HERE / 'results'
SUF = ''
P, SEED, MIN_GAP, MIN_VIS, STRIDE = 64, 42, 50, 20, 32
BINS = {'Real 20–65%': (0.20, 0.65), 'Heavy 65–90%': (0.65, 0.90), 'Very heavy 90–99%': (0.90, 0.99)}
UNET = {'U-Net fill': ('fill', 'idw', False), 'U-Net segment': ('segment', 'idw', False),
        'U-Net fill (CAMS base)': ('fill_cams', 'anchored', False), 'U-Net fill + time': ('fill_time', 'idw', True)}


def module(name, file):
    spec = importlib.util.spec_from_file_location(name, file)
    m = importlib.util.module_from_spec(spec); spec.loader.exec_module(m); return m


c4 = module('c4', ROOT / 'week2_aod_pipeline' / '04_build_cases.py')
c4c = module('c4c', ROOT / 'week2_aod_pipeline' / '04c_build_anchored_cases.py')
summ = module('summ', HERE / '09_summarise.py')


def load_winter(w):
    with np.load(DER / f'hanoi_{w}.npz') as d:
        aod, cloud = d['aod'], d['cloud']
    with np.load(DER / f'cams_hanoi_{w}.npz') as d:
        cams = d['cams']
    frames = pd.read_csv(DER / f'frames_{w}.csv')
    times = pd.to_datetime(frames.utc).dt.tz_localize(None).values
    return aod, cloud, cams, frames, times, v2lib.frame_dates(w)


def occurrence(aod, cloud, w):
    x = []
    for f in range(len(aod)):
        for r in range(0, 200 - P + 1, STRIDE):
            for c in range(0, 200 - P + 1, STRIDE):
                v = np.isfinite(aod[f, r:r + P, c:c + P]); cc = cloud[f, r:r + P, c:c + P]
                if (v | cc).mean() > 0.5:
                    x.append(cc.sum() / (v | cc).sum())
    x = np.array(x)
    edges = [(0, 0.20, '< 20%'), (0.20, 0.65, '20–65% (main benchmark)'), (0.65, 0.90, '65–90%'),
             (0.90, 0.99, '90–99%'), (0.99, 1.01, '≥ 99%')]
    return pd.DataFrame([dict(winter=w, cloud_share=lab, windows=int(((x >= a) & (x < b)).sum()),
                              share=float(((x >= a) & (x < b)).mean())) for a, b, lab in edges])


def sums(t, p, thr, cut, tag, r):
    th, ph = t >= thr, p >= cut
    r[f'tp_{tag}'], r[f'fp_{tag}'], r[f'fn_{tag}'] = int((th & ph).sum()), int((~th & ph).sum()), int((th & ~ph).sum())


def scenario_cases(w, aod, cloud, cams, dates, rng, limit=None):
    with np.load(DER / f'box_{w}.npz') as d:
        sel = d['split'] == 'eval'
        tg = pd.DataFrame(dict(frame=d['frame'][sel], row=d['row'][sel], col=d['col'][sel])).drop_duplicates()
    tg = tg.sort_values(['frame', 'row', 'col']).reset_index(drop=True)[:limit]
    win = pd.DataFrame([(f, r, c, cloud[f, r:r + P, c:c + P].mean()) for f in range(len(aod))
                        for r in range(0, 200 - P + 1, STRIDE) for c in range(0, 200 - P + 1, STRIDE)],
                       columns=['frame', 'row', 'col', 'share'])
    out = []
    for scen, (lo, hi) in BINS.items():
        pool = win[(win.share >= lo) & (win.share < hi)]
        for t in tg.itertuples():
            ok = pool[dates[pool.frame.values] != dates[t.frame]]
            ref = aod[t.frame, t.row:t.row + P, t.col:t.col + P]; valid = np.isfinite(ref)
            for k in rng.permutation(len(ok))[:20]:
                m_ = ok.iloc[k]
                m = cloud[int(m_.frame), int(m_.row):int(m_.row) + P, int(m_.col):int(m_.col) + P]
                vis, gap = valid & ~m, valid & m
                if gap.sum() >= MIN_GAP and vis.sum() >= MIN_VIS:
                    cw = cams[t.frame, t.row:t.row + P, t.col:t.col + P]
                    fi, dd = c4.idw_and_distance(np.nan_to_num(ref), vis)
                    out.append(dict(scenario=scen, frame=t.frame, row=t.row, col=t.col, date=dates[t.frame],
                                    mask_share=float(m_.share), ref=ref, cams=cw, mask=m, idw=fi.astype('float32'),
                                    anchored=c4c.anchored_base(ref, cw, vis).astype('float32'),
                                    dist=np.minimum(dd, 255).astype('uint8')))
                    break
    return tg, out


def part_b(w, fold, cases, aod, frames, cut, thr, device):
    pf, nf = v2lib.nbr.neighbour_frames(frames)
    empty = np.full((P, P), np.nan, dtype='float32')
    crop = lambda f, c: aod[f, c['row']:c['row'] + P, c['col']:c['col'] + P] if f >= 0 else empty
    refs = np.stack([c['ref'] for c in cases]); cams = np.stack([c['cams'] for c in cases])
    masks = np.stack([c['mask'] for c in cases]); dist = np.stack([c['dist'] for c in cases])
    prev = np.stack([crop(pf[c['frame']], c) for c in cases]); nxt = np.stack([crop(nf[c['frame']], c) for c in cases])
    idx = np.arange(len(cases))
    pred = {}
    for m, (ck, base, time_input) in UNET.items():
        ds = v2lib.Cases(refs, cams, prev, nxt, idx, masks, np.stack([c[base] for c in cases]), dist, time_input, False)
        net = v2lib.v1.UNet(cin=9 if time_input else 5, base=v2lib.v1.CONFIG['base']).to(device)
        net.load_state_dict(torch.load(HERE / 'checkpoints' / f'{fold}_{ck}.pt', map_location=device)); net.eval()
        outs = []
        with torch.no_grad():
            for x, _ in torch.utils.data.DataLoader(ds, batch_size=128, shuffle=False):
                r = net(x.to(device)).cpu().numpy()
                outs.append(1 / (1 + np.exp(-r)) if m == 'U-Net segment' else x[:, 2].numpy() + r)
        pred[m] = np.concatenate(outs)
    rows = []
    for i, c in enumerate(cases):
        valid = np.isfinite(c['ref']); vis, gap = valid & ~c['mask'], valid & c['mask']
        t = c['ref'][gap]; ref0 = np.nan_to_num(c['ref'])
        off = (ref0[vis] - c['cams'][vis]).mean()
        vals = {'IDW': c['idw'][gap], 'CAMS + offset': (c['cams'] + off)[gap], 'CAMS-anchored IDW': c['anchored'][gap]}
        vals |= {m: pred[m][i][gap] for m in UNET}
        for m, p in vals.items():
            r = dict(scenario=c['scenario'], winter=w, date=c['date'], method=m, n=len(t))
            sums(t, p, thr, 0.5 if m == 'U-Net segment' else thr, 'fixed', r)
            sums(t, p, thr, cut[m], 'tuned', r)
            if m != 'U-Net segment':
                r['abs_err'] = float(np.abs(p - t).sum())
            rows.append(r)
    return pd.DataFrame(rows)


def part_c(w, tg, aod, cams, times, dates, cut, thr):
    rows = []
    for t in tg.itertuples():
        ref = aod[t.frame, t.row:t.row + P, t.col:t.col + P]; valid = np.isfinite(ref); tr = ref[valid]
        cw = cams[t.frame, t.row:t.row + P, t.col:t.col + P]
        prev = np.where((times < times[t.frame]) & (times >= times[t.frame] - np.timedelta64(72, 'h')))[0]
        offset = 0.0
        for p in prev[np.argsort(times[prev])[::-1]]:
            a = aod[p, t.row:t.row + P, t.col:t.col + P]; v = np.isfinite(a)
            if v.sum() >= MIN_VIS:
                offset = float((a[v] - cams[p, t.row:t.row + P, t.col:t.col + P][v]).mean()); break
        for m, p, co in (('CAMS raw', cw[valid], cut), ('CAMS + previous offset', cw[valid] + offset, cut),
                         ('Everything is high', np.full(len(tr), np.inf), -np.inf)):
            r = dict(scenario='Full cloud 100%', winter=w, date=dates[t.frame], method=m, n=len(tr))
            sums(tr, p, thr, co, 'tuned', r); sums(tr, p, thr, thr if m != 'Everything is high' else -np.inf, 'fixed', r)
            if m != 'Everything is high':
                r['abs_err'] = float(np.abs(p - tr).sum())
            rows.append(r)
    return pd.DataFrame(rows)


def score(df, pairs):
    d = summ.per_date(df.groupby(['scenario', 'winter', 'date', 'method'], as_index=False).sum(numeric_only=True))
    d['scenario'] = df.groupby(['scenario', 'winter', 'date', 'method'], as_index=False).sum(numeric_only=True)['scenario']
    d.loc[d.method == 'Everything is high', 'mae'] = np.nan
    rng = np.random.default_rng(SEED); res, pr = [], []
    for scen, g0 in d.groupby('scenario', sort=False):
        for m, g in g0.groupby('method'):
            r = dict(scenario=scen, method=m, dates=g.date.nunique())
            for k in ('mae', 'iou_fixed', 'iou_tuned'):
                r[k], r[f'{k}_lo'], r[f'{k}_hi'], _ = summ.boot(g[k].to_numpy(dtype=float), rng)
            for w, gw in g.groupby('winter'):
                r[f'iou_tuned_{w}'] = gw.iou_tuned.mean()
            res.append(r)
        wide = {k: g0.pivot_table(index=['winter', 'date'], columns='method', values=k) for k in ('mae', 'iou_tuned')}
        for a, b in pairs:
            for k, wd in wide.items():
                if a in wd and b in wd:
                    m_, lo, hi, n = summ.boot((wd[a] - wd[b]).to_numpy(dtype=float), rng)
                    pr.append(dict(scenario=scen, a=a, b=b, metric=k, diff=m_, lo=lo, hi=hi, dates=n,
                                   verdict=summ.verdict(k, lo, hi)))
    return d, pd.DataFrame(res), pd.DataFrame(pr)


def main():
    global SUF
    quick = '--quick' in sys.argv            # code test only: 1 winter, 40 targets, CPU, outputs *_quick (deleted)
    device = 'cpu' if quick else 'cuda' if torch.cuda.is_available() else 'mps' if torch.backends.mps.is_available() else 'cpu'
    SUF = '_quick' if quick else ''
    occ, b_rows, c_rows, n_cases = [], [], [], []
    for w in (['2023_2024'] if quick else v2lib.DEV + [v2lib.SECOND_LOOK]):
        aod, cloud, cams, frames, times, dates = load_winter(w)
        occ.append(occurrence(aod, cloud, w))
        if w == v2lib.SECOND_LOOK:
            continue                                   # A only: 2024-25 is not scored (A2)
        fold = f'hold{w}'
        cf = json.loads((RES / 'eval' / f'{fold}_cutoffs.json').read_text())
        thr, cut = cf['threshold'], cf['tuned']
        tg, cases = scenario_cases(w, aod, cloud, cams, dates, np.random.default_rng(SEED), 40 if quick else None)
        b_rows.append(part_b(w, fold, cases, aod, frames, cut, thr, device))
        c_rows.append(part_c(w, tg, aod, cams, times, dates, cut['CAMS + offset'], thr))
        n_cases.append(pd.DataFrame([dict(winter=w, scenario=c['scenario'], mask_share=c['mask_share']) for c in cases]))
        print(f'{w}: threshold {thr:.3f}, targets {len(tg)}, scenario cases {len(cases)}', flush=True)
        del aod, cloud, cams
    occ = pd.concat(occ); occ.round(4).to_csv(RES / f'realcloud_v2{SUF}_occurrence.csv', index=False)
    print(occ.pivot(index='cloud_share', columns='winter', values='share').round(3).to_string())
    pairs = [('U-Net fill', 'IDW'), ('U-Net fill (CAMS base)', 'IDW'), ('CAMS-anchored IDW', 'IDW'),
             ('U-Net fill', 'U-Net segment'), ('U-Net fill + time', 'U-Net fill'),
             ('CAMS + previous offset', 'CAMS raw'), ('CAMS raw', 'Everything is high'),
             ('CAMS + previous offset', 'Everything is high')]
    d, res, pr = score(pd.concat(b_rows + c_rows, ignore_index=True), pairs)
    d.to_csv(RES / f'realcloud_v2{SUF}_per_date.csv', index=False)
    res.round(4).to_csv(RES / f'realcloud_v2{SUF}_results.csv', index=False)
    pr.round(4).to_csv(RES / f'realcloud_v2{SUF}_paired.csv', index=False)
    nc = pd.concat(n_cases).groupby(['scenario', 'winter']).agg(cases=('mask_share', 'size'), median_share=('mask_share', 'median'))
    nc.to_csv(RES / f'realcloud_v2{SUF}_cases.csv')
    print(res.pivot(index='method', columns='scenario', values='iou_tuned').round(3).to_string())
    print(pr[pr.metric == 'iou_tuned'].round(4).to_string(index=False))


if __name__ == '__main__':
    main()
