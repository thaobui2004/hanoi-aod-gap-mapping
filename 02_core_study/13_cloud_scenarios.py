"""Realistic cloud scenarios (secondary analysis; rules fixed in frozen_config.json -> cloud_scenarios_rule).

    python 13_cloud_scenarios.py --split val                 # validation winter 2023-24
    python 13_cloud_scenarios.py --split test --open-test    # 19 Dec, after 10_evaluate_test.py

A  How often each cloud-cover level really occurs (64 x 64 windows of the Hanoi box, cloud flag only).
B  Real-shaped masks: the target patch is hidden with a real Hanoi cloud window from another date of the same
   winter, in three bins (0.20-0.65, 0.65-0.90, 0.90-0.99). All 8 methods, frozen cut-offs, scored like the
   main benchmark (10_evaluate_test.score).
C  Full cloud: every valid pixel hidden. Only non-spatial methods can run.
"""
from pathlib import Path
from datetime import date
import argparse, importlib.util

import numpy as np
import pandas as pd
import torch
from scipy.spatial import cKDTree

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
DATA, CAMS, W1, RES = ROOT / 'data' / 'Hanoi_AOD', ROOT / 'data' / 'CAMS', ROOT / '01_preliminary_analysis', HERE / 'results'
spec = importlib.util.spec_from_file_location('ev', HERE / '10_evaluate_test.py')
ev = importlib.util.module_from_spec(spec); spec.loader.exec_module(ev)
train, cases_mod = ev.train, ev.cases_mod
PATCH, SEED, MIN_GAP, MIN_VISIBLE = 64, 42, 50, 20
BINS = {'Real 20–65%': (0.20, 0.65), 'Heavy 65–90%': (0.65, 0.90), 'Very heavy 90–99%': (0.90, 0.99)}
FULL = ['CAMS raw', 'CAMS + previous offset', 'Time-based fill', 'Time else CAMS']
FULL_CUT = {'CAMS raw': 0.422, 'CAMS + previous offset': 0.422, 'Time-based fill': 0.392, 'Time else CAMS': 0.402}


def guard(args):
    for task, path in ev.CKPT.items():
        assert ev.sha16(path) == ev.FROZEN['checkpoint_sha256_16'][task], f'{task} checkpoint changed'
    if args.split == 'test':
        if not args.open_test or date.today() < ev.TEST_OPEN_DATE:
            raise SystemExit(f'Test scenarios need --open-test and a date on or after {ev.TEST_OPEN_DATE}.')
        if not (RES / 'test_opened.json').exists():
            raise SystemExit('Run 10_evaluate_test.py --split test --open-test first.')


def windows(cloud, frames_idx):
    """All 64 x 64 cloud windows (stride 32) of the given frames, with their cloud share."""
    out = []
    for f in frames_idx:
        for r in range(0, 200 - PATCH + 1, 32):
            for c in range(0, 200 - PATCH + 1, 32):
                out.append((f, r, c, cloud[f, r:r + PATCH, c:c + PATCH].mean()))
    return pd.DataFrame(out, columns=['frame', 'row', 'col', 'share'])


def occurrence(aod, cloud, winter_frames, winter):
    """Part A: cloud share among (cloud + valid) pixels, windows with at least half the pixels seen."""
    rows = []
    for f in winter_frames:
        for r in range(0, 200 - PATCH + 1, 32):
            for c in range(0, 200 - PATCH + 1, 32):
                v = np.isfinite(aod[f, r:r + PATCH, c:c + PATCH]); cc = cloud[f, r:r + PATCH, c:c + PATCH]
                if (v | cc).mean() > 0.5:
                    rows.append(cc.sum() / (v | cc).sum())
    x = np.array(rows)
    edges = [(0, 0.20, '< 20%'), (0.20, 0.65, '20–65% (main benchmark)'), (0.65, 0.90, '65–90%'),
             (0.90, 0.99, '90–99%'), (0.99, 1.01, '≥ 99%')]
    return pd.DataFrame([dict(winter=winter, cloud_share=lab, windows=int(((x >= a) & (x < b)).sum()),
                              share=float(((x >= a) & (x < b)).mean())) for a, b, lab in edges])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--split', choices=['val', 'test'], required=True)
    ap.add_argument('--open-test', action='store_true')
    args = ap.parse_args()
    guard(args)
    rng = np.random.default_rng(SEED)

    frames = pd.read_csv(DATA / 'frames.csv')
    times = pd.to_datetime(frames.utc).dt.tz_localize(None).values
    dates = times.astype('datetime64[D]')
    winter_of = np.where(times < np.datetime64('2024-07-01'), 'val', 'test')
    with np.load(DATA / 'hanoi.npz') as f:
        aod, cloud = f['aod'], f['cloud']
    with np.load(CAMS / 'cams_hanoi.npz') as f:
        cams_h = f['cams']
    wf = np.where(winter_of == args.split)[0]

    # A: occurrence (cloud flags only; no AOD values are scored).
    occ = occurrence(aod, cloud, wf, '2023-24' if args.split == 'val' else '2024-25')
    occ.round(4).to_csv(RES / f'scenario_{args.split}_occurrence.csv', index=False)
    print(occ.round(3).to_string(index=False))

    # Targets: the Stage 1 target patches of this split.
    cases = pd.read_csv(W1 / 'results' / 'cases.csv')
    tg = cases[cases.split == args.split].drop_duplicates(['frame', 'row', 'col'])[['frame', 'row', 'col', 'date']]
    tg = tg.reset_index(drop=True)
    win = windows(cloud, wf)

    # B: real-shaped masks.
    refs, cams, masks, meta = [], [], [], []
    for scen, (lo, hi) in BINS.items():
        pool = win[(win.share >= lo) & (win.share < hi)]
        for t in tg.itertuples():
            ok = pool[dates[pool.frame.values] != dates[t.frame]]
            ref = aod[t.frame, t.row:t.row + PATCH, t.col:t.col + PATCH]
            for k in rng.permutation(len(ok))[:20]:          # first donor that leaves a scorable case
                w = ok.iloc[k]
                wfr, wr, wc = int(w.frame), int(w.row), int(w.col)
                m = cloud[wfr, wr:wr + PATCH, wc:wc + PATCH]
                valid = np.isfinite(ref)
                if (valid & m).sum() >= MIN_GAP and (valid & ~m).sum() >= MIN_VISIBLE:
                    refs.append(ref); cams.append(cams_h[t.frame, t.row:t.row + PATCH, t.col:t.col + PATCH])
                    masks.append(m); meta.append(dict(scenario=scen, frame=t.frame, row=t.row, col=t.col,
                                                      date=t.date[:10], mask_share=float(w.share)))
                    break
    refs, cams, masks, meta = np.stack(refs), np.stack(cams), np.stack(masks), pd.DataFrame(meta)
    keep, idw, dist = cases_mod.build(refs, cams, np.arange(len(refs)), np.arange(len(refs)), masks)
    assert len(keep) == len(refs)
    ds = train.Samples(refs, cams, masks, np.arange(len(refs)), np.arange(len(refs)), idw, dist, augment=False)
    ds_a = train.Samples(refs, cams, masks, np.arange(len(refs)), np.arange(len(refs)),
                         ev.anchored_stack(refs, cams, masks, np.arange(len(refs))), dist, augment=False) if ev.ANCH else None
    device = 'cuda' if torch.cuda.is_available() else 'mps' if torch.backends.mps.is_available() else 'cpu'
    models = {}
    for task, path in ev.CKPT.items():
        net = train.UNet(base=ev.FROZEN['unet_config']['base']).to(device)
        net.load_state_dict(torch.load(path, map_location=device)); models[task] = net.eval()
    rows = []
    with torch.no_grad():
        for i, c in enumerate(meta.itertuples()):
            x, _ = ds[i]; xb = x[None].to(device)
            ref = np.nan_to_num(refs[i]); valid = np.isfinite(refs[i])
            visible, gap = valid & ~masks[i], valid & masks[i]
            d, k = cKDTree(np.argwhere(visible)).query(np.argwhere(gap), k=8)
            w = 1.0 / d ** 2
            idw_gap = idw[i].astype('float32')[gap]
            temporal = ev.temporal_fill(aod, times, dates, c.frame, c.row, c.col, gap, ev.W1CFG['time_window_days'])
            offset = (ref[visible] - cams[i][visible]).mean()
            rows.append(pd.DataFrame({
                'scenario': c.scenario, 'date': c.date, 'case': i, 'dist': dist[i][gap], 'truth': ref[gap],
                'Nearest neighbour': ref[visible][k[:, 0]], 'IDW': idw_gap, 'Time-based fill': temporal,
                'Time + IDW': np.where(np.isfinite(temporal), temporal, idw_gap), 'CAMS + offset': cams[i][gap] + offset,
                'CAMS-anchored IDW': cams[i][gap] + (w * (ref - cams[i])[visible][k]).sum(1) / w.sum(1),
                'U-Net fill': (x[2] + models['fill'](xb)[0].cpu()).numpy()[gap],
                'U-Net segment': torch.sigmoid(models['segment'](xb)[0]).cpu().numpy()[gap]}
                | ({'U-Net fill (heavy)': (x[2] + models['fill_heavy'](xb)[0].cpu()).numpy()[gap]} if ev.HEAVY else {})
                | ({'U-Net fill (CAMS base)': (ds_a[i][0][2] + models['fill_anchored'](ds_a[i][0][None].to(device))[0].cpu()
                                               ).numpy()[gap]} if ev.ANCH else {})))
    px = pd.concat(rows, ignore_index=True)
    tables, pairs, per_dates = [], [], []
    for scen, g in px.groupby('scenario', sort=False):
        pdt, t, d = ev.score(g.drop(columns='scenario').copy())
        pdt.insert(0, 'scenario', scen); per_dates.append(pdt)
        t.insert(0, 'scenario', scen); d.insert(0, 'scenario', scen)
        t.insert(3, 'cases', int(meta.scenario.eq(scen).sum()))
        tables.append(t); pairs.append(d)
    tables, pairs = pd.concat(tables), pd.concat(pairs)
    pd.concat(per_dates).to_csv(RES / f'scenario_{args.split}_per_date.csv', index=False)
    tables.round(4).to_csv(RES / f'scenario_{args.split}_results.csv', index=False)
    pairs.round(4).to_csv(RES / f'scenario_{args.split}_paired.csv', index=False)
    show = tables[tables.stratum == 'All']
    print('\nB: real-shaped masks, all distances')
    print(show.pivot(index='method', columns='scenario', values='iou_tuned')[list(BINS)].round(3).to_string())
    print(show.pivot(index='method', columns='scenario', values='mae')[list(BINS)].round(4).to_string())
    print(meta.groupby('scenario').agg(cases=('frame', 'size'), dates=('date', 'nunique'),
                                       mask_share=('mask_share', 'median')).to_string())

    # C: full cloud (every valid pixel of the target patch hidden).
    rows = []
    for t in tg.itertuples():
        ref = aod[t.frame, t.row:t.row + PATCH, t.col:t.col + PATCH]; valid = np.isfinite(ref)
        cw = cams_h[t.frame, t.row:t.row + PATCH, t.col:t.col + PATCH]
        prev = np.where((times < times[t.frame]) & (times >= times[t.frame] - np.timedelta64(72, 'h')))[0]
        offset, lag = 0.0, np.nan
        for p in prev[np.argsort(times[prev])[::-1]]:
            a = aod[p, t.row:t.row + PATCH, t.col:t.col + PATCH]; v = np.isfinite(a)
            if v.sum() >= MIN_VISIBLE:
                offset = float((a[v] - cams_h[p, t.row:t.row + PATCH, t.col:t.col + PATCH][v]).mean())
                lag = float((times[t.frame] - times[p]) / np.timedelta64(1, 'h'))
                break
        temporal = ev.temporal_fill(aod, times, dates, t.frame, t.row, t.col, valid, ev.W1CFG['time_window_days'])
        cprev = cw[valid] + offset
        rows.append(pd.DataFrame({'date': t.date[:10], 'truth': ref[valid], 'CAMS raw': cw[valid],
                                  'CAMS + previous offset': cprev, 'Time-based fill': temporal,
                                  'Time else CAMS': np.where(np.isfinite(temporal), temporal, cprev), 'offset_lag_h': lag}))
    full = pd.concat(rows, ignore_index=True)
    boot_rng = np.random.default_rng(SEED)
    def boot(a):
        a = np.asarray(a, float); a = a[np.isfinite(a)]
        b = [a[boot_rng.integers(len(a), size=len(a))].mean() for _ in range(2000)]
        return a.mean(), np.percentile(b, 2.5), np.percentile(b, 97.5)
    per = []
    for d_, g in full.groupby('date'):
        th = (g.truth >= ev.THRESHOLD).values; rec = dict(date=d_)
        for m in FULL:
            s = g[m].values; has = np.isfinite(s)
            rec[f'mae|{m}'] = np.abs(s[has] - g.truth.values[has]).mean() if has.any() else np.nan
            rec[f'coverage|{m}'] = has.mean()
            rec[f'iou_tuned|{m}'] = ev.iou(th, has & (s >= FULL_CUT[m]))
        per.append(rec)
    per = pd.DataFrame(per)
    ct = []
    for m in FULL:
        rec = dict(scenario='Full cloud 100%', method=m, cutoff=FULL_CUT[m], dates=len(per))
        for metric in ('mae', 'coverage', 'iou_tuned'):
            rec[metric], rec[f'{metric}_lo'], rec[f'{metric}_hi'] = boot(per[f'{metric}|{m}'])
        if m != 'CAMS raw':
            for metric in ('mae', 'iou_tuned'):
                mean, lo, hi = boot(per[f'{metric}|{m}'] - per[f'{metric}|CAMS raw'])
                if metric == 'mae':
                    lo, hi, mean = -hi, -lo, -mean          # positive = better
                rec[f'{metric}_gain_vs_CAMS_raw'] = mean
                rec[f'{metric}_verdict'] = 'better' if lo > 0 else 'worse' if hi < 0 else 'tie'
        ct.append(rec)
    ct = pd.DataFrame(ct)
    ct.round(4).to_csv(RES / f'scenario_{args.split}_full_cloud.csv', index=False)
    print(f'\nC: full cloud ({len(tg)} target patches, {len(per)} dates; previous offset found for '
          f'{full.groupby("date").offset_lag_h.first().notna().mean():.0%} of dates)')
    print(ct[['method', 'mae', 'mae_lo', 'mae_hi', 'coverage', 'iou_tuned', 'iou_tuned_lo', 'iou_tuned_hi',
              'mae_verdict', 'iou_tuned_verdict']].round(3).to_string(index=False))


if __name__ == '__main__':
    main()
