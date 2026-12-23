"""Real-cloud check with PM2.5 stations, following the pre-set rule in frozen_config.json.

    python 12_real_cloud_check.py --winter 2023-24                 # development run (validation winter)
    python 12_real_cloud_check.py --winter 2024-25 --open-test     # 19 Dec, after 10_evaluate_test.py

Step 1 (gate): Spearman r between station PM2.5 (mean within +/-1 h of the overpass) and retrieved MAIAC AOD
        at the station pixel on clear overpasses, all stations pooled, 95% bootstrap CI over dates.
Step 2: on overpasses with REAL cloud over the station (cloud flag set, no AOD), every method fills the
        station pixel from the visible pixels of a 64 x 64 window around it. Spearman r of each method's
        value with PM2.5, and the paired difference against IDW (bootstrap over dates).
Rule: step 2 counts as a result only if the gate passes (r >= 0.3 and CI above 0). In the development run
step 2 is computed anyway, labelled exploratory, to test the code.
Needs data/OpenAQ from 11_openaq_stations.py.
"""
from pathlib import Path
from datetime import date
import argparse, json, importlib.util

import numpy as np
import pandas as pd
import torch
from scipy.spatial import cKDTree
from scipy.stats import spearmanr

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
DATA, CAMS, OAQ, RES = ROOT / 'data' / 'Hanoi_AOD', ROOT / 'data' / 'CAMS', ROOT / 'data' / 'OpenAQ', HERE / 'results'


def load_module(name, file):
    spec = importlib.util.spec_from_file_location(name, HERE / file)
    mod = importlib.util.module_from_spec(spec); spec.loader.exec_module(mod)
    return mod


ev = load_module('ev', '10_evaluate_test.py')          # frozen config, checkpoints, temporal fill, guards
train, cases_mod = ev.train, ev.cases_mod
PATCH, MIN_VISIBLE, SEED, GATE_R = 64, 20, 42, 0.3
anch_base = ev.anch_mod.anchored_base
METHODS = ['Nearest neighbour', 'IDW', 'Time-based fill', 'Time + IDW', 'CAMS + offset', 'CAMS-anchored IDW',
           'U-Net fill', 'U-Net segment'] + (['U-Net fill (heavy)'] if ev.HEAVY else []) + \
          (['U-Net fill (CAMS base)'] if ev.ANCH else [])


def guard(args):
    if args.winter == '2023-24':
        return
    if not args.open_test or date.today() < ev.TEST_OPEN_DATE:
        raise SystemExit(f'Winter 2024-25 is test data: needs --open-test and a date on or after {ev.TEST_OPEN_DATE}.')
    if not (RES / 'test_opened.json').exists():
        raise SystemExit('Run 10_evaluate_test.py --split test --open-test first.')


def boot_r(df, cols, n=2000):
    """Spearman r per column on pooled pairs, 95% CI by resampling dates."""
    rng = np.random.default_rng(SEED)
    groups = [g for _, g in df.groupby('date')]
    est = {c: spearmanr(df[c], df.pm25).statistic for c in cols}
    samples = {c: [] for c in cols}
    for _ in range(n):
        b = pd.concat([groups[k] for k in rng.integers(len(groups), size=len(groups))])
        for c in cols:
            samples[c].append(spearmanr(b[c], b.pm25).statistic)
    return est, {c: np.array(v) for c, v in samples.items()}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--winter', choices=['2023-24', '2024-25'], required=True)
    ap.add_argument('--open-test', action='store_true')
    args = ap.parse_args()
    guard(args)
    for task, path in ev.CKPT.items():
        assert ev.sha16(path) == ev.FROZEN['checkpoint_sha256_16'][task], f'{task} checkpoint changed'

    frames = pd.read_csv(DATA / 'frames.csv')
    times = pd.to_datetime(frames.utc).dt.tz_localize(None).values
    dates = times.astype('datetime64[D]')
    with np.load(DATA / 'hanoi.npz') as f:
        aod, cloud = f['aod'], f['cloud']
    with np.load(CAMS / 'cams_hanoi.npz') as f:
        cams = f['cams']
    st = pd.read_csv(OAQ / 'stations.csv').drop_duplicates('location_id').set_index('location_id')
    m = pd.read_csv(OAQ / 'station_overpass.csv', parse_dates=['time'])
    m = m[(m.winter == args.winter) & m.pm25.notna()].copy()
    m['row'], m['col'] = st.loc[m.location_id, 'row'].values, st.loc[m.location_id, 'col'].values
    m['date'] = m.time.dt.strftime('%Y-%m-%d')
    m['aod_obs'] = aod[m.frame, m.row, m.col]
    m['cloud_now'] = cloud[m.frame, m.row, m.col]

    # Step 1: the gate.
    clear = m[np.isfinite(m.aod_obs)]
    r, s = boot_r(clear.rename(columns={'aod_obs': 'AOD'}), ['AOD'])
    g_lo, g_hi = np.nanpercentile(s['AOD'], [2.5, 97.5])
    gate = bool(r['AOD'] >= GATE_R and g_lo > 0)
    print(f'{args.winter} gate: clear-sky AOD vs PM2.5 r = {r["AOD"]:.3f} [{g_lo:.3f}, {g_hi:.3f}], '
          f'n = {len(clear)} pairs on {clear.date.nunique()} dates -> {"PASS" if gate else "FAIL"}')

    # Step 2: fill the station pixel under real cloud.
    device = 'cuda' if torch.cuda.is_available() else 'mps' if torch.backends.mps.is_available() else 'cpu'
    models = {}
    for task, path in ev.CKPT.items():
        net = train.UNet(base=ev.FROZEN['unet_config']['base']).to(device)
        net.load_state_dict(torch.load(path, map_location=device))
        models[task] = net.eval()
    natural = m[m.cloud_now & ~np.isfinite(m.aod_obs)]
    rows = []
    with torch.no_grad():
        for o in natural.itertuples():
            r0, c0 = int(np.clip(o.row - PATCH // 2, 0, 200 - PATCH)), int(np.clip(o.col - PATCH // 2, 0, 200 - PATCH))
            ref = aod[o.frame, r0:r0 + PATCH, c0:c0 + PATCH]
            cw = cams[o.frame, r0:r0 + PATCH, c0:c0 + PATCH]
            visible = np.isfinite(ref)
            if visible.sum() < MIN_VISIBLE:
                continue
            pr, pc = o.row - r0, o.col - c0
            ref0 = np.nan_to_num(ref)
            idw, dist = cases_mod.idw_and_distance(ref0, visible)
            idw = idw.astype('float16').astype('float32')
            offset = (ref0[visible] - cw[visible]).mean()
            x = torch.from_numpy(np.stack([np.where(visible, ref0, 0), visible, idw, cw + offset,
                                           np.minimum(dist, 255) / 64.0]).astype('float32'))[None].to(device)
            fill = (x[0, 2] + models['fill'](x)[0]).cpu().numpy()
            prob = torch.sigmoid(models['segment'](x)[0]).cpu().numpy()
            heavy = (x[0, 2] + models['fill_heavy'](x)[0]).cpu().numpy() if ev.HEAVY else None
            if ev.ANCH:
                xa = x.clone(); xa[0, 2] = torch.from_numpy(anch_base(ref, cw, visible).astype('float32')).to(device)
                cbase = (xa[0, 2] + models['fill_anchored'](xa)[0]).cpu().numpy()
            d, k = cKDTree(np.argwhere(visible)).query([[pr, pc]], k=8)
            w = 1.0 / d[0] ** 2
            resid = (ref0 - cw)[visible][k[0]]
            here = np.zeros((PATCH, PATCH), bool); here[pr, pc] = True
            temporal = ev.temporal_fill(aod, times, dates, o.frame, r0, c0, here, ev.W1CFG['time_window_days'])[0]
            rows.append(dict(date=o.date, location_id=o.location_id, frame=o.frame, pm25=o.pm25, dist_km=float(dist[pr, pc]),
                             visible_share=float(visible.mean()),
                             **{'Nearest neighbour': ref0[visible][k[0][0]], 'IDW': idw[pr, pc],
                                'Time-based fill': temporal, 'Time + IDW': temporal if np.isfinite(temporal) else idw[pr, pc],
                                'CAMS + offset': cw[pr, pc] + offset,
                                'CAMS-anchored IDW': cw[pr, pc] + (w * resid).sum() / w.sum(),
                                'U-Net fill': fill[pr, pc], 'U-Net segment': prob[pr, pc]},
                             **({'U-Net fill (heavy)': heavy[pr, pc]} if ev.HEAVY else {}),
                             **({'U-Net fill (CAMS base)': cbase[pr, pc]} if ev.ANCH else {})))
    nat = pd.DataFrame(rows)
    tag = 'val' if args.winter == '2023-24' else 'test'
    nat.to_csv(RES / f'real_cloud_{tag}_pairs.csv', index=False)
    print(f'natural-gap pairs: {len(nat)} on {nat.date.nunique()} dates '
          f'(median distance to visible {nat.dist_km.median():.0f} km, median visible share {nat.visible_share.median():.2f})')

    full = nat.dropna(subset=METHODS[:2] + METHODS[3:])          # time-based fill can be missing
    est, samp = boot_r(full, [c for c in METHODS if c != 'Time-based fill'])
    tb = nat.dropna(subset=['Time-based fill'])
    est_tb, samp_tb = boot_r(tb, ['Time-based fill'])
    est |= est_tb; samp |= samp_tb
    out = []
    for c in METHODS:
        lo, hi = np.nanpercentile(samp[c], [2.5, 97.5])
        rec = dict(method=c, n=len(tb) if c == 'Time-based fill' else len(full), spearman_r=est[c], lo=lo, hi=hi)
        if c not in ('IDW', 'Time-based fill'):
            dlo, dhi = np.nanpercentile(samp[c] - samp['IDW'], [2.5, 97.5])
            rec |= dict(diff_vs_IDW=est[c] - est['IDW'], diff_lo=dlo, diff_hi=dhi,
                        verdict='better' if dlo > 0 else 'worse' if dhi < 0 else 'tie')
        out.append(rec)
    out = pd.DataFrame(out)
    status = 'result' if gate else ('exploratory (gate failed)' if tag == 'val' else 'not reported: gate failed (limitation)')
    out.insert(0, 'status', status)
    out.round(4).to_csv(RES / f'real_cloud_{tag}.csv', index=False)
    (RES / f'real_cloud_{tag}_gate.json').write_text(json.dumps(dict(
        winter=args.winter, r=round(float(r['AOD']), 4), lo=round(float(g_lo), 4), hi=round(float(g_hi), 4),
        n_pairs=int(len(clear)), n_dates=int(clear.date.nunique()), gate_passed=gate, rule=ev.FROZEN.get('real_cloud_check_rule'))))
    print(f'\nStep 2 ({status}): Spearman r of filled value with PM2.5 under real cloud')
    print(out.round(3).to_string(index=False))


if __name__ == '__main__':
    main()
