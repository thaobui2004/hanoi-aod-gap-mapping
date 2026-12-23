"""Final evaluation of every method with the FROZEN settings. Run once on the test set (19 Dec).

    python 10_evaluate_test.py --split val                 # dry run: must reproduce the validation numbers
    python 10_evaluate_test.py --split test --open-test    # the one test run (refuses before 19 Dec 2026)

Methods (8): nearest neighbour, IDW, time-based fill, time + IDW (Stage 1 baselines), CAMS + offset,
CAMS-anchored IDW, U-Net fill (then threshold) and U-Net segment (checkpoint from frozen_config.json).
Nothing is tuned here: cut-offs come from frozen_config.json (Stage 2 methods) and preliminary_config.json
(Stage 1 baselines), and the checkpoints must match the frozen SHA-256 prefixes.
Scores (hidden valid pixels only, pooled within each date, dates averaged, 95% bootstrap CI over dates):
MAE, IoU at the fixed threshold, IoU with the tuned cut-off, tolerance-band IoU (±0.05 ignored),
IoU at threshold C (0.534, robustness), by distance stratum and overall; per-date paired differences
against IDW and segment minus fill, with the pre-set verdict rule (CI above 0 / below 0 / tie).
The test run writes results/test_opened.json and will not run a second time unless --rerun-reason is given.
"""
from pathlib import Path
from datetime import date, datetime, timezone
import argparse, hashlib, json, subprocess, importlib.util

import numpy as np
import pandas as pd
import torch
from scipy.spatial import cKDTree

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
DATA, CAMS, W1 = ROOT / 'data' / 'Hanoi_AOD', ROOT / 'data' / 'CAMS', ROOT / '01_preliminary_analysis'
RES = HERE / 'results'


def load_module(name, file):
    spec = importlib.util.spec_from_file_location(name, HERE / file)
    mod = importlib.util.module_from_spec(spec); spec.loader.exec_module(mod)
    return mod


train = load_module('train', '05_train_unet.py')
cases_mod = load_module('cases', '04_build_cases.py')

FROZEN = json.loads((HERE / 'frozen_config.json').read_text())
W1CFG = json.loads((W1 / 'splits' / 'preliminary_config.json').read_text())
THRESHOLD, BAND, SEED, PATCH = FROZEN['threshold'], FROZEN['tolerance_band'], 42, 64
THRESHOLD_C = W1CFG['threshold_sensitivity']
TEST_OPEN_DATE = date(2026, 12, 19)          # moved from 24 Dec to 19 Dec by team decision on 18 Dec
STRATA = [(a, b, f'{a}–{b} km' if b < 999 else f'> {a} km') for a, b in FROZEN['strata_km']]
HEAVY = 'fill_heavy' in FROZEN['checkpoint_sha256_16']       # option D model, an extra method once frozen
FILL = ['Nearest neighbour', 'IDW', 'Time-based fill', 'Time + IDW', 'CAMS + offset', 'CAMS-anchored IDW', 'U-Net fill'] + \
       (['U-Net fill (heavy)'] if HEAVY else [])
ANCH = 'fill_anchored' in FROZEN['checkpoint_sha256_16']    # CAMS-base model (doc 20), extra method once frozen
FILL += ['U-Net fill (CAMS base)'] if ANCH else []
ALL = FILL + ['U-Net segment']
W1NAMES = {'Nearest neighbour': 'Nearest neighbour', 'IDW': 'Inverse distance (IDW)',
           'Time-based fill': 'Time-based fill', 'Time + IDW': 'Time + IDW'}
CUT = {m: W1CFG['tuned_cutoffs'][W1NAMES[m]] for m in W1NAMES} | FROZEN['tuned_cutoffs']
FIXED = {m: THRESHOLD for m in FILL} | {'U-Net segment': FROZEN['fixed_cutoffs']['U-Net segment']}
CKPT = {'fill': HERE / 'checkpoints' / 'unet_fill.pt', 'segment': HERE / FROZEN['segment_checkpoint']} | \
       ({'fill_heavy': HERE / 'checkpoints' / 'unet_fill_heavy.pt'} if HEAVY else {}) | \
       ({'fill_anchored': HERE / 'checkpoints' / 'unet_fill_anchored.pt'} if ANCH else {})
EXTRA_PAIRS = {'U-Net segment': ['U-Net fill'], 'U-Net fill': ['CAMS-anchored IDW'], 'U-Net fill (heavy)': ['U-Net fill', 'CAMS-anchored IDW'],
               'U-Net fill (CAMS base)': ['U-Net fill', 'CAMS-anchored IDW']}
_spec = importlib.util.spec_from_file_location('anch', HERE / '04c_build_anchored_cases.py')
anch_mod = importlib.util.module_from_spec(_spec); _spec.loader.exec_module(anch_mod)


def anchored_stack(refs, cams, masks, mask_ids):
    return np.stack([anch_mod.anchored_base(refs[i], cams[i], np.isfinite(refs[i]) & ~masks[mask_ids[i]])
                     for i in range(len(refs))])


def sha16(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()[:16]


def guard(args):
    """Check the frozen checkpoints, and for the test split the date and the one-time lock."""
    for task, path in CKPT.items():
        got, want = sha16(path), FROZEN['checkpoint_sha256_16'][task]
        if got != want:
            raise SystemExit(f'{path.name}: SHA-256 {got} does not match frozen {want}. Refusing to run.')
    if args.split != 'test':
        return
    if not args.open_test:
        raise SystemExit('The test set is opened only with --open-test.')
    if date.today() < TEST_OPEN_DATE:
        raise SystemExit(f'The test set opens on {TEST_OPEN_DATE}. Today is {date.today()}.')
    freeze = RES / 'freeze_record.json'
    if not freeze.exists():
        raise SystemExit('No freeze record: run 18_freeze_record.py first.')
    spec_f = importlib.util.spec_from_file_location('fr', ROOT / 'verify_freeze.py')  # v1.1.0: path-normalised
    fr = importlib.util.module_from_spec(spec_f); spec_f.loader.exec_module(fr)
    saved, now = json.loads(freeze.read_text()), fr.record()
    changed = [k for k in ('frozen_config',) if saved[k] != now[k]] + \
              [f'{g}/{k}' for g in ('scripts', 'checkpoints', 'data') for k in saved[g] if saved[g][k] != now[g].get(k)]
    if changed:
        raise SystemExit(f'Files changed after the freeze: {changed}. Refusing to open the test set.')
    lock = RES / 'test_opened.json'
    if lock.exists() and not args.rerun_reason:
        raise SystemExit(f'The test set was already opened ({lock.read_text().strip()}). '
                         'A rerun needs --rerun-reason "..." and must be reported.')
    commit = subprocess.run(['git', 'rev-parse', 'HEAD'], cwd=ROOT, capture_output=True, text=True).stdout.strip()
    history = json.loads(lock.read_text()) if lock.exists() else []
    history = history if isinstance(history, list) else [history]
    history.append(dict(opened_utc=datetime.now(timezone.utc).isoformat(timespec='seconds'), git_commit=commit,
                        frozen_config_sha16=sha16(HERE / 'frozen_config.json'), rerun_reason=args.rerun_reason))
    RES.mkdir(exist_ok=True)
    lock.write_text(json.dumps(history, indent=2))


def temporal_fill(aod, times, dates, frame, row, col, gap, window):
    """Stage 1 time-based fill: nearest overpasses on other days within +/- window days (+12 h)."""
    lag = np.abs((times - times[frame]) / np.timedelta64(1, 'h'))
    cand = np.where((dates != dates[frame]) & (lag <= 24 * window + 12))[0]
    filled = np.full(gap.sum(), np.nan, dtype='float32')
    for g in cand[np.argsort(lag[cand], kind='stable')]:
        vals = aod[g, row:row + PATCH, col:col + PATCH][gap]
        todo = np.isnan(filled) & np.isfinite(vals)
        filled[todo] = vals[todo]
        if not np.isnan(filled).any():
            break
    return filled


def predictions(split, device):
    frames = pd.read_csv(DATA / 'frames.csv')
    times = pd.to_datetime(frames.utc).dt.tz_localize(None).values
    dates = times.astype('datetime64[D]')
    with np.load(DATA / 'hanoi.npz') as d:
        aod = d['aod']
    with np.load(CAMS / 'cams_hanoi.npz') as d:
        cams_h = d['cams']
    with np.load(DATA / 'outside.npz') as d:
        masks = d['mask']
    cases = pd.read_csv(W1 / 'results' / 'cases.csv')
    cases = cases[cases.split == split].reset_index(drop=True)
    refs = np.stack([aod[c.frame, c.row:c.row + PATCH, c.col:c.col + PATCH] for c in cases.itertuples()])
    cams = np.stack([cams_h[c.frame, c.row:c.row + PATCH, c.col:c.col + PATCH] for c in cases.itertuples()])
    mask_ids = cases['mask'].to_numpy()
    keep, idw, dist = cases_mod.build(refs, cams, np.arange(len(cases)), mask_ids, masks)
    assert len(keep) == len(cases), 'every Stage 1 case should pass the same filters'
    ds = train.Samples(refs, cams, masks, np.arange(len(cases)), mask_ids, idw, dist, augment=False)
    ds_a = train.Samples(refs, cams, masks, np.arange(len(cases)), mask_ids, anchored_stack(refs, cams, masks, mask_ids),
                         dist, augment=False) if ANCH else None

    models = {}
    for task, path in CKPT.items():
        m = train.UNet(base=FROZEN['unet_config']['base']).to(device)
        m.load_state_dict(torch.load(path, map_location=device))
        models[task] = m.eval()

    rows = []
    with torch.no_grad():
        for i, c in enumerate(cases.itertuples()):
            x, _ = ds[i]
            xb = x[None].to(device)
            ref = np.nan_to_num(refs[i])
            valid = np.isfinite(refs[i]); mask = masks[mask_ids[i]]
            visible, gap = valid & ~mask, valid & mask
            tree_d, tree_i = cKDTree(np.argwhere(visible)).query(np.argwhere(gap), k=8)
            w = 1.0 / tree_d ** 2
            resid = (ref - cams[i])[visible]
            temporal = temporal_fill(aod, times, dates, c.frame, c.row, c.col, gap, W1CFG['time_window_days'])
            idw_gap = idw[i].astype('float32')[gap]
            offset = (ref[visible] - cams[i][visible]).mean()
            rows.append(pd.DataFrame({
                'date': c.date[:10], 'case': i, 'dist': dist[i][gap], 'truth': ref[gap],
                'Nearest neighbour': ref[visible][tree_i[:, 0]], 'IDW': idw_gap,
                'Time-based fill': temporal, 'Time + IDW': np.where(np.isfinite(temporal), temporal, idw_gap),
                'CAMS + offset': cams[i][gap] + offset,
                'CAMS-anchored IDW': cams[i][gap] + (w * resid[tree_i]).sum(1) / w.sum(1),
                'U-Net fill': (x[2] + models['fill'](xb)[0].cpu()).numpy()[gap],
                'U-Net segment': torch.sigmoid(models['segment'](xb)[0]).cpu().numpy()[gap]}
                | ({'U-Net fill (heavy)': (x[2] + models['fill_heavy'](xb)[0].cpu()).numpy()[gap]} if HEAVY else {})
                | ({'U-Net fill (CAMS base)': (ds_a[i][0][2] + models['fill_anchored'](ds_a[i][0][None].to(device))[0].cpu()
                                               ).numpy()[gap]} if ANCH else {})))
    return pd.concat(rows, ignore_index=True)


def iou(truth, pred):
    union = (truth | pred).sum()
    return (truth & pred).sum() / union if union else np.nan


def score(px):
    px['stratum'] = pd.cut(px.dist, [s[0] for s in STRATA] + [STRATA[-1][1]], labels=[s[2] for s in STRATA], right=False)
    per_date = []
    for level, sub in [('All', px)] + [(s, g) for s, g in px.groupby('stratum', observed=True)]:
        for d, g in sub.groupby('date'):
            th, th_c = (g.truth >= THRESHOLD).values, (g.truth >= THRESHOLD_C).values
            band = (g.truth - THRESHOLD).abs().values >= BAND
            rec = dict(stratum=level, date=d, n=len(g))
            for m in ALL:
                s = g[m].values
                has = np.isfinite(s)
                if m in FILL:
                    rec[f'mae|{m}'] = np.abs(s[has] - g.truth.values[has]).mean() if has.any() else np.nan
                    rec[f'coverage|{m}'] = has.mean()
                    rec[f'iou_C|{m}'] = iou(th_c, has & (s >= THRESHOLD_C))
                tuned = has & (s >= CUT[m])
                rec[f'iou_fixed|{m}'] = iou(th, has & (s >= FIXED[m]))
                rec[f'iou_tuned|{m}'] = iou(th, tuned)
                rec[f'iou_band|{m}'] = iou(th[band], tuned[band])
            per_date.append(rec)
    per_date = pd.DataFrame(per_date)

    rng = np.random.default_rng(SEED)
    def boot(a):
        a = np.asarray(a, float); a = a[np.isfinite(a)]
        if not len(a):
            return np.nan, np.nan, np.nan
        b = [a[rng.integers(len(a), size=len(a))].mean() for _ in range(2000)]
        return a.mean(), np.percentile(b, 2.5), np.percentile(b, 97.5)

    def verdict(lo, hi, lower_is_better=False):
        if lower_is_better:
            lo, hi = -hi, -lo
        return 'better' if lo > 0 else 'worse' if hi < 0 else 'tie'

    table, diffs = [], []
    for level, g in per_date.groupby('stratum', sort=False):
        for m in ALL:
            rec = dict(stratum=level, method=m, dates=len(g), pixels=int(g.n.sum()), cutoff=CUT[m])
            for metric in ('mae', 'coverage', 'iou_fixed', 'iou_tuned', 'iou_band', 'iou_C'):
                col = f'{metric}|{m}'
                if col in g:
                    rec[metric], rec[f'{metric}_lo'], rec[f'{metric}_hi'] = boot(g[col])
            table.append(rec)
            pairs = [('IDW', m)] if m != 'IDW' else []
            pairs += [(b, m) for b in EXTRA_PAIRS.get(m, [])]
            for base, _ in pairs:
                for metric in ('mae', 'iou_tuned', 'iou_band'):
                    if f'{metric}|{m}' not in g:
                        continue
                    mean, lo, hi = boot(g[f'{metric}|{m}'] - g[f'{metric}|{base}'])
                    diffs.append(dict(stratum=level, method=m, against=base, metric=metric, diff=mean, lo=lo, hi=hi,
                                      verdict=verdict(lo, hi, lower_is_better=metric == 'mae')))
    return per_date, pd.DataFrame(table), pd.DataFrame(diffs)


def check_against_validation(table):
    """Dry run: the overall means must match the numbers produced by 06/08 and the Stage 1 notebook."""
    allrows = table[table.stratum == 'All'].set_index('method')
    v06 = pd.read_csv(RES / 'val_results.csv').query("stratum == 'All'").set_index('method')
    v08 = pd.read_csv(RES / 'val_segment_fairness.csv').query("stratum == 'All'").set_index('method')
    w1 = pd.read_csv(W1 / 'results' / 'baseline_results_validation.csv').set_index('method')
    checks = [(m, 'mae', v06.loc[m, 'mae']) for m in ('IDW', 'CAMS + offset', 'CAMS-anchored IDW', 'U-Net fill')]
    checks += [(m, 'iou_tuned', v06.loc[m, 'iou_tuned']) for m in ('IDW', 'CAMS + offset', 'CAMS-anchored IDW', 'U-Net fill')]
    checks += [('U-Net segment', 'iou_tuned', v08.loc[FROZEN['segment_variant'], 'iou_tuned'])]
    checks += [(m, 'mae', w1.loc[W1NAMES[m], 'mae']) for m in W1NAMES]
    out = []
    for m, metric, ref in checks:
        got = allrows.loc[m, metric]
        out.append(dict(method=m, metric=metric, earlier=round(ref, 4), now=round(got, 4), match=abs(got - ref) < 6e-4))
    out = pd.DataFrame(out)
    print('\nReproduction check against earlier validation results:')
    print(out.to_string(index=False))
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--split', choices=['val', 'test'], required=True)
    ap.add_argument('--open-test', action='store_true')
    ap.add_argument('--rerun-reason', default='')
    args = ap.parse_args()
    guard(args)
    device = 'cuda' if torch.cuda.is_available() else 'mps' if torch.backends.mps.is_available() else 'cpu'
    px = predictions(args.split, device)
    print(f'{args.split}: {px.date.nunique()} dates, {px.case.nunique()} cases, {len(px):,} hidden pixels')
    per_date, table, diffs = score(px)
    prefix = 'test' if args.split == 'test' else 'valcheck'
    RES.mkdir(exist_ok=True)
    per_date.to_csv(RES / f'{prefix}_per_date.csv', index=False)
    table.round(4).to_csv(RES / f'{prefix}_results.csv', index=False)
    diffs.round(4).to_csv(RES / f'{prefix}_paired.csv', index=False)
    print(table[['stratum', 'method', 'mae', 'iou_fixed', 'iou_tuned', 'iou_band', 'iou_C']].round(3).to_string(index=False))
    print('\nPaired differences (per date, 95% CI):')
    print(diffs[diffs.metric != 'iou_band'].round(4).to_string(index=False))
    if args.split == 'val':
        ok = check_against_validation(table)
        ok.to_csv(RES / 'valcheck_reproduction.csv', index=False)
        print('\nALL MATCH' if ok.match.all() else '\nMISMATCH: fix before the test run')


if __name__ == '__main__':
    main()
