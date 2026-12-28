"""Post hoc: recompute numbers quoted in the documents that no other script writes down.

    python 24_traced_numbers.py                       # data facts only (seconds)
    python 24_traced_numbers.py --rerun --cams FILE   # also re-run the VALIDATION evaluation on this machine
                                                      # and compare it with the stored tables (CPU: ~15 min)

--rerun calls 10_evaluate_test.py and 13_cloud_scenarios.py for validation only. It writes nothing into the
stored tables: the re-run tables go to a temporary folder and only the differences are kept.
Output (quantity, detail, value, stored): with --rerun, results/traced_numbers_<system>_<machine>.csv (for example
traced_numbers_darwin_arm64.csv), which also records the library versions and the SHA-256 of the CAMS array used;
an existing re-run file is only replaced with --force. Otherwise results/traced_data_facts.csv. Without --rerun a
table that holds re-run rows is never overwritten. Nothing is tuned or selected.
"""
from pathlib import Path
import argparse, hashlib, importlib.util, platform, sys, tempfile

import numpy as np
import pandas as pd
from scipy.spatial import cKDTree

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
DATA, RES = ROOT / 'data' / 'Hanoi_AOD', HERE / 'results'
CASES = ROOT / '01_preliminary_analysis' / 'results' / 'cases.csv'


def load(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def row(quantity, detail, value, stored=np.nan):
    return dict(quantity=quantity, detail=detail, value=value, stored=stored)


def data_facts():
    with np.load(DATA / 'hanoi.npz') as d:
        aod = d['aod']
    with np.load(DATA / 'outside.npz') as d:
        patch, index, masks = d['patch'], d['patch_index'], d['mask']
    frames = pd.read_csv(DATA / 'frames.csv')
    utc = pd.to_datetime(frames.utc).dt.tz_localize(None)
    cases = pd.read_csv(CASES)
    val = cases[cases.split == 'val']
    rows = []

    # Ties between the 8th and 9th nearest visible pixel on hidden validation pixels.
    tied = total = 0
    for c in val.itertuples():
        ref = aod[c.frame, c.row:c.row + 64, c.col:c.col + 64]
        valid = np.isfinite(ref)
        d, _ = cKDTree(np.argwhere(valid & ~masks[c.mask])).query(np.argwhere(valid & masks[c.mask]), k=9)
        tied += int(np.isclose(d[:, 7], d[:, 8]).sum())
        total += len(d)
    rows.append(row('tie share 8th/9th neighbour', 'validation hidden pixels', tied / total))

    box = aod[(utc < '2024-07-01').to_numpy()]
    rows.append(row('90th percentile of AOD', 'Hanoi box 2023-24', float(np.quantile(box[np.isfinite(box)], 0.9))))
    rows.append(row('90th percentile of AOD', 'training patches outside the box',
                    float(np.quantile(patch[np.isfinite(patch)], 0.9))))

    day = utc.dt.strftime('%Y-%m-%d').to_numpy()
    val_days = set(day[val.frame])
    rows.append(row('validation dates', 'all', len(val_days)))
    rows.append(row('validation dates', 'also in outside training patches', len(val_days & set(day[index[:, 0]]))))

    # Previous / next passes less than 12 h away: how many come from the other satellite?
    nbr = load('nbr', ROOT / '03_multiwinter_extension' / '04_neighbour_patches.py')
    for winter, sel in (('2023-24', utc < '2024-07-01'), ('2024-25', utc > '2024-07-01')):
        f = frames[sel.to_numpy()].reset_index(drop=True)
        t = pd.to_datetime(f.utc).dt.tz_localize(None).to_numpy()
        near = other = 0
        for neighbour in nbr.neighbour_frames(f):
            for i, j in enumerate(neighbour):
                if j >= 0 and abs((t[i] - t[j]) / np.timedelta64(1, 'h')) < 12:
                    near += 1
                    other += f.platform[i] != f.platform[j]
        rows.append(row('other-satellite share of neighbour passes < 12 h', winter, other / near))
    return rows


def compare(name, new, keys):
    """Differences between a re-run table and the stored one of the same name."""
    old = pd.read_csv(RES / f'{name}.csv')
    new = new.reset_index(drop=True)
    assert old[keys].equals(new[keys]), f'{name}: rows differ'
    rows = []
    if 'verdict' in old:
        rows.append(row('paired verdicts that change', name, int((old.verdict != new.verdict).sum()), 0))
        return rows
    for metric in ('mae', 'iou_fixed', 'iou_tuned', 'iou_band', 'iou_C'):
        a, b = old[metric][old.stratum == 'All'], new[metric][old.stratum == 'All'].round(4)
        d = (a - b).abs()
        if d.notna().any():
            j = d.idxmax()
            if d.max() == 0:
                rows.append(row('no difference, all distances', f'{name} {metric}: every method', 0.0, 0.0))
                continue
            label = f"{name} {metric}: {' / '.join(str(old[k][j]) for k in keys if k != 'stratum')}"
            rows.append(row('largest difference, all distances', label, round(float(b[j]), 4), float(a[j])))
    return rows


def rerun_name():
    return f'traced_numbers_{platform.system().lower()}_{platform.machine().lower()}.csv'


def environment(cams):
    """Library versions and the SHA-256 of the CAMS array, as rows (value empty, the text is in detail)."""
    import scipy, torch
    versions = dict(python=platform.python_version(), numpy=np.__version__, scipy=scipy.__version__,
                    torch=torch.__version__, pandas=pd.__version__)
    rows = [row('library version', f'{k} {v}', np.nan) for k, v in versions.items()]
    rows.append(row('SHA-256 of the CAMS array', f'{cams.name} {hashlib.sha256(cams.read_bytes()).hexdigest()}', np.nan))
    return rows


def rerun(cams):
    import torch
    ev = load('ev10', HERE / '10_evaluate_test.py')
    ev.CAMS = cams.parent
    device = 'cuda' if torch.cuda.is_available() else 'mps' if torch.backends.mps.is_available() else 'cpu'
    _, table, diffs = ev.score(ev.predictions('val', device))
    rows = [row('platform of the re-run', f'{platform.system()} {platform.machine()}, {device}', np.nan)]
    rows += environment(cams)
    rows += compare('valcheck_results', table, ['stratum', 'method'])
    rows += compare('valcheck_paired', diffs, ['stratum', 'method', 'against', 'metric'])
    for m in ('IDW', 'U-Net segment'):
        new = table[(table.stratum == 'All') & (table.method == m)].iou_tuned.iloc[0]
        old = pd.read_csv(RES / 'valcheck_results.csv').query("stratum == 'All' and method == @m").iou_tuned.iloc[0]
        rows.append(row('validation IoU', m, round(float(new), 4), float(old)))
    sc = load('sc13', HERE / '13_cloud_scenarios.py')
    sc.CAMS = sc.ev.CAMS = cams.parent
    with tempfile.TemporaryDirectory() as tmp:
        sc.RES, argv = Path(tmp), sys.argv
        sys.argv = ['13_cloud_scenarios.py', '--split', 'val']
        sc.main()
        sys.argv = argv
        for name, keys in (('scenario_val_results', ['scenario', 'stratum', 'method']),
                           ('scenario_val_paired', ['scenario', 'stratum', 'method', 'against', 'metric'])):
            rows += compare(name, pd.read_csv(Path(tmp) / f'{name}.csv'), keys)
    return rows


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--rerun', action='store_true')
    ap.add_argument('--cams', type=Path, default=ROOT / 'data' / 'CAMS' / 'cams_hanoi.npz')
    ap.add_argument('--out', type=Path)
    ap.add_argument('--force', action='store_true', help='with --rerun: replace an existing re-run file')
    args = ap.parse_args()
    if args.force and not args.rerun:
        ap.error('--force only applies with --rerun')
    args.out = args.out or RES / (rerun_name() if args.rerun else 'traced_data_facts.csv')
    if args.rerun and args.out.exists() and not args.force:
        raise SystemExit(f'{args.out} exists; pass --force to replace it or choose another --out.')
    if not args.rerun and args.out.exists() and pd.read_csv(args.out).quantity.eq('platform of the re-run').any():
        raise SystemExit(f'{args.out} holds re-run rows; without --rerun they would be lost. Choose another --out.')
    if args.rerun and (args.cams.name != 'cams_hanoi.npz' or not args.cams.exists()):
        raise SystemExit('--rerun needs cams_hanoi.npz (rebuild it with 02_map_cams.py in a copy).')
    rows = data_facts() + (rerun(args.cams) if args.rerun else [])
    table = pd.DataFrame(rows)
    table.to_csv(args.out, index=False, float_format='%.4f')
    print(table.to_string(index=False))


if __name__ == '__main__':
    main()
