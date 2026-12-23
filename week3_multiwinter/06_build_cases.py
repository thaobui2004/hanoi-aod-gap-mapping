"""Build v2 cases once per winter (protocol_v2.json). Folds are unions of winters, so nothing here depends on the fold.

Per winter <w>, written to data/derived/v2/:
  train_<w>.npz  standard training samples (outside patches x 3 training-pool masks): ref_id, mask_id, idw, dist
  heavy_<w>.npz  heavy samples for U-Net fill (CAMS base): ref_id, masks (bit-packed), anchored, dist
  box_<w>.npz    Hanoi-box cases: split ('innerval' | 'eval'), frame, row, col, mask_id, idw, anchored, dist
                 innerval = targets x 3 inner-validation-pool masks; eval = targets x 3 masks from all dates
IDW and distance maps use v1 04_build_cases.idw_and_distance(); the anchored base uses v1 04c.anchored_base().
"""
from pathlib import Path
import importlib.util, sys

import numpy as np
import pandas as pd
from scipy.ndimage import binary_dilation

ROOT = Path(__file__).resolve().parents[1]
W2, DER = ROOT / 'week2_aod_pipeline', ROOT / 'data' / 'derived' / 'v2'


def module(name, file):
    spec = importlib.util.spec_from_file_location(name, W2 / file)
    m = importlib.util.module_from_spec(spec); spec.loader.exec_module(m); return m


c4, c4c = module('c4', '04_build_cases.py'), module('c4c', '04c_build_anchored_cases.py')
P, VARIANTS, MIN_GAP, MIN_VIS, CLEAR_MIN, STRIDE = 64, 3, 50, 20, 0.7, 32
HEAVY = (0.65, 0.99)


def ok(ref, mask):
    valid = np.isfinite(ref)
    vis, gap = valid & ~mask, valid & mask
    return gap.sum() >= MIN_GAP and vis.sum() >= MIN_VIS, vis


def grow(mask, target):
    m = mask.copy()
    while m.mean() < target:
        m = binary_dilation(m)
    return m


def main(tag):
    frames = pd.read_csv(DER / f'frames_{tag}.csv')
    fdate = pd.to_datetime(frames.utc).dt.tz_localize(None).dt.normalize().values
    with np.load(DER / f'outside_{tag}.npz') as d:
        patches, pidx, masks, midx = d['patch'], d['patch_index'], d['mask'], d['mask_index']
    with np.load(DER / f'cams_outside_{tag}.npz') as d:
        cams_out = d['cams']
    mdate = fdate[midx[:, 0]]
    rng = np.random.default_rng(42)
    udates = np.array(sorted(set(mdate)))
    order = rng.permutation(len(udates))
    train_dates = set(udates[order[:int(0.8 * len(udates))]])
    pool = {'train': np.where(np.isin(mdate, list(train_dates)))[0],
            'innerval': np.where(~np.isin(mdate, list(train_dates)))[0]}

    # Standard training samples.
    rows = []
    for p in range(len(patches)):
        ch = pool['train'][mdate[pool['train']] != fdate[pidx[p, 0]]]
        for m in rng.choice(ch, VARIANTS, replace=False):
            good, vis = ok(patches[p], masks[m])
            if good:
                f, dd = c4.idw_and_distance(np.nan_to_num(patches[p]), vis)
                rows.append((p, m, f.astype('float16'), np.minimum(dd, 255).astype('uint8')))
    np.savez_compressed(DER / f'train_{tag}.npz', ref_id=np.array([r[0] for r in rows]), mask_id=np.array([r[1] for r in rows]),
                        idw=np.stack([r[2] for r in rows]), dist=np.stack([r[3] for r in rows]))
    n_train = len(rows); del rows

    # Heavy samples (v1 04b rule, own seed) with the CAMS-anchored base.
    hr = np.random.default_rng(43); rows = []
    for p in range(len(patches)):
        ch = pool['train'][mdate[pool['train']] != fdate[pidx[p, 0]]]
        donors = hr.choice(ch, 3, replace=False)
        for k, m in enumerate(donors):
            mk = masks[m] if k == 0 else grow(masks[m], hr.uniform(*HEAVY))
            good, vis = ok(patches[p], mk)
            if good:
                _, dd = c4.idw_and_distance(np.nan_to_num(patches[p]), vis)
                rows.append((p, np.packbits(mk, axis=-1), c4c.anchored_base(patches[p], cams_out[p], vis),
                             np.minimum(dd, 255).astype('uint8')))
    np.savez_compressed(DER / f'heavy_{tag}.npz', ref_id=np.array([r[0] for r in rows]), masks=np.stack([r[1] for r in rows]),
                        anchored=np.stack([r[2] for r in rows]), dist=np.stack([r[3] for r in rows]))
    n_heavy = len(rows); del rows, patches

    # Hanoi-box cases.
    with np.load(DER / f'hanoi_{tag}.npz') as d:
        aod = d['aod']
    with np.load(DER / f'cams_hanoi_{tag}.npz') as d:
        cams_h = d['cams']
    targets = [(f, r, c) for f in range(len(aod)) for r in range(0, 200 - P + 1, STRIDE)
               for c in range(0, 200 - P + 1, STRIDE) if np.isfinite(aod[f, r:r + P, c:c + P]).mean() >= CLEAR_MIN]
    br = np.random.default_rng(42); rows = []
    for split, choices_all in (('innerval', pool['innerval']), ('eval', np.arange(len(masks)))):
        for f, r, c in targets:
            ref = aod[f, r:r + P, c:c + P]
            ch = choices_all[mdate[choices_all] != fdate[f]]
            for m in br.choice(ch, min(VARIANTS, len(ch)), replace=False):
                good, vis = ok(ref, masks[m])
                if good:
                    fi, dd = c4.idw_and_distance(np.nan_to_num(ref), vis)
                    rows.append((split, f, r, c, m, fi.astype('float16'),
                                 c4c.anchored_base(ref, cams_h[f, r:r + P, c:c + P], vis), np.minimum(dd, 255).astype('uint8')))
    np.savez_compressed(DER / f'box_{tag}.npz', split=np.array([x[0] for x in rows]), frame=np.array([x[1] for x in rows]),
                        row=np.array([x[2] for x in rows]), col=np.array([x[3] for x in rows]), mask_id=np.array([x[4] for x in rows]),
                        idw=np.stack([x[5] for x in rows]), anchored=np.stack([x[6] for x in rows]), dist=np.stack([x[7] for x in rows]))
    s = pd.Series([x[0] for x in rows]).value_counts().to_dict()
    dates = {k: len({fdate[x[1]] for x in rows if x[0] == k}) for k in s}
    print(f'{tag}: train {n_train}, heavy {n_heavy}, box targets {len(targets)}, innerval {s.get("innerval",0)} cases '
          f'({dates.get("innerval",0)} dates), eval {s.get("eval",0)} cases ({dates.get("eval",0)} dates)', flush=True)


if __name__ == '__main__':
    for tag in sys.argv[1:]:
        main(tag)
