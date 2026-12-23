"""Build U-Net training and validation samples (the test set is not touched).

Train: each of the 5,340 clear patches outside the Hanoi box (winter 2023-24) gets
       VARIANTS different cloud shapes from the train donor pool (never its own date).
Val:   the 999 fixed Stage 1 validation cases (Hanoi box, winter 2023-24, val donor pool).

Per sample we store what is slow to compute (IDW fill, distance map); the rest is
rebuilt on the fly from the patch, its CAMS field and the mask id.
Output: data/unet/{train,val}_cases.npz   (rebuild locally; not stored in git)
"""
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.ndimage import distance_transform_edt
from scipy.spatial import cKDTree

ROOT = Path(__file__).resolve().parents[1]
DATA, CAMS, W1 = ROOT / 'data' / 'Hanoi_AOD', ROOT / 'data' / 'CAMS', ROOT / '01_preliminary_analysis'
OUT = ROOT / 'data' / 'unet'
OUT.mkdir(parents=True, exist_ok=True)
PATCH, VARIANTS, SEED = 64, 3, 42
MIN_GAP, MIN_VISIBLE = 50, 20


def idw_and_distance(ref, visible):
    """IDW fill (8 nearest visible pixels, 1/d^2) for every non-visible pixel + distance map."""
    filled = np.where(visible, ref, 0).astype('float32')
    todo = ~visible
    dist, idx = cKDTree(np.argwhere(visible)).query(np.argwhere(todo), k=8)
    w = 1.0 / dist ** 2
    filled[todo] = (w * ref[visible][idx]).sum(1) / w.sum(1)
    return filled, distance_transform_edt(~visible).astype('float32')


def build(refs, cams, ref_ids, mask_ids, masks):
    keep, idw, dist = [], [], []
    for k, (r, m) in enumerate(zip(ref_ids, mask_ids)):
        ref = refs[r]
        valid = np.isfinite(ref)
        visible, gap = valid & ~masks[m], valid & masks[m]
        if gap.sum() < MIN_GAP or visible.sum() < MIN_VISIBLE:
            continue
        f, d = idw_and_distance(np.nan_to_num(ref), visible)
        keep.append(k); idw.append(f.astype('float16')); dist.append(np.minimum(d, 255).astype('uint8'))
    keep = np.array(keep)
    return keep, np.stack(idw), np.stack(dist)


def main():
    rng = np.random.default_rng(SEED)
    frames = pd.read_csv(DATA / 'frames.csv')
    dates = pd.to_datetime(frames.utc).dt.tz_localize(None).dt.normalize().values
    with np.load(DATA / 'outside.npz') as d:
        patches, masks, pidx, midx = d['patch'], d['mask'], d['patch_index'], d['mask_index']
    with np.load(CAMS / 'cams_outside_patches.npz') as d:
        cams_out = d['cams']
    with np.load(W1 / 'splits' / 'preliminary_splits.npz') as d:
        train_pool = d['train_donor_masks']
    mask_dates = dates[midx[:, 0]]

    # Training samples: VARIANTS random train-pool masks per patch, never from the patch's own date.
    ref_ids, mask_ids = [], []
    for p in range(len(patches)):
        choices = train_pool[mask_dates[train_pool] != dates[pidx[p, 0]]]
        for m in rng.choice(choices, VARIANTS, replace=False):
            ref_ids.append(p); mask_ids.append(m)
    ref_ids, mask_ids = np.array(ref_ids), np.array(mask_ids)
    keep, idw, dist = build(patches, cams_out, ref_ids, mask_ids, masks)
    np.savez_compressed(OUT / 'train_cases.npz', ref_id=ref_ids[keep], mask_id=mask_ids[keep], idw=idw, dist=dist)
    print(f'train: {len(keep)} samples from {len(patches)} patches')

    # Validation samples: the fixed Stage 1 cases, cut from the Hanoi box.
    with np.load(DATA / 'hanoi.npz') as d:
        aod = d['aod']
    with np.load(CAMS / 'cams_hanoi.npz') as d:
        cams_h = d['cams']
    cases = pd.read_csv(W1 / 'results' / 'cases.csv')
    val = cases[cases.split == 'val'].reset_index(drop=True)
    refs = np.stack([aod[c.frame, c.row:c.row + PATCH, c.col:c.col + PATCH] for c in val.itertuples()])
    cams_v = np.stack([cams_h[c.frame, c.row:c.row + PATCH, c.col:c.col + PATCH] for c in val.itertuples()])
    keep, idw, dist = build(refs, cams_v, np.arange(len(val)), val['mask'].to_numpy(), masks)
    assert len(keep) == len(val), 'every Stage 1 validation case should pass the same filters'
    np.savez_compressed(OUT / 'val_cases.npz', ref=refs, cams=cams_v, mask_id=val['mask'].to_numpy(),
                        idw=idw, dist=dist, date=val.date.to_numpy().astype('U10'), frame=val.frame.to_numpy())
    print(f'val: {len(keep)} samples on {val.date.nunique()} dates')

    # Share of "high" pixels the segmentation model will see during training.
    with open(W1 / 'splits' / 'preliminary_config.json') as f:
        import json
        threshold = json.load(f)['threshold']
    print(f'high share (AOD >= {threshold}): train patches {np.nanmean(patches >= threshold):.3f}, '
          f'val patches {np.nanmean(refs >= threshold):.3f}')


if __name__ == '__main__':
    main()
