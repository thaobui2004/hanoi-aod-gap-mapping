"""Training samples with heavy cloud gaps for the "U-Net fill (heavy)" model (option D: training on heavy gaps).

Same 5,340 clear training patches outside the Hanoi box (winter 2023-24) as 04_build_cases.py.
Per patch, 3 samples:
  1 x a train-pool donor mask as it is (20-65% cloud), like the original model;
  2 x a train-pool donor mask grown by binary dilation until it covers a random 65-99% of the patch.
Only train-pool donor masks are used (never the validation or test pools, never the Hanoi box cloud),
so the validation scenarios built from real Hanoi cloud stay unseen.
Output: data/unet/train_cases_heavy.npz (masks bit-packed; not stored in git)
"""
from pathlib import Path
import importlib.util

import numpy as np
import pandas as pd
from scipy.ndimage import binary_dilation

HERE = Path(__file__).resolve().parent
spec = importlib.util.spec_from_file_location('cases', HERE / '04_build_cases.py')
cases = importlib.util.module_from_spec(spec); spec.loader.exec_module(cases)
SEED, HEAVY = 43, (0.65, 0.99)


def grow(mask, target):
    m = mask.copy()
    while m.mean() < target:
        m = binary_dilation(m)
    return m


def main():
    rng = np.random.default_rng(SEED)
    frames = pd.read_csv(cases.DATA / 'frames.csv')
    dates = pd.to_datetime(frames.utc).dt.tz_localize(None).dt.normalize().values
    with np.load(cases.DATA / 'outside.npz') as d:
        patches, masks, pidx, midx = d['patch'], d['mask'], d['patch_index'], d['mask_index']
    with np.load(cases.CAMS / 'cams_outside_patches.npz') as d:
        cams_out = d['cams']
    with np.load(cases.W1 / 'splits' / 'preliminary_splits.npz') as d:
        train_pool = d['train_donor_masks']
    mask_dates = dates[midx[:, 0]]

    ref_ids, new_masks = [], []
    for p in range(len(patches)):
        choices = train_pool[mask_dates[train_pool] != dates[pidx[p, 0]]]
        donors = rng.choice(choices, 3, replace=False)
        new_masks.append(masks[donors[0]])
        for m in donors[1:]:
            new_masks.append(grow(masks[m], rng.uniform(*HEAVY)))
        ref_ids += [p] * 3
    ref_ids, new_masks = np.array(ref_ids), np.stack(new_masks)
    keep, idw, dist = cases.build(patches, cams_out, ref_ids, np.arange(len(ref_ids)), new_masks)
    cover = new_masks[keep].mean((1, 2))
    np.savez_compressed(cases.OUT / 'train_cases_heavy.npz', ref_id=ref_ids[keep], masks=np.packbits(new_masks[keep], axis=-1),
                        idw=idw, dist=dist)
    print(f'heavy train: {len(keep)} of {len(ref_ids)} samples kept; cloud cover quartiles '
          f'{np.round(np.percentile(cover, [25, 50, 75]), 2)}; share >= 0.65: {(cover >= 0.65).mean():.2f}')


if __name__ == '__main__':
    main()
