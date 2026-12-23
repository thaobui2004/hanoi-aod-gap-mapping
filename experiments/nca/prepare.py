"""Keep model inputs separate from the hidden targets. No test frames are used."""
from pathlib import Path
import csv
import numpy as np
from scipy.spatial import cKDTree
from scipy.ndimage import distance_transform_edt

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[1]
DATA = REPO / 'data'
EXTRA = DATA / 'unet/extra_winters'
CACHE = HERE / 'work/cache'
SEED = 42


def inputs(ref, mask):
    visible = np.isfinite(ref) & ~mask
    missing = ~visible
    if visible.sum() < 20:
        raise ValueError('Not enough visible pixels')
    # Match the released eight-neighbour IDW and its stored float16 precision.
    distances, indices = cKDTree(np.argwhere(visible)).query(np.argwhere(missing), k=8)
    weights = 1.0 / distances**2
    values = ref[visible]
    base = np.where(visible, ref, 0).astype('float32')
    base[missing] = ((weights * values[indices]).sum(1) / weights.sum(1)).astype('float16')
    return base, distance_transform_edt(missing).astype('float32')


def build(name, cases):
    base, dist, truth, dates = [], [], [], []
    for ref, mask, day in cases:
        if day >= '2024-03-01':
            raise ValueError('Unexpected date')
        x, d = inputs(ref, mask)
        base.append(x)
        dist.append(d)
        truth.append(np.where(mask & np.isfinite(ref), ref, np.nan))
        dates.append(day)
    np.savez(CACHE / name, base=base, dist=dist, truth=truth, dates=dates)
    print(name, len(base), len(set(dates)), np.isfinite(truth).sum(), flush=True)


def main():
    CACHE.mkdir(parents=True, exist_ok=True)
    with np.load(DATA/'Hanoi_AOD/outside.npz') as data:
        masks = data['mask']
    with open(EXTRA/'training_cases.csv') as f:
        cases = list(csv.DictReader(f))
    with np.load(REPO/'01_preliminary_analysis/splits/preliminary_splits.npz') as s:
        pool = set(s['train_donor_masks'])
    assert all(int(r['mask_id']) in pool for r in cases)
    with np.load(EXTRA/'patches.npz') as data:
        patches = data['patch']
    # Fix 512 distinct patches per training winter before measuring validation.
    rng = np.random.default_rng(SEED)
    selected = []
    for winter in ('2023-24','2020-21','2021-22','2022-23'):
        rows = [r for r in cases if r['winter']==winter]
        groups = {}
        for row in rows:
            groups.setdefault(int(row['patch_id']), []).append(row)
        ids = rng.choice(list(groups), 512, replace=False)
        selected.extend(groups[k][rng.integers(len(groups[k]))] for k in ids)
    with open(CACHE/'selection.csv','w',newline='') as f:
        writer = csv.DictWriter(f,fieldnames=selected[0].keys())
        writer.writeheader()
        writer.writerows(selected)
    build('train', ((patches[int(r['patch_id'])], masks[int(r['mask_id'])], r['date']) for r in selected))
    prepare_validation()


def prepare_validation():
    CACHE.mkdir(parents=True, exist_ok=True)
    with np.load(DATA/'Hanoi_AOD/outside.npz') as data:
        masks = data['mask']
    with open(REPO/'01_preliminary_analysis/results/cases.csv') as f:
        val = [r for r in csv.DictReader(f) if r['split']=='val']
    assert len(val)==999
    with np.load(DATA/'Hanoi_AOD/hanoi.npz') as data:
        aod = data['aod']
    def validation():
        for r in val:
            frame, y, x, m = [int(r[k]) for k in ('frame','row','col','mask')]
            yield aod[frame,y:y+64,x:x+64], masks[m], r['date']
    build('val',validation())


if __name__=='__main__':
    main()
