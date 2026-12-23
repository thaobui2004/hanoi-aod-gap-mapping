"""Samples for "U-Net fill (CAMS base)": the IDW base map is replaced by CAMS-anchored IDW.

anchored = CAMS + IDW of the visible (MAIAC - CAMS) residual  (visible pixels keep their MAIAC value)
Train: the same heavy-gap samples as 04b_build_heavy_cases.py (same patches, masks, distance maps).
Val:   the same 999 validation cases as 04_build_cases.py.
Output: data/unet/{train,val}_cases_anchored.npz (not stored in git)
"""
from pathlib import Path
import importlib.util

import numpy as np

HERE = Path(__file__).resolve().parent
spec = importlib.util.spec_from_file_location('cases', HERE / '04_build_cases.py')
cases = importlib.util.module_from_spec(spec); spec.loader.exec_module(cases)


def anchored_base(ref, cams, visible):
    """CAMS-anchored IDW for every non-visible pixel; MAIAC where visible. float16 like the IDW maps."""
    resid, _ = cases.idw_and_distance(np.nan_to_num(ref) - cams, visible)
    return (cams + resid).astype('float16')


def main():
    with np.load(cases.DATA / 'outside.npz') as d:
        patches, masks = d['patch'], d['mask']
    with np.load(cases.CAMS / 'cams_outside_patches.npz') as d:
        cams_out = d['cams']
    with np.load(cases.OUT / 'train_cases_heavy.npz') as d:
        tr = {k: d[k] for k in d.files}
    hm = np.unpackbits(tr['masks'], axis=-1)[..., :64].astype(bool)
    base = np.stack([anchored_base(patches[r], cams_out[r], np.isfinite(patches[r]) & ~m)
                     for r, m in zip(tr['ref_id'], hm)])
    np.savez_compressed(cases.OUT / 'train_cases_anchored.npz', **(tr | {'idw': base}))
    with np.load(cases.OUT / 'val_cases.npz') as d:
        v = {k: d[k] for k in d.files}
    vb = np.stack([anchored_base(v['ref'][i], v['cams'][i], np.isfinite(v['ref'][i]) & ~masks[v['mask_id'][i]])
                   for i in range(len(v['ref']))])
    np.savez_compressed(cases.OUT / 'val_cases_anchored.npz', **(v | {'idw': vb}))
    print(f'train {len(base)}, val {len(vb)} anchored base maps written')


if __name__ == '__main__':
    main()
