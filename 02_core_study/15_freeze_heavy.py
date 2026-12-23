"""Freeze an extra U-Net fill model: heavy (option D) or anchored (CAMS base). Validation only.

    python 15_freeze_heavy.py heavy | anchored

Tunes its cut-off on the main validation cases exactly like U-Net fill (pooled IoU, grid THRESHOLD +/- 0.15),
then records the cut-off and the checkpoint SHA-256 in frozen_config.json. After this, 10/12/13 include it
as an extra method. Run once after: 05_train_unet.py --task fill --cases heavy --tag heavy
"""
from pathlib import Path
import hashlib, json, importlib.util

import numpy as np
import torch

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
spec = importlib.util.spec_from_file_location('train', HERE / '05_train_unet.py')
train = importlib.util.module_from_spec(spec); spec.loader.exec_module(train)
import sys
KIND = sys.argv[1] if len(sys.argv) > 1 else 'heavy'          # heavy (option D) or anchored (CAMS base)
LABEL, KEY = {'heavy': ('U-Net fill (heavy)', 'fill_heavy'), 'anchored': ('U-Net fill (CAMS base)', 'fill_anchored')}[KIND]
CKPT = HERE / 'checkpoints' / f'unet_fill_{KIND}.pt'


def iou(truth, pred):
    union = (truth | pred).sum()
    return (truth & pred).sum() / union if union else np.nan


def main():
    device = 'cuda' if torch.cuda.is_available() else 'mps' if torch.backends.mps.is_available() else 'cpu'
    with np.load(ROOT / 'data' / 'Hanoi_AOD' / 'outside.npz') as d:
        masks = d['mask']
    with np.load(ROOT / 'data' / 'unet' / ('val_cases_anchored.npz' if KIND == 'anchored' else 'val_cases.npz')) as d:
        v = {k: d[k] for k in d.files}
    n = len(v['ref'])
    ds = train.Samples(v['ref'], v['cams'], masks, np.arange(n), v['mask_id'], v['idw'], v['dist'], augment=False)
    model = train.UNet(base=train.CONFIG['base']).to(device)
    model.load_state_dict(torch.load(CKPT, map_location=device)); model.eval()
    pred, truth, base = [], [], []
    with torch.no_grad():
        for i in range(n):
            x, _ = ds[i]
            gap = np.isfinite(v['ref'][i]) & masks[v['mask_id'][i]]
            pred.append((x[2] + model(x[None].to(device))[0].cpu()).numpy()[gap]); truth.append(v['ref'][i][gap])
            base.append(x[2].numpy()[gap])
    pred, truth, base = np.concatenate(pred), np.concatenate(truth), np.concatenate(base)
    high = truth >= train.THRESHOLD
    grid = np.round(np.arange(train.THRESHOLD - 0.15, train.THRESHOLD + 0.151, 0.01), 3)
    cut = float(grid[int(np.nanargmax([iou(high, pred >= g) for g in grid]))])
    sha = hashlib.sha256(CKPT.read_bytes()).hexdigest()[:16]
    frozen = json.loads((HERE / 'frozen_config.json').read_text())
    frozen['tuned_cutoffs'][LABEL] = cut
    frozen['checkpoint_sha256_16'][KEY] = sha
    (HERE / 'frozen_config.json').write_text(json.dumps(frozen, indent=2))
    print(f'{LABEL}: validation MAE {np.abs(pred - truth).mean():.4f} (base map alone {np.abs(base - truth).mean():.4f}), '
          f'tuned cut-off {cut}, sha {sha}')


if __name__ == '__main__':
    main()
