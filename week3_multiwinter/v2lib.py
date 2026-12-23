"""Shared v2 loaders and dataset (protocol_v2.json). Model, loss and v1 constants come from v1 05_train_unet.py.

A sample is (ref 64x64 with NaN, cams, mask, base, dist, prev, next). Channels:
  v1 (5):   masked AOD, visible, base (IDW or CAMS-anchored IDW), CAMS + offset, dist / 64
  time (+4): previous-pass AOD (0 if missing), previous valid, next-pass AOD, next valid
"""
from pathlib import Path
import importlib.util, sys

import numpy as np
import pandas as pd
import torch

ROOT = Path(__file__).resolve().parents[1]
DER = ROOT / 'data' / 'derived' / 'v2'
DEV = ['2020_2021', '2021_2022', '2022_2023', '2023_2024']
SECOND_LOOK = '2024_2025'
P = 64

_spec = importlib.util.spec_from_file_location('v1train', ROOT / 'week2_aod_pipeline' / '05_train_unet.py')
v1 = importlib.util.module_from_spec(_spec); _spec.loader.exec_module(v1)
sys.path.insert(0, str(Path(__file__).resolve().parent))
_spec = importlib.util.spec_from_file_location('nbr', Path(__file__).resolve().parent / '04_neighbour_patches.py')
nbr = importlib.util.module_from_spec(_spec); _spec.loader.exec_module(nbr)


def threshold(winters):
    """90th percentile of all valid Hanoi-box retrievals of the given winters."""
    vals = []
    for w in winters:
        with np.load(DER / f'hanoi_{w}.npz') as d:
            a = d['aod']; vals.append(a[np.isfinite(a)])
    return float(np.quantile(np.concatenate(vals), 0.9))


def frame_dates(w):
    f = pd.read_csv(DER / f'frames_{w}.csv')
    return pd.to_datetime(f.utc).dt.tz_localize(None).dt.normalize().dt.strftime('%Y-%m-%d').values


class Cases(torch.utils.data.Dataset):
    """Arrays already aligned per sample; refs/cams/prev/next indexed through ref_index to save memory."""

    def __init__(self, refs, cams, prev, nxt, ref_index, masks, base, dist, time_input, augment):
        self.refs, self.cams, self.prev, self.next = refs, cams, prev, nxt
        self.ref_index, self.masks, self.base, self.dist = ref_index, masks, base, dist
        self.time_input, self.augment = time_input, augment

    def __len__(self):
        return len(self.ref_index)

    def __getitem__(self, i):
        r = self.ref_index[i]
        ref, cams, mask = self.refs[r], self.cams[r], self.masks[i]
        valid = np.isfinite(ref)
        visible, gap = valid & ~mask, valid & mask
        ref0 = np.nan_to_num(ref)
        offset = (ref0[visible] - cams[visible]).mean()
        ch = [np.where(visible, ref0, 0), visible, self.base[i].astype('float32'), cams + offset, self.dist[i] / 64.0]
        if self.time_input:
            for n in (self.prev[r], self.next[r]):
                ok = np.isfinite(n)
                ch += [np.where(ok, n, 0), ok]
        x = np.stack(ch).astype('float32')
        y = np.stack([ref0, gap]).astype('float32')
        if self.augment:
            k = np.random.randint(4)
            x, y = np.rot90(x, k, (1, 2)), np.rot90(y, k, (1, 2))
            if np.random.rand() < 0.5:
                x, y = x[:, :, ::-1], y[:, :, ::-1]
        return torch.from_numpy(x.copy()), torch.from_numpy(y.copy())


def training_set(winters, kind, time_input):
    """kind 'standard' (train_<w>, IDW base) or 'heavy' (heavy_<w>, CAMS-anchored base)."""
    refs, cams, prev, nxt, ridx, masks, base, dist = [], [], [], [], [], [], [], []
    off = 0
    for w in winters:
        with np.load(DER / f'outside_{w}.npz') as d:
            patch, mk = d['patch'], d['mask']
        with np.load(DER / f'cams_outside_{w}.npz') as d:
            refs.append(patch); cams.append(d['cams'])
        if time_input:
            with np.load(DER / f'outside_{w}_neighbours.npz') as d:
                prev.append(d['prev']); nxt.append(d['next'])
        with np.load(DER / f'{"train" if kind == "standard" else "heavy"}_{w}.npz') as d:
            ridx.append(d['ref_id'] + off); dist.append(d['dist'])
            if kind == 'standard':
                masks.append(mk[d['mask_id']]); base.append(d['idw'])
            else:
                masks.append(np.unpackbits(d['masks'], axis=-1)[..., :P].astype(bool)); base.append(d['anchored'])
        off += len(patch)
    cat = lambda a: np.concatenate(a) if a else None
    return Cases(cat(refs), cat(cams), cat(prev), cat(nxt), cat(ridx), cat(masks), cat(base), cat(dist),
                 time_input, augment=True)


def box_set(winters, split, base_kind, time_input):
    """Hanoi-box cases ('innerval' or 'eval') of the given winters, plus a per-case table (winter, date)."""
    refs, cams, prev, nxt, masks, base, dist, meta = [], [], [], [], [], [], [], []
    for w in winters:
        with np.load(DER / f'box_{w}.npz') as d:
            sel = d['split'] == split
            fr, ro, co, mid = d['frame'][sel], d['row'][sel], d['col'][sel], d['mask_id'][sel]
            base.append(d['idw' if base_kind == 'idw' else 'anchored'][sel]); dist.append(d['dist'][sel])
        with np.load(DER / f'hanoi_{w}.npz') as d:
            aod = d['aod']
        with np.load(DER / f'cams_hanoi_{w}.npz') as d:
            ch = d['cams']
        with np.load(DER / f'outside_{w}.npz') as d:
            masks.append(d['mask'][mid])
        crop = lambda a, f, r, c: a[f, r:r + P, c:c + P]
        refs.append(np.stack([crop(aod, f, r, c) for f, r, c in zip(fr, ro, co)]))
        cams.append(np.stack([crop(ch, f, r, c) for f, r, c in zip(fr, ro, co)]))
        if time_input:
            pf, nf = nbr.neighbour_frames(pd.read_csv(DER / f'frames_{w}.csv'))
            empty = np.full((P, P), np.nan, dtype='float32')
            prev.append(np.stack([crop(aod, pf[f], r, c) if pf[f] >= 0 else empty for f, r, c in zip(fr, ro, co)]))
            nxt.append(np.stack([crop(aod, nf[f], r, c) if nf[f] >= 0 else empty for f, r, c in zip(fr, ro, co)]))
        dates = frame_dates(w)
        meta.append(pd.DataFrame(dict(winter=w, date=dates[fr], frame=fr, row=ro, col=co, mask_id=mid)))
        del aod
    cat = lambda a: np.concatenate(a) if a else None
    n = sum(len(m) for m in meta)
    ds = Cases(cat(refs), cat(cams), cat(prev), cat(nxt), np.arange(n), cat(masks), cat(base), cat(dist),
               time_input, augment=False)
    return ds, pd.concat(meta, ignore_index=True)


def loss_fn(task, out, x, y, thr):
    """fill: L1 on hidden pixels of base + residual. segment: BCE (pos_weight 1, the v1 selected variant)."""
    target, gap = y[:, 0], y[:, 1]
    if task == 'fill':
        return ((x[:, 2] + out - target).abs() * gap).sum() / gap.sum().clamp(min=1)
    err = torch.nn.functional.binary_cross_entropy_with_logits(out, (target >= thr).float(), reduction='none')
    return (err * gap).sum() / gap.sum().clamp(min=1)


MODELS = {   # name: (task, training kind, base for box cases, time input)
    'fill': ('fill', 'standard', 'idw', False),
    'fill_cams': ('fill', 'heavy', 'anchored', False),
    'segment': ('segment', 'standard', 'idw', False),
    'fill_time': ('fill', 'standard', 'idw', True),
}
