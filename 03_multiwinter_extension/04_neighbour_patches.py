"""Previous / next overpass AOD for every outside-box training patch (time experiment, protocol_v2.json).

prev/next = the overpass just before / after in time within the same winter (same day allowed),
used only if within 36 h; otherwise all-NaN. For the Hanoi box no extra file is needed: the full
box time series is in hanoi_<w>.npz, and neighbour_frames() below gives the same rule.
Output: data/derived/v2/outside_<w>_neighbours.npz  prev, next float32 [patch, 64, 64]; prev_frame, next_frame (-1 = none)
"""
from pathlib import Path
import sys

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'Hanoi_AOD'))
import maiac_data

RAW, DER = ROOT / 'data' / 'raw' / 'maiac', ROOT / 'data' / 'derived' / 'v2'
MAX_LAG_H, P = 36, 64


def neighbour_frames(frames):
    t = pd.to_datetime(frames.utc).values
    assert (np.diff(t) >= np.timedelta64(0, 's')).all(), 'frames must be in time order (Terra and Aqua can share a time)'
    lag = np.diff(t) / np.timedelta64(1, 'h')
    n = len(t)
    prev = np.where(np.r_[False, lag <= MAX_LAG_H], np.arange(n) - 1, -1)
    nxt = np.where(np.r_[lag <= MAX_LAG_H, False], np.arange(n) + 1, -1)
    return prev, nxt


def main(tag):
    frames = pd.read_csv(DER / f'frames_{tag}.csv')
    prev_f, next_f = neighbour_frames(frames)
    with np.load(DER / f'outside_{tag}.npz') as d:
        pidx = d['patch_index']
    want = {}                                    # frame -> list of (patch id, row, col, 'prev'|'next')
    for p, (f, r, c) in enumerate(pidx):
        if prev_f[f] >= 0: want.setdefault(prev_f[f], []).append((p, r, c, 0))
        if next_f[f] >= 0: want.setdefault(next_f[f], []).append((p, r, c, 1))
    out = np.full((2, len(pidx), P, P), np.nan, dtype='float32')
    for src, g in frames.groupby('source', sort=False):
        if not set(g.frame) & set(want):
            continue
        path = next((RAW / f'winter_{tag}').rglob(src))
        aod, _ = maiac_data.read(path)
        for f, layer in zip(g.frame, g.layer_1based):
            for p, r, c, k in want.get(f, []):
                out[k, p] = aod[layer - 1, r:r + P, c:c + P]
    np.savez_compressed(DER / f'outside_{tag}_neighbours.npz', prev=out[0], next=out[1],
                        prev_frame=prev_f[pidx[:, 0]], next_frame=next_f[pidx[:, 0]])
    has = np.isfinite(out).mean(axis=(2, 3))
    print(f'{tag}: {len(pidx)} patches; prev exists {np.mean(prev_f[pidx[:,0]]>=0):.2f}, next {np.mean(next_f[pidx[:,0]]>=0):.2f}; '
          f'mean valid share prev {has[0].mean():.2f}, next {has[1].mean():.2f}', flush=True)


if __name__ == '__main__':
    for tag in ['2020_2021', '2021_2022', '2022_2023', '2023_2024', '2024_2025']:
        main(tag)
