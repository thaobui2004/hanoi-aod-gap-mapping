"""Build v1-format derived arrays for every winter in data/raw/maiac/ (step 1 of docs/26).

Per winter, written to data/derived/v2/:
  frames_<w>.csv   frame, utc, platform, layer_1based, source  (frame ids restart at 0 per winter)
  hanoi_<w>.npz    aod float32 [frame, 200, 200] (NaN = not usable), cloud bool (QA class 3)
  outside_<w>.npz  patch / patch_index: 64x64 tile cells (64-grid) not touching the Hanoi box, >= 90% valid
                   mask / mask_index:   64x64 cloud-flag cells (same grid, outside box), cloud share 0.20-0.65
QA rules and the outside-box grid are those of the v1 arrays (data/Hanoi_AOD). With --verify the
2023-24 output is compared with v1 (hanoi.npz frames 0-319, outside.npz) and must match exactly.
"""
from pathlib import Path
import argparse, re, sys

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'Hanoi_AOD'))
import maiac_data

RAW, OUT = ROOT / 'data' / 'raw' / 'maiac', ROOT / 'data' / 'derived' / 'v2'
R0, R1, C0, C1 = maiac_data.HANOI
P = 64
CELLS = [(r, c) for r in range(0, 1200 - P + 1, P) for c in range(0, 1200 - P + 1, P)
         if not (r + P > R0 and r < R1 and c + P > C0 and c < C1)]


def overpass_times(path, day):
    stamps = re.findall(rb'(\d{7})(\d{4})([TA])', path.read_bytes())
    seen = []
    for d, hm, plat in stamps:
        s = (d.decode(), hm.decode(), plat.decode())
        if s[0] == day and s not in seen:
            seen.append(s)
    return seen


def build(winter):
    files = sorted((RAW / winter).rglob('*.hdf'), key=lambda p: p.name)
    frames, aods, clouds, pi, patches, mi, masks = [], [], [], [], [], [], []
    for path in files:
        day = re.search(r'\.A(\d{7})\.', path.name)[1]
        aod, cloud = maiac_data.read(path)
        stamps = overpass_times(path, day)
        if len(stamps) != aod.shape[0]:
            raise ValueError(f'{path.name}: {len(stamps)} time stamps for {aod.shape[0]} layers')
        for k, (d, hm, plat) in enumerate(stamps):
            f = len(frames)
            utc = pd.Timestamp(f'{d[:4]}-01-01') + pd.Timedelta(days=int(d[4:]) - 1, hours=int(hm[:2]), minutes=int(hm[2:]))
            frames.append(dict(frame=f, utc=utc.strftime('%Y-%m-%dT%H:%M:%SZ'), platform=plat, layer_1based=k + 1, source=path.name))
            aods.append(aod[k, R0:R1, C0:C1].astype('float32')); clouds.append(cloud[k, R0:R1, C0:C1])
            valid = np.isfinite(aod[k])
            for r, c in CELLS:
                if valid[r:r + P, c:c + P].mean() >= 0.9:
                    pi.append((f, r, c)); patches.append(aod[k, r:r + P, c:c + P].astype('float32'))
                share = cloud[k, r:r + P, c:c + P].mean()
                if 0.2 <= share <= 0.65:
                    mi.append((f, r, c)); masks.append(cloud[k, r:r + P, c:c + P])
    OUT.mkdir(parents=True, exist_ok=True)
    tag = winter.replace('winter_', '')
    pd.DataFrame(frames).to_csv(OUT / f'frames_{tag}.csv', index=False)
    np.savez_compressed(OUT / f'hanoi_{tag}.npz', aod=np.stack(aods), cloud=np.stack(clouds))
    np.savez_compressed(OUT / f'outside_{tag}.npz', patch=np.stack(patches), patch_index=np.array(pi),
                        mask=np.stack(masks), mask_index=np.array(mi))
    print(f'{winter}: {len(frames)} frames, {len(patches)} clear outside patches, {len(masks)} donor masks', flush=True)


def verify():
    h1, o1 = np.load(ROOT / 'data' / 'Hanoi_AOD' / 'hanoi.npz'), np.load(ROOT / 'data' / 'Hanoi_AOD' / 'outside.npz')
    h2, o2 = np.load(OUT / 'hanoi_2023_2024.npz'), np.load(OUT / 'outside_2023_2024.npz')
    f1 = pd.read_csv(ROOT / 'data' / 'Hanoi_AOD' / 'frames.csv').iloc[:len(h2['aod'])]
    f2 = pd.read_csv(OUT / 'frames_2023_2024.csv')
    n = len(h2['aod'])
    checks = {
        'frames.csv': f1[['utc', 'platform', 'layer_1based', 'source']].equals(f2[['utc', 'platform', 'layer_1based', 'source']]),
        'hanoi aod': np.array_equal(h1['aod'][:n], h2['aod'], equal_nan=True),
        'hanoi cloud': np.array_equal(h1['cloud'][:n], h2['cloud']),
        'outside patch_index': np.array_equal(o1['patch_index'], o2['patch_index']),
        'outside patch': np.array_equal(o1['patch'], o2['patch'], equal_nan=True),
        'outside mask_index': np.array_equal(o1['mask_index'], o2['mask_index']),
        'outside mask': np.array_equal(o1['mask'], o2['mask']),
    }
    for k, ok in checks.items():
        print(f'  {"MATCH" if ok else "DIFFERENT"}  {k}')
    return all(checks.values())


if __name__ == '__main__':
    ap = argparse.ArgumentParser()
    ap.add_argument('--winters', nargs='*', default=[p.name for p in sorted(RAW.glob('winter_*'))])
    ap.add_argument('--verify', action='store_true')
    a = ap.parse_args()
    for w in a.winters:
        build(w)
    if a.verify:
        sys.exit(0 if verify() else 1)
