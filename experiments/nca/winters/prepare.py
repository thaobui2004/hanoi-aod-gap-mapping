"""Prepare additional MAIAC training examples without modifying the released split."""
import csv
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, date, timedelta
from pathlib import Path
import re
import sys
import numpy as np
from maiac_data import HANOI, read

ROOT = Path(__file__).resolve().parents[3]
OUT = ROOT / 'data/unet/extra_winters'
BASE = ROOT / 'data/Hanoi_AOD'
SIZE = 64


def extract(path):
    aod, _ = read(path)
    times = re.search(rb'((?:20\d{9}[TA]  )+)\x00', path.read_bytes())[1].split()
    if len(times) != len(aod):
        raise ValueError(path)
    top, bottom, left, right = HANOI
    result = []
    for layer, (stamp, image) in enumerate(zip(times, aod), 1):
        utc = datetime.strptime(stamp[:-1].decode(), '%Y%j%H%M')
        frame = (utc.isoformat() + 'Z', stamp[-1:].decode(), layer, path.name)
        patches = []
        for r in range(0, 1200-SIZE+1, SIZE):
            for c in range(0, 1200-SIZE+1, SIZE):
                if r < bottom and r+SIZE > top and c < right and c+SIZE > left:
                    continue
                patch = image[r:r+SIZE, c:c+SIZE]
                if np.isfinite(patch).mean() >= 0.9:
                    patches.append((r, c, patch.astype('float32')))
        result.append((frame, patches))
    return result


def main(folder):
    OUT.mkdir(parents=True, exist_ok=True)
    paths = {}
    for path in folder.rglob('MCD19A2.A*.h27v06.061.*.hdf'):
        day = datetime.strptime(path.name.split('.')[1][1:], '%Y%j').date()
        if day.month not in (12, 1, 2) or not date(2020,12,1) <= day < date(2023,3,1):
            continue
        if day in paths:
            raise ValueError(f'Duplicate date {day}')
        paths[day] = path
    expected = {date(y,12,1)+timedelta(days=i) for y in range(2020,2023) for i in range(90)}
    expected -= {date(2022,1,i) for i in (13,14,15,20,21)}
    if set(paths) != expected:
        raise ValueError(f'Check dates: {sorted(expected.symmetric_difference(paths))}')
    with (BASE / 'frames.csv').open() as f:
        frames = list(csv.reader(f))
    with np.load(BASE / 'outside.npz') as data:
        patches = list(data['patch'])
        index = list(data['patch_index'])
    # Append frames so original patch, donor and evaluation frame IDs stay unchanged.
    with ThreadPoolExecutor(3) as pool:
        for i, group in enumerate(pool.map(extract, [paths[d] for d in sorted(paths)]), 1):
            for frame, items in group:
                fid = len(frames)-1
                frames.append((fid, *frame))
                for r, c, patch in items:
                    index.append((fid, r, c))
                    patches.append(patch)
            if i in (90,175,265):
                print(i, 'files, cumulative patches including original:', len(patches), flush=True)
    with (OUT/'frames.csv').open('w', newline='') as f:
        csv.writer(f).writerows(frames)
    np.savez_compressed(OUT/'patches.npz', patch=np.stack(patches), patch_index=np.array(index))


if __name__ == '__main__':
    main(Path(sys.argv[1]))
