"""CAMS forecast AOD on the MAIAC grid for every winter (v2), using v1's latlon() and field_at() unchanged.

Output (data/derived/v2/): cams_hanoi_<w>.npz  cams [frame, 200, 200]   aligned with hanoi_<w>.npz
                           cams_outside_<w>.npz cams [patch, 64, 64]    aligned with outside_<w>.npz["patch"]
Check: 2023-24 must equal v1 data/CAMS/cams_hanoi.npz[:320] and cams_outside_patches.npz.
"""
from pathlib import Path
import importlib.util, sys

import numpy as np
import pandas as pd
import xarray as xr
from scipy.interpolate import RegularGridInterpolator

ROOT = Path(__file__).resolve().parents[1]
spec = importlib.util.spec_from_file_location('v1cams', ROOT / 'week2_aod_pipeline' / '02_map_cams.py')
v1 = importlib.util.module_from_spec(spec); spec.loader.exec_module(v1)
DER, CAMS = ROOT / 'data' / 'derived' / 'v2', ROOT / 'data' / 'CAMS'


def load(tag):
    w = tag[:4] + '-' + tag[7:9]                     # 2020_2021 -> 2020-21
    da = xr.open_dataset(CAMS / f'cams_aod550_{w}.nc')['aod550']
    da = da.transpose('forecast_reference_time', 'forecast_period', 'latitude', 'longitude').sortby('latitude')
    return (da.forecast_reference_time.values, da.forecast_period.values / np.timedelta64(1, 'h'),
            da.latitude.values, da.longitude.values, da.values.astype('float32'))


def main(tag):
    runs, lead, lat, lon, aod = load(tag)
    times = pd.to_datetime(pd.read_csv(DER / f'frames_{tag}.csv').utc).dt.tz_localize(None)
    fields = [v1.field_at(t, runs, lead, aod) for t in times]

    def sample(field, plat, plon):
        f = RegularGridInterpolator((lat, lon), field, method='linear', bounds_error=True)
        return f(np.stack([plat.ravel(), plon.ravel()], -1)).reshape(plat.shape).astype('float32')

    rr, cc = np.meshgrid(np.arange(v1.HANOI[0], v1.HANOI[1]), np.arange(v1.HANOI[2], v1.HANOI[3]), indexing='ij')
    blat, blon = v1.latlon(rr, cc)
    hanoi = np.stack([sample(f, blat, blon) for f in fields])
    with np.load(DER / f'outside_{tag}.npz') as d:
        index = d['patch_index']
    pr, pc = np.meshgrid(np.arange(64), np.arange(64), indexing='ij')
    out = np.stack([sample(fields[f], *v1.latlon(r + pr, c + pc)) for f, r, c in index])
    np.savez_compressed(DER / f'cams_hanoi_{tag}.npz', cams=hanoi)
    np.savez_compressed(DER / f'cams_outside_{tag}.npz', cams=out)
    with np.load(DER / f'hanoi_{tag}.npz') as d:
        m = d['aod']
    ok = np.isfinite(m)
    print(f'{tag}: box {hanoi.shape}, outside {out.shape}; box bias CAMS-MAIAC {(hanoi[ok]-m[ok]).mean():+.3f}, '
          f'r {np.corrcoef(hanoi[ok], m[ok])[0,1]:.2f}', flush=True)
    if tag == '2023_2024':
        with np.load(CAMS / 'cams_hanoi.npz') as d: a = d['cams'][:len(hanoi)]
        with np.load(CAMS / 'cams_outside_patches.npz') as d: b = d['cams']
        print('  matches v1:', np.array_equal(a, hanoi), np.array_equal(b, out))


if __name__ == '__main__':
    for tag in sys.argv[1:] or ['2020_2021', '2021_2022', '2022_2023', '2023_2024', '2024_2025']:
        main(tag)
