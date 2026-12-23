"""Map CAMS forecast AOD onto the MAIAC 1 km sinusoidal grid and each overpass time.

Outputs (data/CAMS/):
  cams_hanoi.npz            cams: (625, 200, 200), aligned with hanoi.npz["aod"]
  cams_outside_patches.npz  cams: (5340, 64, 64), aligned with outside.npz["patch"]
  cams_vs_maiac.csv         per-winter agreement on valid MAIAC pixels
"""
from pathlib import Path

import numpy as np
import pandas as pd
import xarray as xr
from scipy.interpolate import RegularGridInterpolator

ROOT = Path(__file__).resolve().parents[1]
DATA, CAMS = ROOT / 'data' / 'Hanoi_AOD', ROOT / 'data' / 'CAMS'
HANOI = (977, 1177, 953, 1153)

# MODIS sinusoidal grid constants (tile h27v06, 1200 x 1200 pixels).
R, TILE, H, V = 6371007.181, 1111950.5197665, 27, 6
PIX = TILE / 1200


def latlon(rows, cols):
    """Latitude/longitude (degrees) of pixel centres; rows and cols broadcast."""
    x = (H - 18) * TILE + (cols + 0.5) * PIX
    y = (9 - V) * TILE - (rows + 0.5) * PIX
    lat = y / R
    return np.degrees(lat), np.degrees(x / (R * np.cos(lat)))


def load_cams():
    """Return (run_times, lead_hours, lat, lon, aod[run, lead, lat, lon]) for both winters."""
    parts = []
    for path in sorted(CAMS.glob('cams_aod550_*.nc')):
        ds = xr.open_dataset(path)
        da = ds['aod550'].transpose('forecast_reference_time', 'forecast_period', 'latitude', 'longitude')
        parts.append(da)
    da = xr.concat(parts, 'forecast_reference_time').sortby('latitude')
    lead = da.forecast_period.values / np.timedelta64(1, 'h')
    return (da.forecast_reference_time.values, lead, da.latitude.values, da.longitude.values,
            da.values.astype('float32'))


def field_at(utc, runs, lead, aod):
    """CAMS 2-D field at an overpass time: previous day's 12 UTC run, linear in lead time."""
    run = (utc.normalize() - pd.Timedelta(days=1) + pd.Timedelta(hours=12)).to_datetime64()
    k = np.where(runs == run)[0]
    if not len(k):
        raise ValueError(f'No CAMS run for {utc}')
    hours = (utc.to_datetime64() - run) / np.timedelta64(1, 'h')
    i = int(np.clip(np.searchsorted(lead, hours) - 1, 0, len(lead) - 2))
    w = float(np.clip((hours - lead[i]) / (lead[i + 1] - lead[i]), 0, 1))
    return (1 - w) * aod[k[0], i] + w * aod[k[0], i + 1]


def main():
    frames = pd.read_csv(DATA / 'frames.csv')
    times = pd.to_datetime(frames.utc).dt.tz_localize(None)
    runs, lead, lat, lon, aod = load_cams()
    print(f'CAMS: {len(runs)} runs, lead {lead.min():.0f}-{lead.max():.0f} h, grid {len(lat)} x {len(lon)}')

    fields = [field_at(t, runs, lead, aod) for t in times]

    def sample(field, plat, plon):
        f = RegularGridInterpolator((lat, lon), field, method='linear', bounds_error=True)
        return f(np.stack([plat.ravel(), plon.ravel()], -1)).reshape(plat.shape).astype('float32')

    # Hanoi box: same lat/lon for every pass.
    rr, cc = np.meshgrid(np.arange(HANOI[0], HANOI[1]), np.arange(HANOI[2], HANOI[3]), indexing='ij')
    blat, blon = latlon(rr, cc)
    cams_hanoi = np.stack([sample(f, blat, blon) for f in fields])
    np.savez_compressed(CAMS / 'cams_hanoi.npz', cams=cams_hanoi)

    # Training patches outside the box: each has its own frame and tile position.
    with np.load(DATA / 'outside.npz') as d:
        index, patches = d['patch_index'], d['patch']
    pr, pc = np.meshgrid(np.arange(64), np.arange(64), indexing='ij')
    cams_out = np.stack([sample(fields[f], *latlon(r + pr, c + pc)) for f, r, c in index])
    np.savez_compressed(CAMS / 'cams_outside_patches.npz', cams=cams_out)

    # Agreement with valid MAIAC pixels.
    with np.load(DATA / 'hanoi.npz') as d:
        maiac = d['aod']
    winter = np.where(times < '2024-07-01', '2023-24', '2024-25')
    rows = []
    for name, sel in [('2023-24 Hanoi box', winter == '2023-24'), ('2024-25 Hanoi box', winter == '2024-25')]:
        m, c = maiac[sel], cams_hanoi[sel]
        ok = np.isfinite(m)
        rows.append(dict(set=name, pixels=int(ok.sum()), maiac_mean=m[ok].mean(), cams_mean=c[ok].mean(),
                         bias_cams_minus_maiac=(c[ok] - m[ok]).mean(), mae=np.abs(c[ok] - m[ok]).mean(),
                         r=np.corrcoef(c[ok], m[ok])[0, 1]))
    ok = np.isfinite(patches)
    rows.append(dict(set='2023-24 training patches', pixels=int(ok.sum()), maiac_mean=patches[ok].mean(),
                     cams_mean=cams_out[ok].mean(), bias_cams_minus_maiac=(cams_out[ok] - patches[ok]).mean(),
                     mae=np.abs(cams_out[ok] - patches[ok]).mean(), r=np.corrcoef(cams_out[ok], patches[ok])[0, 1]))
    table = pd.DataFrame(rows).round(4)
    table.to_csv(CAMS / 'cams_vs_maiac.csv', index=False)
    print(table.to_string(index=False))
    print('Saved cams_hanoi.npz', cams_hanoi.shape, 'and cams_outside_patches.npz', cams_out.shape)


if __name__ == '__main__':
    main()
