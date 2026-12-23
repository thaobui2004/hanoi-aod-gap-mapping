"""Download CAMS forecast AOD at 550 nm for both winters.

Uses the previous day's 12 UTC forecast run, steps +13 to +21 h (valid 01-09 UTC),
so no observation from the overpass day has been assimilated (avoids leakage).
Needs a free ADS account with the API key in ~/.cdsapirc (never in this repo).
"""
from pathlib import Path
import zipfile

import cdsapi

OUT = Path(__file__).resolve().parents[1] / 'data' / 'CAMS'
OUT.mkdir(parents=True, exist_ok=True)

# Forecast start dates = the day before each overpass date (Dec-Feb of both winters).
RUNS = {'2023-24': '2023-11-30/2024-02-28', '2024-25': '2024-11-30/2025-02-27'}

client = cdsapi.Client()
for winter, dates in RUNS.items():
    target = OUT / f'cams_aod550_{winter}.zip'
    if not target.exists():
        client.retrieve('cams-global-atmospheric-composition-forecasts', {
            'variable': ['total_aerosol_optical_depth_550nm'],
            'date': [dates], 'time': ['12:00'], 'type': ['forecast'],
            'leadtime_hour': [str(h) for h in range(13, 22)],
            'area': [30.5, 95, 19.5, 116.5],          # N, W, S, E: whole tile h27v06
            'data_format': 'netcdf_zip',
        }, str(target))
    with zipfile.ZipFile(target) as archive:
        for name in archive.namelist():
            archive.extract(name, OUT)
            (OUT / name).rename(OUT / f'cams_aod550_{winter}.nc')
    print(winter, 'done')
