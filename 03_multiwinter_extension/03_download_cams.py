"""Download CAMS forecast AOD 550 nm for the three new winters (same request as v1 01_download_cams.py).

Previous day's 12 UTC run, lead times +13..+21 h (valid 01-09 UTC): no same-day assimilation.
Needs the ADS key in ~/.cdsapirc (never in this repo). Output: data/CAMS/cams_aod550_<winter>.nc
"""
from pathlib import Path
import zipfile

import cdsapi

OUT = Path(__file__).resolve().parents[1] / 'data' / 'CAMS'
RUNS = {'2020-21': '2020-11-30/2021-02-27', '2021-22': '2021-11-30/2022-02-27', '2022-23': '2022-11-30/2023-02-27'}

client = cdsapi.Client()
for winter, dates in RUNS.items():
    target = OUT / f'cams_aod550_{winter}.zip'
    if not target.exists():
        client.retrieve('cams-global-atmospheric-composition-forecasts', {
            'variable': ['total_aerosol_optical_depth_550nm'],
            'date': [dates], 'time': ['12:00'], 'type': ['forecast'],
            'leadtime_hour': [str(h) for h in range(13, 22)],
            'area': [30.5, 95, 19.5, 116.5],
            'data_format': 'netcdf_zip',
        }, str(target))
    with zipfile.ZipFile(target) as archive:
        for name in archive.namelist():
            archive.extract(name, OUT)
            (OUT / name).rename(OUT / f'cams_aod550_{winter}.nc')
    print(winter, 'done', flush=True)
