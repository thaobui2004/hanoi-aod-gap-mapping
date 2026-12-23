"""PM2.5 station data for the real-cloud check (OpenAQ). No test-set scoring happens here.

1. Find PM2.5 stations inside the 200 x 200 km Hanoi box (OpenAQ API v3; needs a free API key).
2. Download their hourly PM2.5 for Dec-Feb of both winters from the public OpenAQ S3 archive (no key).
3. Match each station to every MODIS overpass: station pixel AOD (if retrieved), cloud flag,
   and PM2.5 averaged within +/- 1 h of the overpass.
4. Report coverage per winter and, for winter 2023-24 only, how well clear-sky AOD tracks PM2.5.
   For winter 2024-25 it only counts natural-gap overpasses (cloud over the station); AOD is not used.

The API key is read from the environment variable OPENAQ_API_KEY or from ~/.openaq_key (chmod 600).
Never put it in this file, a notebook, or the repo.
Output: data/OpenAQ/{stations.csv, pm25_hourly.csv.gz, station_overpass.csv}   (not stored in git)
"""
from pathlib import Path
import gzip, io, json, os, re, time, urllib.request, urllib.error

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
DATA, OUT = ROOT / 'data' / 'Hanoi_AOD', ROOT / 'data' / 'OpenAQ'
API = 'https://api.openaq.org/v3'
S3 = 'https://openaq-data-archive.s3.amazonaws.com'
BOX = (977, 1177, 953, 1153)                     # tile rows / cols of hanoi.npz (end exclusive)
BBOX = (104.35, 20.18, 107.33, 21.86)            # lon/lat rectangle that encloses the box
MONTHS = [(2023, 12), (2024, 1), (2024, 2), (2024, 12), (2025, 1), (2025, 2)]
PM25_ID, WINDOW_H = 2, 1.0
R, TILE = 6371007.181, 1111950.5197665           # MODIS sinusoidal sphere radius, tile size (m)
PIX = TILE / 1200


def api_key():
    key = os.environ.get('OPENAQ_API_KEY')
    path = Path.home() / '.openaq_key'
    if not key and path.exists():
        if path.stat().st_mode & 0o077:
            raise SystemExit(f'{path} is readable by others. Run: chmod 600 {path}')
        key = path.read_text().strip()
    if not key:
        raise SystemExit('No OpenAQ API key. Create one at https://explore.openaq.org (free), then save it '
                         'in ~/.openaq_key with chmod 600 (see docs/06_reproduce.md).')
    return key


def get(url, headers=None, tries=6):
    for k in range(tries):
        try:
            with urllib.request.urlopen(urllib.request.Request(url, headers=headers or {}), timeout=60) as r:
                return r.read()
        except urllib.error.HTTPError as e:
            if e.code == 404:
                return None
            if e.code not in (429, 500, 502, 503) or k == tries - 1:
                raise
        except (urllib.error.URLError, OSError):         # connection reset / timeout: retry
            if k == tries - 1:
                raise
        time.sleep(2 ** k)


def to_pixel(lat, lon, h=27, v=6):
    """Lat/lon (degrees) -> row/col in the Hanoi box (MODIS sinusoidal, tile h27v06)."""
    lat_r = np.radians(lat)
    x, y = R * np.radians(lon) * np.cos(lat_r), R * lat_r
    col = np.floor((x + 20015109.354 - h * TILE) / PIX).astype(int) - BOX[2]
    row = np.floor((10007554.677 - v * TILE - y) / PIX).astype(int) - BOX[0]
    return row, col


def find_stations(key):
    q = f'{API}/locations?bbox={",".join(map(str, BBOX))}&parameters_id={PM25_ID}&limit=1000'
    rows = []
    for loc in json.loads(get(q, {'X-API-Key': key}))['results']:
        for s in loc.get('sensors', []):
            if s['parameter']['name'] == 'pm25':
                rows.append(dict(location_id=loc['id'], name=loc['name'], provider=(loc.get('provider') or {}).get('name'),
                                 lat=loc['coordinates']['latitude'], lon=loc['coordinates']['longitude'],
                                 sensor_id=s['id'], first=(loc.get('datetimeFirst') or {}).get('utc'),
                                 last=(loc.get('datetimeLast') or {}).get('utc')))
    st = pd.DataFrame(rows)
    if st.empty:
        return st
    st['row'], st['col'] = to_pixel(st.lat.values, st.lon.values)
    inside = st.row.between(0, BOX[1] - BOX[0] - 1) & st.col.between(0, BOX[3] - BOX[2] - 1)
    st = st[inside].reset_index(drop=True)
    # Keep sensors whose reported active period overlaps Dec 2023 - Feb 2025 (unknown period: keep).
    first, last = pd.to_datetime(st['first'], utc=True), pd.to_datetime(st['last'], utc=True)
    overlap = (first.isna() | (first < pd.Timestamp('2025-03-01', tz='UTC'))) & \
              (last.isna() | (last >= pd.Timestamp('2023-12-01', tz='UTC')))
    return st[overlap].reset_index(drop=True)


def download(location_id):
    """Hourly records for one location from the public S3 archive, Dec-Feb of both winters (cached)."""
    cache = OUT / 'cache' / f'location_{location_id}.csv.gz'
    if cache.exists():
        return pd.read_csv(cache)
    from concurrent.futures import ThreadPoolExecutor
    names = []
    for y, m in MONTHS:
        prefix = f'records/csv.gz/locationid={location_id}/year={y}/month={m:02d}/'
        listing = get(f'{S3}/?list-type=2&prefix={prefix}')
        names += re.findall(r'<Key>([^<]+)</Key>', listing.decode() if listing else '')
    with ThreadPoolExecutor(16) as pool:
        raws = list(pool.map(lambda n: get(f'{S3}/{n}'), names))
    parts = [pd.read_csv(io.BytesIO(gzip.decompress(r))) for r in raws if r]
    out = pd.concat(parts, ignore_index=True) if parts else pd.DataFrame(columns=['location_id', 'parameter', 'datetime', 'value'])
    cache.parent.mkdir(parents=True, exist_ok=True)
    out.to_csv(cache, index=False)
    return out


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    st = find_stations(api_key())
    print(f'{len(st)} PM2.5 sensors inside the Hanoi box')
    if st.empty:
        print('No usable stations: the real-cloud check is dropped and stated as a limitation.')
        return
    st.to_csv(OUT / 'stations.csv', index=False)

    hourly = []
    for loc in st.location_id.unique():
        d = download(loc)
        if len(d):
            d = d[d.parameter == 'pm25']
            hourly.append(d)
        print(f'  location {loc}: {len(d)} PM2.5 records')
    hourly = pd.concat(hourly, ignore_index=True) if hourly else pd.DataFrame()
    if hourly.empty:
        print('No hourly PM2.5 in Dec-Feb of either winter.')
        return
    hourly['time'] = pd.to_datetime(hourly.datetime, utc=True).dt.tz_localize(None)
    hourly = hourly[(hourly.value >= 0) & (hourly.value < 1000)]
    hourly.to_csv(OUT / 'pm25_hourly.csv.gz', index=False)

    # Match stations to overpasses.
    frames = pd.read_csv(DATA / 'frames.csv')
    frames['time'] = pd.to_datetime(frames.utc).dt.tz_localize(None)
    frames['winter'] = np.where(frames.time < '2024-07-01', '2023-24', '2024-25')
    with np.load(DATA / 'hanoi.npz') as f:
        aod, cloud = f['aod'], f['cloud']
    rows = []
    for s in st.drop_duplicates('location_id').itertuples():
        h = hourly[hourly.location_id == s.location_id].set_index('time').value.sort_index()
        for fr in frames.itertuples():
            win = h[(h.index >= fr.time - pd.Timedelta(hours=WINDOW_H)) & (h.index <= fr.time + pd.Timedelta(hours=WINDOW_H))]
            a = aod[fr.frame, s.row, s.col]
            rows.append(dict(location_id=s.location_id, frame=fr.frame, time=fr.time, winter=fr.winter,
                             pm25=win.mean() if len(win) else np.nan, cloudy=bool(cloud[fr.frame, s.row, s.col]),
                             aod=a if fr.winter == '2023-24' else np.nan))   # test-winter AOD is not used here
    match = pd.DataFrame(rows)
    match.to_csv(OUT / 'station_overpass.csv', index=False)

    summary = match[match.pm25.notna()].groupby(['location_id', 'winter']).agg(
        overpasses=('frame', 'size'), cloudy=('cloudy', 'sum'), days=('time', lambda t: t.dt.date.nunique()))
    summary.to_csv(ROOT / '02_core_study' / 'results' / 'openaq_coverage.csv')
    print('\nOverpasses with PM2.5 (and how many had cloud over the station):')
    print(summary.to_string())
    clear = match[(match.winter == '2023-24') & match.pm25.notna() & match.aod.notna()]
    if len(clear) >= 10:
        from scipy.stats import spearmanr
        r, p = spearmanr(clear.aod, clear.pm25)
        print(f'\nWinter 2023-24, clear sky: AOD vs PM2.5 Spearman r = {r:.2f} (n = {len(clear)}, p = {p:.3g})')
        (ROOT / '02_core_study' / 'results' / 'openaq_clear_sky_2023-24.json').write_text(
            json.dumps(dict(spearman_r=round(float(r), 3), p=round(float(p), 4), n=int(len(clear)))))
    print('saved', sorted(p.name for p in OUT.iterdir()))


if __name__ == '__main__':
    main()
