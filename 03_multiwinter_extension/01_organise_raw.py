"""Add winter 2024-25 to data/raw/maiac/ in the same layout as the downloaded winters.

Files are HARD LINKS to data/Nasa/ (no extra disk space; data/Nasa stays intact because the
early pilot scripts read it). Writes manifest.csv (date, winter, relative_path, bytes,
overpasses, sha256) and README.md. Then re-checks every manifest of all five winters.
"""
from pathlib import Path
import datetime as dt, hashlib, os, re, sys

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'Hanoi_AOD'))
import maiac_data

RAW = ROOT / 'data' / 'raw' / 'maiac'


def doy_date(name):
    m = re.search(r'\.A(\d{4})(\d{3})\.', name)
    return dt.date(int(m[1]), 1, 1) + dt.timedelta(int(m[2]) - 1)


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def add_test_winter():
    out = RAW / 'winter_2024_2025'
    rows = []
    for src in sorted((ROOT / 'data' / 'Nasa').rglob('*.hdf')):
        d = doy_date(src.name)
        if not (dt.date(2024, 12, 1) <= d <= dt.date(2025, 2, 28)):
            continue
        dst = out / d.strftime('%Y-%m') / src.name
        dst.parent.mkdir(parents=True, exist_ok=True)
        if not dst.exists():
            os.link(src, dst)
        aod, _ = maiac_data.read(dst, crop=maiac_data.HANOI)
        rows.append(dict(date=d.isoformat(), winter='Winter_2024_2025', relative_path=str(dst.relative_to(out)),
                         bytes=dst.stat().st_size, overpasses=aod.shape[0], sha256=sha(dst)))
    m = pd.DataFrame(rows)
    m.to_csv(out / 'manifest.csv', index=False)
    (out / 'README.md').write_text(
        '# Hanoi MAIAC winter satellite data\n\nSame product and layout as the other winters '
        '(MCD19A2 C6.1, tile h27v06, https://doi.org/10.5067/MODIS/MCD19A2.061). Files are hard links '
        'to data/Nasa/.\n\n## 2024-2025\n\n'
        f'{len(m)} daily files and {m.overpasses.sum()} overpasses. v1 TEST winter: opened once on '
        '19 Dec 2026. In v2 it is used only as a labelled post-hoc second look, never for training, '
        'tuning or model selection.\n')
    print(f'2024-25: {len(m)} files, {m.overpasses.sum()} overpasses')


def check_all():
    for w in sorted(RAW.glob('winter_*')):
        m = pd.read_csv(w / 'manifest.csv')
        bad = [r.relative_path for r in m.itertuples() if sha(w / r.relative_path) != r.sha256]
        on_disk = {str(p.relative_to(w)) for p in w.rglob('*.hdf')}
        extra = on_disk - set(m.relative_path)
        print(f'{w.name}: {len(m)} files, {m.overpasses.sum()} overpasses, '
              f'{"checksums OK" if not bad else f"{len(bad)} BAD"}, {len(extra)} files not in manifest')


if __name__ == '__main__':
    add_test_winter()
    check_all()
