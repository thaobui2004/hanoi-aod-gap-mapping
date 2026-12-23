"""Verify the pre-registration freeze after the v1.1.0 folder rename.

The frozen hashes in 02_core_study/results/freeze_record.json (v1, frozen 18 Dec 2026) and
03_multiwinter_extension/protocol_v2.json (v2, frozen 19 Dec 2026) were computed on the v1.0.0 layout. Release
v1.1.0 renamed the stage folders and three files, which changed path strings inside some frozen files. It also
changed exactly one code block: the test guard in 02_core_study/10_evaluate_test.py now calls record() below
instead of 18_freeze_record.record().

To verify, this script maps each frozen file back to its v1.0.0 form:
1. undo the PATCHES, which are exact text replacements;
2. undo the RENAMES, which are exact text replacements, all listed below;
3. hash the result and compare it with the frozen record.

Binary files (checkpoints, .npz, .csv data) are hashed as they are. For byte-exact files, use git tag v1.0.0.

    python verify_freeze.py      # prints one line per frozen file; exit code 1 on any mismatch
"""
from pathlib import Path
import hashlib
import json
import sys

ROOT = Path(__file__).resolve().parent

# (v1.0.0 text, v1.1.0 text). Applied old -> new by the rename, and undone new -> old here, in reverse order.
RENAMES = [
    ('week1_aod_pipeline', '01_preliminary_analysis'),
    ('week2_aod_pipeline', '02_core_study'),
    ('week3_multiwinter', '03_multiwinter_extension'),
    ('Week1_AOD_Pipeline.ipynb', 'preliminary_analysis.ipynb'),
    ('week1_config.json', 'preliminary_config.json'),
    ('week1_splits.npz', 'preliminary_splits.npz'),
    ('Week 1', 'Stage 1'),
    ('Week 2', 'Stage 2'),
]
# The only non-rename code change to a frozen file: the test guard uses the path-normalised record() below.
PATCHES = {
    '02_core_study/10_evaluate_test.py': [(
        "    spec_f = importlib.util.spec_from_file_location('fr', HERE / '18_freeze_record.py')\n",
        "    spec_f = importlib.util.spec_from_file_location('fr', ROOT / 'verify_freeze.py')  # v1.1.0: path-normalised\n",
    )],
}
TEXT = {'.py', '.json', '.sh', '.md', '.txt'}
V1 = ROOT / '02_core_study'
V2 = ROOT / '03_multiwinter_extension'


def new_path(old):
    """v1.0.0 relative path -> v1.1.0 relative path."""
    p = old
    for a, b in RENAMES[:6]:
        p = p.replace(a, b)
    return p


def original_bytes(path):
    """Bytes of a frozen file as they were in v1.0.0 (renames and patches undone)."""
    data = path.read_bytes()
    if path.suffix not in TEXT:
        return data
    text = data.decode()
    rel = path.relative_to(ROOT).as_posix()
    for old, new in PATCHES.get(rel, []):
        assert text.count(new) == 1, f'{rel}: documented patch not found'
        text = text.replace(new, old)
    for old, new in reversed(RENAMES):
        text = text.replace(new, old)
    return text.encode()


def sha16(path):
    return hashlib.sha256(original_bytes(path)).hexdigest()[:16]


def record():
    """Same structure and keys as 02_core_study/18_freeze_record.record(), hashed on the v1.0.0 form.
    Used by the test guard in 10_evaluate_test.py. Missing files raise FileNotFoundError, as before."""
    fr = json.loads((V1 / 'results' / 'freeze_record.json').read_text())
    return dict(frozen_config=sha16(V1 / 'frozen_config.json'),
                scripts={s: sha16(V1 / s) for s in fr['scripts']},
                checkpoints={p.name: sha16(p) for p in sorted((V1 / 'checkpoints').glob('*.pt'))},
                data={d: sha16(ROOT / new_path(d)) for d in fr['data']})


def main():
    rows, bad = [], 0

    def check(label, path, want, note=''):
        nonlocal bad
        if not path.exists():
            rows.append((label, 'not shipped', note or 'not distributed with the release'))
            return
        got = sha16(path)
        ok = got == want[:16]
        if not ok and note:
            rows.append((label, 'DEVIATION', note))
            return
        bad += not ok
        rows.append((label, 'ok' if ok else f'MISMATCH {got} != {want[:16]}', ''))

    fr = json.loads((V1 / 'results' / 'freeze_record.json').read_text())
    check('v1 frozen_config.json', V1 / 'frozen_config.json', fr['frozen_config'])
    for s, h in fr['scripts'].items():
        check(f'v1 script {s}', V1 / s, h)
    for c, h in fr['checkpoints'].items():
        check(f'v1 checkpoint {c}', V1 / 'checkpoints' / c, h)
    for d, h in fr['data'].items():
        note = ('station data are not redistributed (licence); see 02_core_study/11_openaq_stations.py'
                if 'OpenAQ' in d else 'rebuilt by 02_core_study/02_map_cams.py or the demo notebook'
                if d.endswith('cams_hanoi.npz') else '')
        check(f'v1 data {new_path(d)}', ROOT / new_path(d), h, note if 'OpenAQ' in d or d.endswith('cams_hanoi.npz') else '')

    pv = json.loads((V2 / 'protocol_v2.json').read_text())['freeze']
    for s, h in pv['scripts'].items():
        note = ('logged reporting-only fix (segment MAE), see 03_multiwinter_extension/ADDENDA.md'
                if s == '09_summarise.py' else '')
        check(f'v2 script {s}', V2 / s, h, note)
    for d, h in pv['data'].items():
        check(f'v2 data {d}', ROOT / 'data' / 'derived' / 'v2' / d, h, 'derived arrays are rebuilt from raw MAIAC (see 03_multiwinter_extension/README.md)')

    width = max(len(r[0]) for r in rows)
    for label, status, note in rows:
        print(f'{label:{width}s}  {status}' + (f'  ({note})' if note else ''))
    n_ok = sum(r[1] == 'ok' for r in rows)
    print(f'\n{n_ok} files verified, {bad} mismatches, '
          f'{sum(r[1] == "not shipped" for r in rows)} not shipped, {sum(r[1] == "DEVIATION" for r in rows)} documented deviation(s)')
    sys.exit(1 if bad else 0)


if __name__ == '__main__':
    main()
