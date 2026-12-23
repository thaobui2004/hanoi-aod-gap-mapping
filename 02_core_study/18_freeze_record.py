"""Write the freeze record before the single test run (done on 18 Dec 2026; the test was opened on 19 Dec 2026).

Records SHA-256 prefixes of the frozen config, every script that the test run executes or imports,
every checkpoint and every input data file. 10_evaluate_test.py --split test refuses to run if any of
these changed after the freeze. Run only after 10_evaluate_test.py --split val prints ALL MATCH.
Output: results/freeze_record.json
"""
from pathlib import Path
from datetime import datetime, timezone
import hashlib, json, subprocess

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
SCRIPTS = ['04_build_cases.py', '04c_build_anchored_cases.py', '05_train_unet.py', '10_evaluate_test.py',
           '12_real_cloud_check.py', '13_cloud_scenarios.py', '14_scenario_figure.py', '16_report_tables.py']
DATA = ['data/Hanoi_AOD/hanoi.npz', 'data/Hanoi_AOD/outside.npz', 'data/Hanoi_AOD/frames.csv',
        'data/CAMS/cams_hanoi.npz', '01_preliminary_analysis/results/cases.csv', '01_preliminary_analysis/splits/preliminary_config.json',
        'data/OpenAQ/stations.csv', 'data/OpenAQ/station_overpass.csv']


def sha(path):
    h = hashlib.sha256()
    with open(path, 'rb') as f:
        for block in iter(lambda: f.read(1 << 20), b''):
            h.update(block)
    return h.hexdigest()[:16]


def record():
    return dict(frozen_config=sha(HERE / 'frozen_config.json'),
                scripts={s: sha(HERE / s) for s in SCRIPTS},
                checkpoints={p.name: sha(p) for p in sorted((HERE / 'checkpoints').glob('*.pt'))},
                data={d: sha(ROOT / d) for d in DATA})


def main():
    check = (HERE / 'results' / 'valcheck_reproduction.csv').read_text()
    assert 'False' not in check, 'validation dry run does not match: do not freeze'
    rec = record() | dict(frozen_utc=datetime.now(timezone.utc).isoformat(timespec='seconds'),
                          test_open_date='2026-12-19',
                          git_commit_before_freeze=subprocess.run(['git', 'rev-parse', 'HEAD'], cwd=ROOT,
                                                                  capture_output=True, text=True).stdout.strip(),
                          note='Freeze for the single test run. Any change to the hashed files blocks the test run.')
    (HERE / 'results' / 'freeze_record.json').write_text(json.dumps(rec, indent=2))
    print('freeze record written:', rec['frozen_config'], len(rec['scripts']), 'scripts,',
          len(rec['checkpoints']), 'checkpoints,', len(rec['data']), 'data files')


if __name__ == '__main__':
    main()
