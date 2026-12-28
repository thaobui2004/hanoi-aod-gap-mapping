"""Checks for the post-release scripts and safety guards. They never write inside the repository."""
from pathlib import Path
import hashlib
import importlib.util
import os
import shutil
import subprocess

import numpy as np
import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parents[1]
V1 = ROOT / '02_core_study'
V2 = ROOT / '03_multiwinter_extension'
FOLDS = ['hold2023_2024', 'hold2022_2023', 'hold2021_2022', 'hold2020_2021', 'alldev']
MODELS = ['fill', 'segment', 'fill_cams', 'fill_time']


def load(path):
    spec = importlib.util.spec_from_file_location('m' + path.stem, path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


# --- empty-date sensitivity -------------------------------------------------------------------------------

@pytest.mark.parametrize('method, published, common, empty_is_1', [
    ('IDW', .7282, .7282, .7476),
    ('Time-based fill', .4116, .4433, .4116),
    ('U-Net fill', .7338, .7338, .7528),
])
def test_sensitivity_test_split(method, published, common, empty_is_1):
    r = load(V1 / '22_empty_date_sensitivity.py').sensitivity('test').set_index('method').loc[method]
    assert (round(r.published, 4), round(r['common'], 4), round(r.empty_is_1, 4)) == (published, common, empty_is_1)


def test_sensitivity_date_counts():
    mod = load(V1 / '22_empty_date_sensitivity.py')
    t = mod.sensitivity('test').set_index('method')
    assert (t.loc['IDW', 'dates_published'], t.loc['IDW', 'dates']) == (26, 28)
    v = mod.sensitivity('val').set_index('method')
    assert (v.loc['IDW', 'dates_published'], v.loc['IDW', 'dates']) == (11, 17)


def test_stored_sensitivity_table_is_current():
    mod = load(V1 / '22_empty_date_sensitivity.py')
    new = pd.concat([mod.sensitivity(s) for s in mod.SPLITS], ignore_index=True).round(4)
    pd.testing.assert_frame_equal(pd.read_csv(V1 / 'results' / 'sensitivity_empty_dates.csv'), new, check_dtype=False)


# --- everything-is-high reference -------------------------------------------------------------------------

def high_table():
    return pd.read_csv(V1 / 'results' / 'sensitivity_high_everywhere.csv').set_index(
        ['split', 'pixels', 'quantity', 'date_set'])


@pytest.mark.parametrize('key, value, dates', [
    (('test', 'full_cloud', 'everything high', 'all_dates'), .4619, 28),
    (('test', 'full_cloud', 'everything high', 'cams_dates'), .4974, 26),
    (('test', 'full_cloud', 'CAMS raw', 'all_dates'), .5056, 26),
    (('val', 'full_cloud', 'everything high', 'all_dates'), .0617, 17),
    (('val', 'full_cloud', 'everything high', 'cams_dates'), .0873, 12),
    (('val', 'full_cloud', 'CAMS raw', 'all_dates'), .1609, 12),
    (('test', 'benchmark', 'everything high', 'table_dates'), .4906, 26),
    (('val', 'benchmark', 'everything high', 'table_dates'), .0965, 11),
])
def test_high_everywhere_values(key, value, dates):
    r = high_table().loc[key]
    assert (round(r.value, 4), r.dates) == (value, dates)


def test_high_everywhere_script_reproduces_table(tmp_path):
    """Needs cams_hanoi.npz (git-ignored; rebuild with 02_map_cams.py, or point CAMS_HANOI_NPZ at a copy)."""
    cams = Path(os.environ.get('CAMS_HANOI_NPZ', ROOT / 'data' / 'CAMS' / 'cams_hanoi.npz'))
    if not cams.exists():
        pytest.skip('cams_hanoi.npz not available')
    mod = load(V1 / '23_high_everywhere_reference.py')
    with np.load(ROOT / 'data' / 'Hanoi_AOD' / 'hanoi.npz') as d:
        aod = d['aod']
    with np.load(ROOT / 'data' / 'Hanoi_AOD' / 'outside.npz') as d:
        masks = d['mask']
    with np.load(cams) as d:
        ch = d['cams']
    new = pd.DataFrame(sum((mod.summarise(s, mod.per_date(s, aod, ch, masks)) for s in ('val', 'test')), [])).round(4)
    pd.testing.assert_frame_equal(pd.read_csv(V1 / 'results' / 'sensitivity_high_everywhere.csv'), new,
                                  check_dtype=False)


def test_high_everywhere_logic_on_synthetic_data(tmp_path, monkeypatch):
    """Three dates, no CAMS file: one normal, one with no high truth and a high forecast, one with neither."""
    mod = load(V1 / '23_high_everywhere_reference.py')
    aod = np.full((3, 64, 64), 0.1)
    aod[0, :32] = 0.9                                   # date 1: half of the pixels are high
    cams = np.full((3, 64, 64), 0.1)
    cams[0, :32] = 0.9                                  # exact forecast
    cams[1, :16] = 0.9                                  # false alarm: union not empty, IoU 0
    masks = np.zeros((1, 64, 64), bool)
    masks[0, :, :32] = True
    pd.DataFrame(dict(split='test', frame=[0, 1, 2], row=0, col=0, mask=0,
                      date=['2024-12-01', '2024-12-02', '2024-12-03'])).to_csv(tmp_path / 'cases.csv', index=False)
    mod.CASES = tmp_path / 'cases.csv'
    d = mod.per_date('test', aod, cams, masks)
    np.testing.assert_allclose(d.full_high, [0.5, 0, 0])
    np.testing.assert_allclose(d.benchmark_high, [0.5, 0, 0])
    np.testing.assert_allclose(d.full_cams, [1, 0, np.nan])
    monkeypatch.setattr(mod, 'table_dates', lambda split: {'2024-12-01'})
    t = pd.DataFrame(mod.summarise('test', d)).set_index(['pixels', 'quantity', 'date_set'])
    diff = 'CAMS raw - everything high'
    for date_set, value, dates in (('all_dates', 0.25, 2), ('cams_dates', 0.25, 2),
                                   ('all_dates_empty_is_1', (0.5 + 0 + 1) / 3, 3)):
        r = t.loc[('full_cloud', diff, date_set)]
        assert r.value == pytest.approx(value) and r.dates == dates and r.lo <= r.value <= r.hi
    assert t.loc[('benchmark', 'everything high', 'table_dates')].value == pytest.approx(0.5)


@pytest.mark.parametrize('split, quantity, value', [
    ('test', 'CAMS raw', .5409), ('test', 'CAMS raw - everything high', .0791),
    ('val', 'CAMS raw', .4077), ('val', 'CAMS raw - everything high', .3460),
])
def test_high_everywhere_empty_is_1_values(split, quantity, value):
    assert round(high_table().loc[(split, 'full_cloud', quantity, 'all_dates_empty_is_1')].value, 4) == value


def test_traced_data_facts_match_stored_table():
    mod = load(V1 / '24_traced_numbers.py')
    new = pd.DataFrame(mod.data_facts())
    old = pd.read_csv(V1 / 'results' / 'traced_numbers.csv').head(len(new))
    assert list(old.quantity) == list(new.quantity) and list(old.detail) == list(new.detail)
    np.testing.assert_allclose(old.value, new.value, atol=5e-5)


@pytest.mark.parametrize('explicit_out', [False, True])
def test_traced_numbers_keeps_rerun_rows_without_rerun(tmp_path, monkeypatch, explicit_out):
    """A run without --rerun must not replace a table that holds re-run rows, by default or through --out."""
    mod = load(V1 / '24_traced_numbers.py')
    stored = tmp_path / 'traced_numbers.csv'
    shutil.copy(V1 / 'results' / 'traced_numbers.csv', stored)
    before = stored.read_bytes()
    monkeypatch.setattr(mod, 'RES', tmp_path)
    monkeypatch.setattr(mod, 'data_facts', lambda: [mod.row('validation dates', 'all', 17)])
    argv = ['24_traced_numbers.py'] + (['--out', str(stored)] if explicit_out else [])
    monkeypatch.setattr('sys.argv', argv)
    if explicit_out:
        with pytest.raises(SystemExit, match='re-run rows'):
            mod.main()
    else:
        mod.main()
        assert len(pd.read_csv(tmp_path / 'traced_data_facts.csv')) == 1
    assert stored.read_bytes() == before


# --- guards of the two training queues (on a copy, with a stub interpreter) -------------------------------

QUEUES = {'run_all.sh': ('', [f'{f}_{m}' for f in FOLDS for m in MODELS]),
          'run_seed7.sh': ('seed7/', [f'{f}_{m}' for f in FOLDS[:4] for m in ('fill', 'fill_time')])}


def queue_copy(tmp_path, script, no_checkpoint=(), no_log=()):
    """A queue with every training log and checkpoint present, except those listed."""
    prefix, names = QUEUES[script]
    shutil.copy(V2 / script, tmp_path)
    (tmp_path / prefix / 'results' / 'train').mkdir(parents=True)
    (tmp_path / prefix / 'checkpoints').mkdir(parents=True)
    for n in names:
        if n not in no_log:
            (tmp_path / prefix / 'results' / 'train' / f'{n}.json').write_text('{}')
        if n not in no_checkpoint:
            (tmp_path / prefix / 'checkpoints' / f'{n}.pt').write_text('')
    stub = tmp_path / 'stub.sh'
    stub.write_text('#!/bin/sh\necho "$@" >> "$(dirname "$0")/calls.txt"\n')
    stub.chmod(0o755)
    return subprocess.run(['bash', str(tmp_path / script)], capture_output=True, text=True,
                          env={**os.environ, 'PY': str(stub)})


def calls(tmp_path):
    f = tmp_path / 'calls.txt'
    return f.read_text() if f.exists() else ''


@pytest.mark.parametrize('script, name', [('run_all.sh', 'hold2021_2022_segment'), ('run_all.sh', 'alldev_fill'),
                                          ('run_seed7.sh', 'hold2020_2021_fill_time')])
def test_queue_stops_when_a_checkpoint_is_missing(tmp_path, script, name):
    p = queue_copy(tmp_path, script, no_checkpoint={name})
    assert p.returncode == 1, p.stdout + p.stderr
    assert f'checkpoints/{name}.pt' in p.stdout
    assert calls(tmp_path) == '', 'nothing may run, in particular not the evaluation or the summary'


@pytest.mark.parametrize('script, name', [('run_all.sh', 'hold2021_2022_segment'),
                                          ('run_seed7.sh', 'hold2020_2021_fill_time')])
def test_queue_trains_a_model_with_neither_log_nor_checkpoint(tmp_path, script, name):
    p = queue_copy(tmp_path, script, no_checkpoint={name}, no_log={name})
    assert p.returncode == 0, p.stdout + p.stderr
    assert f'train {name}' in p.stdout and ('07_train' in calls(tmp_path) or '11_seed_repeat.py train' in calls(tmp_path))


def test_run_all_runs_with_py_override_and_creates_logs(tmp_path):
    p = queue_copy(tmp_path, 'run_all.sh')
    assert p.returncode == 0, p.stdout + p.stderr
    assert calls(tmp_path).count('08_evaluate_fold.py') == 4 and calls(tmp_path).count('09_summarise.py') == 4
    assert (tmp_path / 'logs').is_dir()


# --- ignore rule and recorded hashes ----------------------------------------------------------------------

@pytest.mark.parametrize('name, ignored', [('real_cloud_test_pairs.csv', True), ('real_cloud_val_pairs.csv', True),
                                           ('real_cloud_test.csv', False)])
def test_station_pairs_are_ignored(name, ignored):
    r = subprocess.run(['git', 'check-ignore', '-q', '--no-index', f'02_core_study/results/{name}'], cwd=ROOT)
    assert (r.returncode == 0) is ignored


def test_alldev_checkpoint_hashes():
    lines = [l.split() for l in (V2 / 'checkpoints_alldev.sha256').read_text().splitlines() if not l.startswith('#')]
    assert sorted(n for _, n in lines) == sorted(f'checkpoints/{p.name}' for p in (V2 / 'checkpoints').glob('alldev_*.pt'))
    for digest, name in lines:
        assert hashlib.sha256((V2 / name).read_bytes()).hexdigest() == digest, name
