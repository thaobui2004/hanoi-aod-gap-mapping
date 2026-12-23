"""Seed repeat (addendum A1 to protocol_v2, logged in docs/27 on 23 Dec 2026 BEFORE training).

Re-runs leave-one-winter-out for U-Net fill and U-Net fill + time with seed 7 instead of 42.
Everything else is identical: the frozen scripts 07/08/09 are imported unchanged; only the seed
and the output folder (03_multiwinter_extension/seed7/) differ, so the seed-42 checkpoints and results
are never touched. No 2024-25 second look is run with seed 7.

  python 11_seed_repeat.py train --holdout 2023_2024 --model fill
  python 11_seed_repeat.py eval --holdout 2023_2024
  python 11_seed_repeat.py summarise
"""
from pathlib import Path
import importlib.util, sys

HERE = Path(__file__).resolve().parent
OUT = HERE / 'seed7'
SEED = 7
sys.path.insert(0, str(HERE))
import v2lib  # noqa: E402

v2lib.v1.CONFIG['seed'] = SEED      # 07 reads the seed from this shared dict


def load(name):
    spec = importlib.util.spec_from_file_location(name.replace('.py', '').replace('0', 'm', 1), HERE / name)
    mod = importlib.util.module_from_spec(spec); spec.loader.exec_module(mod)
    mod.HERE = OUT                   # all checkpoints/results go to seed7/
    return mod


if __name__ == '__main__':
    step, args = sys.argv[1], sys.argv[2:]
    if '--second-look' in args:
        sys.exit('no second look with the repeat seed (addendum A1)')
    (OUT / 'results').mkdir(parents=True, exist_ok=True)
    script = {'train': '07_train_fold.py', 'eval': '08_evaluate_fold.py', 'summarise': '09_summarise.py'}[step]
    if step == 'train' and '--model' in args and args[args.index('--model') + 1] not in ('fill', 'fill_time'):
        sys.exit('addendum A1 covers only fill and fill_time')
    sys.argv = [script] + args
    load(script).main()
