# Refit the experiments

For **validation only**, use [the CPU replay](README.md). The instructions below
are for fitting new weights. Run from this directory in a clean checkout of the
team release (base commit 9871548), with no existing work folder. Keep replay
and training in separate folders. A replay contains final weights without the
earlier checkpoints required to resume training.

## Training inputs

The release contains the original outside-Hanoi patches and donor masks.
The expanded training set requires additional NASA MCD19A2.061 HDF files for
tile h27v06, December through February in 2020-21, 2021-22 and 2022-23. Use one
copy per date. The historical run lacks 13-15 and 20-21 January 2022.
The commands below write to the ignored repository folder
`data/unet/extra_winters/`. Preserve existing outputs before rebuilding.

```sh
python winters/prepare.py "path/to/Hanoi_MAIAC"
python winters/check_cases.py
```

Alternatively use the team's prepared training extension in that same folder
(patches.npz, frames.csv and training_cases.csv). Check counts against
[the recorded winter breakdown](winters/summary.csv). Index training frames
through patch_index. The frame table preserves release IDs, including evaluation
metadata. Training uses only outside-box patches and original training donor masks.

| Run | Dates | Patches | Masks per patch | Epochs | Batch | Updates |
|---|---:|---:|---:|---:|---:|---:|
| Wide pilot | 294 | 2,048 | 1 | 4 | 4 | 2,048 |
| Matched CAMS pilot | 71 | 512 | 1 | 4 | 4 | 512 |
| One winter | 88 | 5,340 | 3 | 20 | 64 | 5,020 |
| Four winters | 339 | 26,159 | 3 | 20 | 64 | 24,540 |

## CPU pilots and validation inputs

```sh
python prepare.py
python cams_prepare.py
python nca.py --wide
```

These steps select 512 patches per winter, build the validation inputs and
fit the wide pilot used by full_eval.py. The following steps are optional.
They fit the nearest-cell rule and the nine matched CAMS variants, then
reproduce the earlier comparisons.

```sh
python nca.py
python evaluate.py
python smoothing.py
python cams_train.py
python cams_eval.py
python cams_transfer.py
```

## Full runs

Run after the wide pilot steps above. Allow about 3.86 GB for the full IDW
cache plus space for pilot data and weights. The GPU backend uses the Windows
NVIDIA driver and generates PTX locally. It needs an Ampere or newer GPU
with at least 4.5 GB free VRAM. Matplotlib is required for the last command.

```sh
python full_prepare.py
python full_train.py
python full_eval.py
python curves.py one
python curves.py four
python plot_full.py
```

The full runs use Adam, a smoothed absolute-error loss, cosine learning rate
from 0.009 to 0.001 and seed 42. Each epoch includes the partial last batch.
The reported checkpoint is epoch 20. Cached blocks and completed training
epochs are reused. Start with a fresh work folder if inputs or settings change.
Training curves use GPU predictions. Final tables use CPU inference.
The original one-winter run copied batches from host memory. The four-winter
run kept the cache on the GPU, as the current trainer does for both.
Elapsed times are unsuitable for comparing model efficiency.

## Numerical checks

Original preparation and local replay used Python 3.12, NumPy 2.5.5 and
SciPy 1.13.1. This SciPy build warns that it requires NumPy below 2.3.
Use mutually compatible releases when installing. Nearest-neighbour ties may
vary across builds. Local IDW IoU was 0.5490 versus 0.5489 in the team table.
Review any replay differences before interpreting small effects. Compare
methods within the same run.

The first four-winter training attempt stopped when a GPU gradient differed
by 0.0000103 against an absolute tolerance of 0.00001. The run restarted
from scratch using a double-precision CPU reference. The revised checks require
relative gradient norm error below 0.001, maximum absolute error below 0.0001
and loss discrepancy below 0.00001. The first restarted checkpoint passed
with relative error 0.000044. Independent CPU replay checks the final scores.
