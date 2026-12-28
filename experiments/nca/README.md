# Neural cellular automata for Hanoi AOD gap filling

**Exploratory validation, winter 2023-24.** The four-winter NCA with a CAMS starting
map reduced mean absolute error by 12.3% against CAMS-anchored IDW. High-AOD overlap
rose by 1.42 percentage points. Expanding training from one winter to four reduced
error further under the same CAMS setup, with no clear gain in overlap.
Against the team's v1 U-Net fill on the same cases, with the same training data and budget,
the NCA (120 weights) ties U-Net fill on both error and overlap. With a CAMS starting
map it has lower error than U-Net fill (CAMS base), which was trained on heavier masks
(not a matched comparison), and no clear gain in overlap
([comparison](#comparison-with-the-v1-models-same-cases-same-scoring)).

These experiments use simulated gaps. The team's frozen test benchmark and conclusions
are unchanged. No NCA was scored on the 2024-25 test winter.

## Reproduce the comparison on CPU

From the repository root, use Python 3.12 with NumPy and SciPy. Install h5py
for standard NetCDF/HDF5 input. The exact released forecast also has a checksum-guarded
reader for environments without h5py. No downloads of satellite data, credentials,
GPU or training runs are required for validation.

```sh
python -m pip install numpy scipy h5py
python experiments/nca/replay.py --pilots
```

Omit `--pilots` for the main three tables alone. The script reconstructs the
validation inputs, checks masking and gradients, and compares the resulting CSVs
against [results](results) with absolute tolerance 0.000001. The reference tables
were generated in the release environment (`requirements-lock.txt`), where the IDW
baseline reproduces the frozen v1 validation scores exactly. Other NumPy/SciPy builds
change IDW slightly; the original run on another build differed by at most 0.0007
in overall IoU and 0.004 in subgroups, with no change to any conclusion below.
The replay copies the shipped
[models](models) into an ignored `work/` folder and stops if that folder already
exists. Rename the folder before starting a separate run. To check an existing
complete run, use `python experiments/nca/replay.py --pilots --verify-only`.
Run with assertions enabled. See [training and environment](TRAINING.md) for
retraining, platform differences and the original software warning.

## Main results

All columns use the same 999 masked patches. Lower MAE and higher intersection
over union (IoU) are better. Each pair of NCA columns uses identical weights.

| Model | Cases per epoch | MAE with IDW | MAE with CAMS | IoU with IDW | IoU with CAMS |
|---|---:|---:|---:|---:|---:|
| Interpolation alone | - | 0.02437 | 0.02333 | 54.89% | 55.74% |
| Pilot, sampled from four winters | 2,048 | 0.02216 | 0.02125 | 56.68% | 57.59% |
| One winter | 16,020 | 0.02183 | 0.02084 | 56.50% | 57.47% |
| Four winters | 78,477 | 0.02153 | 0.02046 | 56.67% | 57.16% |

[Summary by gap depth](results/full_results/summary.csv) /
[Scores by date](results/full_results/daily.csv) /
[Paired differences](results/full_results/paired.csv)

- **Effect of the NCA.** Against CAMS-anchored IDW, the four-winter model changed
  MAE by -0.00287 (95% paired interval -0.00336 to -0.00239). The IoU difference
  was +1.42 percentage points (+0.35 to +2.60).
- **Effect of the longer training run.** With CAMS, four winters versus one changed
  MAE by -0.00037 (-0.00048 to -0.00026) and IoU by -0.31 points (-1.52 to +0.44).
  More examples also meant more optimisation steps. The pilot used a different batch
  size and epoch count. These runs cannot isolate the effect of data volume.
- **Large gaps.** At least 16 grid cells from the nearest visible observation,
  adding CAMS to the four-winter NCA reduced MAE from 0.07106 to 0.05730.
  IoU remained low at 10.33%. A closer numerical prediction can still fall on
  the wrong side of the high-AOD threshold.

![Validation MAE and high-AOD overlap over 20 epochs](results/full_results/validation.png)

## Comparison with the v1 models (same cases, same scoring)

The v1 rows are the frozen release scores
(`02_core_study/results/valcheck_per_date.csv`). Both sides use the same 999
cases, the same 0.462 threshold, the same per-date pooling and the same dates.
[compare_v1.py](compare_v1.py) first checks that IDW is identical on every date,
so both sides come from the same inputs. The CAMS-anchored IDW row here is the v1
implementation; the NCA tables above use their own float16 copy, which differs by
at most 0.0004 IoU. IoU uses the 0.462 cut-off for every
method. The 0.452 cut-off gives the same picture (see the CSVs).

| Method | Training data | Updates | Start map | Weights chosen by | MAE | IoU |
|---|---|---:|---|---|---:|---:|
| IDW | – | – | – | – | 0.02437 | 54.89% |
| CAMS-anchored IDW | – | – | – | – | 0.02333 | 55.75% |
| v1 U-Net fill | 2023-24, 16,020 cases | 5,000 | IDW | lowest loss on these validation cases | 0.02180 | 57.37% |
| v1 U-Net fill (CAMS base) | 2023-24, heavy masks | 20 epochs | CAMS-anchored IDW | lowest loss on these validation cases | 0.02201 | 56.95% |
| NCA one winter | 2023-24, 16,020 cases | 5,020 | IDW | final epoch; design chosen after viewing validation | 0.02183 | 56.50% |
| NCA one winter | same weights | 5,020 | CAMS-anchored IDW | as above | 0.02084 | **57.47%** |
| NCA four winters | 2020-21 to 2023-24, 78,477 cases | 24,540 | CAMS-anchored IDW | as above | **0.02046** | 57.16% |

Paired differences (NCA minus v1; 95% interval over common dates; MAE over 17 dates,
IoU over 11):

| Comparison | Settings | MAE | IoU (points) |
|---|---|---|---|
| NCA one winter (IDW) − U-Net fill | **matched**: same data, updates and start map | +0.00003 (−0.00043 to +0.00051), no clear difference | −0.87 (−1.84 to +0.23), no clear difference |
| NCA one winter (CAMS) − U-Net fill (CAMS base) | not matched: U-Net trained on heavy masks, NCA on standard masks with an IDW start | −0.00118 (−0.00158 to −0.00076), NCA better | +0.53 (−0.46 to +1.59), no clear difference |
| NCA four winters (CAMS) − U-Net fill | not matched: 4 winters, about 5× more updates | −0.00134 (−0.00182 to −0.00088), NCA better | −0.21 (−1.59 to +1.13), no clear difference |
| NCA four winters (CAMS) − U-Net fill (CAMS base) | not matched, as above | −0.00155 (−0.00199 to −0.00111), NCA better | +0.22 (−1.82 to +1.87), no clear difference |

**Independent check.** [crosscheck_v1.py](crosscheck_v1.py) runs the frozen v1 pipeline
(`02_core_study/10_evaluate_test.py`) on the validation cases and adds the NCA predictions as extra methods.
It then scores everything in one call of the frozen v1 `score()`. In the release environment:
- the hidden pixels and truth are identical;
- IDW differs in 85 of 1,637,373 pixels, by one float16 rounding step, and none of them changes side of a cut-off;
- the v1 methods reproduce `valcheck_results.csv`;
- all four NCA runs match the table above to 6 decimals.

The NCA and v1 U-Net fill also train on identical cases: the same 16,020 patch–mask pairs, in the same order.
The script needs `data/CAMS/cams_hanoi.npz`, which the demo notebook rebuilds.

**How to read this.**
- **Like for like:** under the only fully matched comparison, the NCA and U-Net fill
  are tied.
- **Where the NCA wins:** its lower MAE appears when it starts from the CAMS-anchored
  map. Its high/not-high map (IoU) is not clearly better than either U-Net.
- **Selection favours both sides:** the v1 U-Nets kept the checkpoint with the lowest
  loss on these validation cases, and the NCA design was chosen after viewing them.
- **What this does not show:** these are validation-winter results only. They are
  not a test result, and they do not say how the NCA performs under the v2
  leave-one-winter-out protocol.

## What the model does

1. Hide the donor mask before building inputs. In each 64 by 64 patch, interpolate
   from the eight nearest visible values using inverse squared distance (IDW).
   For the CAMS variant, interpolate visible satellite minus forecast residuals
   and add the forecast back. The forecast is sampled at the overpass time and grid.
2. Use [one shared rule](nca.py) at each missing cell for eight synchronous steps.
   The wide model uses 14 inputs, eight tanh units and a scalar update (120 weights).
   Inputs describe the starting map, missingness, distance and evolving correction
   using neighbours at radii 1, 2 and 4. Visible observations stay fixed.
3. In the main comparison every model trained with plain IDW. CAMS changes the
   starting map at inference. The separate matched pilot below also tested CAMS
   during training.
4. Score only originally valid retrievals hidden by the simulated gap. Pool pixels
   within each date, then weight dates equally. The 1,637,373 pixel occurrences
   include repeats. MAE uses 17 dates. Fixed IoU uses 11 dates with nonempty union.
   True and predicted high AOD both use 0.462. The additional iou452 column lowers
   only the prediction cutoff to 0.452. Near, middle and deep use distances under 4,
   4 to under 16 and at least 16 native grid cells, respectively.

Paired intervals resample common dates 10,000 times (seed 42). Empty unions are
undefined. Zero overlaps with nonempty unions are retained. Intervals omit
uncertainty from model selection, temporal dependence and training seeds.
The main comparison used one seed. Training patches are outside Hanoi but some
dates overlap validation. These results cannot establish accuracy beneath real
clouds, surface PM2.5 accuracy or a ranking against the team's test scores.

## Earlier experiments

| Experiment | What changed | Evidence |
|---|---|---|
| Local update rule | Eight fixed smoothing steps, nearest-cell NCA and wider NCA gave IoUs of 55.63%, 55.86% and 56.68%. The wider rule was developed after inspecting validation. | [Pilot](results/summary.csv) and [smoothing sweep](results/smoothing.csv) |
| CAMS at inference | The same wide pilot weights achieved 56.68% on IDW and 57.59% on anchored IDW. This is the pilot row above. | [Transfer](results/cams_results/transfer.csv) |
| CAMS during training | On 512 matched cases from 2023-24, mean IoU was 55.71% for IDW, 55.81% with forecast features and 56.82% with an anchored starting map. Compare within this pilot only. | [Three seeds](results/cams_results/summary.csv) and [paired intervals](results/cams_results/paired.csv) |

The smoothing sweep reports nearest-cell NCA minus fixed smoothing. Matched runs
used seeds 42, 43 and 44, averaging by date before resampling. The feature variant
adds two channels, bias-adjusted forecast minus IDW and anchored fill minus IDW
(136 weights). The other two use 120 weights.

## Sources

See [data licences and attribution](../../DATA_LICENSES.md). Inputs are derived from
[NASA MAIAC MCD19A2.061](https://doi.org/10.5067/MODIS/MCD19A2.061) and
[CAMS global atmospheric composition forecasts](https://doi.org/10.24381/04a0b097).
Generated using Copernicus Atmosphere Monitoring Service information 2026.
Forecast fields were interpolated and combined with observed residuals under
[CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). Neither ECMWF nor the EU
endorses this work.
