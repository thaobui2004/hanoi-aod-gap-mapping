# 2 · Data

| Data | What it is | Where in the repo |
|---|---|---|
| MAIAC AOD | NASA MODIS MCD19A2 v6.1, tile h27v06, AOD at 550 nm, 1 km grid, Terra + Aqua | `data/Hanoi_AOD/` (derived arrays) |
| CAMS forecast | Copernicus global forecast of total AOD at 550 nm, 0.4° grid | `data/CAMS/*.nc` |
| PM2.5 stations | Hourly PM2.5 at 38 locations in the box, via OpenAQ | not shipped (licences); download with your own key |

Licences and citations: [../DATA_LICENSES.md](../DATA_LICENSES.md).

## MAIAC AOD

* **Area.** A 200 × 200 km box around Hanoi: rows 977–1176 and columns 953–1152 of tile h27v06.
* **Time.** December–February of two winters: **2023-24** (development: training and validation) and **2024-25** (test). 625 overpasses in total (Terra 296, Aqua 329).
* **Quality screen.** A pixel is *valid* when the cloud mask says clear (class 1), the AOD quality flag is best (0) and the stored value is between −100 and 8000 (scaled by 0.001). A pixel is *cloudy* when the cloud mask says cloudy (class 3). Everything else is `NaN`.
* **Files** (`data/Hanoi_AOD/`):
  * `hanoi.npz`: `aod` (float, NaN = no value) and `cloud` (bool), shape [overpass, 200, 200].
  * `outside.npz`: 5,340 clear 64 × 64 patches from **outside** the box (training) and donor cloud shapes (`mask`), with their locations.
  * `frames.csv`: overpass index → UTC time, satellite, source file. Hanoi local time is UTC + 7 h.
  * `start_here.py`: a 30-line example that loads the arrays and builds one masked case.

![Clear-sky frequency and mean AOD](../01_preliminary_analysis/figures/fig04_clear_frequency_mean_aod.png)

*How often each pixel is seen (left) and mean AOD in each winter. Most pixels are seen on fewer than 10 % of overpasses.*

![Daily clear share](../01_preliminary_analysis/figures/fig03_daily_clear_fraction.png)

*Share of the box with a valid value on the best overpass of each day. Only a few days pass 70 %.*

## What "high" means

A pixel is **high** when AOD ≥ **0.462**, the 90th percentile of the valid retrievals in the Hanoi box in winter 2023-24 (the validation region; the training patches outside the box alone would give 0.357). It was fixed before any model was trained. A stricter cut-off **C = 0.534** is used as a robustness check.

![AOD distributions and thresholds](../01_preliminary_analysis/figures/fig06_threshold_options.png)

**Important:** the test winter is much hazier (mean AOD 0.44 vs 0.27). With the same cut-off, **48.9 % of hidden test pixels are high, against 11.4 % in validation**. A trivial map that calls everything high already scores IoU ≈ 0.49 on test but only ≈ 0.10 on validation (means over the dates used for the spatial methods, 26 of 28 and 11 of 17; over all dates 0.46 and 0.06). So IoU values are only compared **within** a winter.

## Noise floor

Terra and Aqua pass about three hours apart. The median difference between their AOD on the same day and pixel is **0.077**. Differences smaller than this are within normal measurement change.

## CAMS forecast

* **What.** The Copernicus Atmosphere Monitoring Service runs a global model of the atmosphere. We use its forecast of total AOD at 550 nm.
* **No leakage.** We use the **previous day's** 12 UTC run (13–21 h ahead), so no same-day satellite data can leak in.
* **Mapping.** `02_core_study/02_map_cams.py` interpolates the forecast in time to each overpass and onto each 1 km pixel. It rebuilds `cams_hanoi.npz` bit-identically in about 15 s.
* **Quality.** Over Hanoi CAMS reads too high (bias +0.06 to +0.08) but follows the pattern (correlation r = 0.70–0.77).

![CAMS vs MAIAC](../02_core_study/figures/fig_cams_vs_maiac.png)

## PM2.5 stations

44 PM2.5 sensors at 38 locations in the box were found through the OpenAQ API v3; hourly records come from the OpenAQ archive on AWS. Readings within ±1 h of each overpass are averaged. Main providers: the Hanoi Air Quality Monitoring Network (34 locations) and AirNow (U.S. Embassy). The Hanoi network only started reporting in late January 2024, which matters for Q3.

![Study area and stations](../02_core_study/figures/fig_r1_stations_map.png)

Next: [03_benchmark_and_protocol.md](03_benchmark_and_protocol.md).
