# Data sources, licences and what this repository redistributes

We checked the terms of every data source before releasing (19 Dec 2026). This file records what we found, what we ship and what you must do if you reuse it.

| Source | Licence / terms | In this repo? | What you must do |
|---|---|---|---|
| NASA MODIS MAIAC MCD19A2 v6.1 | NASA Earth science data policy: open, no restrictions on reuse, sale or redistribution | **Yes**, as derived arrays in `data/Hanoi_AOD/` | Cite the data set (below) |
| CAMS global atmospheric composition forecasts | CC BY 4.0 (Copernicus Atmosphere Data Store) | **Yes**, the five NetCDF downloads in `data/CAMS/` (one per winter) | Attribute, link the licence, state changes (below) |
| PM2.5 stations via OpenAQ | Licence set by each original provider; most of our 38 locations state none | **No** (only summary statistics) | Download yourself with `11_openaq_stations.py` and your own key |
| Our code | MIT (see `LICENSE`) | Yes | Keep the copyright notice |
| Our models, results, figures, documents, paper | CC BY 4.0 | Yes | Cite this repository |

## NASA MAIAC (MCD19A2 v6.1)

* **Terms.** NASA LP DAAC data have no restrictions on reuse, sale or redistribution; NASA asks users to credit the data. Policy: <https://www.earthdata.nasa.gov/learn/use-data/data-use-policy>.
* **What we ship.** `data/Hanoi_AOD/hanoi.npz` (AOD and cloud flag for a 200 × 200 km box, 625 overpasses), `outside.npz` (64 × 64 patches and cloud shapes from outside the box), `frames.csv` (overpass times). These are cut from tile h27v06 with a quality screen; see `data/Hanoi_AOD/README.md`.
* **Cite.** Lyapustin, A., & Wang, Y. (2022). *MODIS/Terra+Aqua Land Aerosol Optical Depth Daily L2G Global 1km SIN Grid V061* [Data set]. NASA Land Processes Distributed Active Archive Center. <https://doi.org/10.5067/MODIS/MCD19A2.061>

## CAMS global atmospheric composition forecasts

* **Terms.** The Atmosphere Data Store lists this data set under the CC-BY licence, which links to Creative Commons Attribution 4.0 International (<https://creativecommons.org/licenses/by/4.0/>). CC BY 4.0 allows sharing and adapting with attribution, a link to the licence, and an indication of changes. Neither ECMWF nor the EU endorses this work.
* **What we ship.** `data/CAMS/cams_aod550_2023-24.nc` and `cams_aod550_2024-25.nc` (v1), plus `cams_aod550_2020-21.nc`, `2021-22.nc` and `2022-23.nc` (v2, added in v1.1.0, same request): total aerosol optical depth at 550 nm, as downloaded (previous-day 12 UTC runs, lead times 13–21 h, region 19.6–30.4° N, 95.2–116.4° E on a 0.4° grid).
* **Our changes.** `week2_aod_pipeline/02_map_cams.py` interpolates these fields in time to each MODIS overpass and bilinearly onto the 1 km MAIAC grid; the outputs (`cams_hanoi.npz`, `cams_outside_patches.npz`) are rebuilt locally and are not stored in git.
* **Attribution.** *Generated using Copernicus Atmosphere Monitoring Service information 2026.* Data set: Copernicus Atmosphere Monitoring Service (2021). *CAMS global atmospheric composition forecasts* [Data set]. <https://doi.org/10.24381/04a0b097>. Licence: CC BY 4.0. Provided "as is", without warranty.

## PM2.5 stations (OpenAQ)

* **Terms.** OpenAQ claims no rights over the data it hosts; each record keeps the licence of its original provider, and users must follow it (<https://docs.openaq.org/about/terms>). We queried the licence of each of our 38 locations through the OpenAQ API:

  | Provider | Locations | Licence listed |
  |---|---:|---|
  | Hanoi Air Quality Monitoring Network | 34 | none |
  | SPARTAN | 1 | none |
  | HabitatMap | 1 | none |
  | AirNow (U.S. Embassy Hanoi) | 1 | U.S. public domain; AirNow data are preliminary and not fully validated |
  | AirGradient | 1 | CC BY 4.0 |

* **Decision.** Because most locations list no licence, we do **not** redistribute any station readings (raw or matched to overpasses). The repository contains only statistics computed from them (correlations, counts) and figures in the paper.
* **To reproduce.** Get a free API key from OpenAQ (see <https://docs.openaq.org>), save it to `~/.openaq_key` (`chmod 600`) or the `OPENAQ_API_KEY` environment variable, and run `week2_aod_pipeline/11_openaq_stations.py`. If you publish results using AirNow data, state that they are preliminary.

## Week 1 MCD19A2 file list

`week1_aod_pipeline/data/mcd19a2_h27v06_urls.txt` lists the NASA download URLs of the raw HDF files (1.5 GB, not included). Downloading them needs a free NASA Earthdata login, kept in your own `~/.netrc`.
