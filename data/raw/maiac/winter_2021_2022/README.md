# Hanoi MAIAC winter satellite data

Original NASA MODIS Terra and Aqua daily MCD19A2 Collection 6.1 HDF4 files.
Full tile h27v06 covers Hanoi and surrounding areas at 1 km resolution.
Product documentation and citation: https://doi.org/10.5067/MODIS/MCD19A2.061

Each monthly folder contains one original file per available date. The AYYYYDDD
part of a filename gives the year and day of year. See manifest.csv for calendar
dates, overpass counts and SHA-256 checksums. A daily file can contain several
overpasses. For the Hanoi analysis use Optical_Depth_055 and AOD_QA together.
The 200 by 200 study window uses zero-based rows 977 to 1176 and columns 953 to
1152 inclusive. Files contain the whole tile and have no simulated masks.

## 2021-2022

85 daily files and 297 overpasses. Additional historical data for training.
NASA returned no files for 13, 14, 15, 20 and 21 January 2022.
