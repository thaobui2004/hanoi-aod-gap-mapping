# HDF4 reader for MAIAC tiles

`maiac_data.py` reads 550 nm AOD and cloud flags from the MCD19A2 HDF4 files with only NumPy and the standard
library. You do not need pyhdf or the HDF4 C library.
* `read(path, crop)` returns `(aod, cloud)`, with one layer per overpass.
* AOD that fails the quality screen is NaN.
* `HANOI` is the 200 × 200 km study window.

The v2 scripts `03_multiwinter_extension/01`, `02` and `04` import it from this folder.
