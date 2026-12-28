# 8 · Glossary

| Term | Meaning |
|---|---|
| **AOD** (aerosol optical depth) | How much light the particles in the air block; a haziness score per pixel. No unit. |
| **MAIAC / MCD19A2** | NASA's algorithm and product that give 1 km AOD from the MODIS sensors on Terra and Aqua |
| **Overpass** | One pass of a satellite over the area; Terra and Aqua each pass about once a day |
| **Valid pixel** | A pixel with a clear-sky, best-quality AOD value |
| **Hole / gap** | Pixels we hide on purpose with a real cloud shape, so we know the truth behind them |
| **Donor mask** | A real cloud shape taken from another date, used to make a hole |
| **High AOD** | AOD ≥ 0.462, the top 10 % of Hanoi-box values in winter 2023-24 |
| **CAMS** | Copernicus Atmosphere Monitoring Service; its global model forecasts AOD |
| **CAMS + offset** | The forecast shifted by its mean error on visible pixels |
| **CAMS-anchored IDW** | The forecast plus an interpolation of its error on visible pixels |
| **IDW** | Inverse-distance weighting: a weighted average of nearby visible pixels, closer ones count more |
| **U-Net** | A convolutional network that shrinks the image to see context, then grows it back with skip connections to keep detail |
| **Fill then threshold** | Predict the AOD value, then apply the cut-off |
| **Direct segmentation** | Predict "high" / "not high" directly |
| **Residual** | The correction the U-Net adds to a simple base map |
| **L1 / BCE / Dice loss** | Training objectives: absolute error; binary cross-entropy; overlap-based loss |
| **Cut-off** | The value above which a method says "high"; tuned on validation and frozen |
| **IoU** | Intersection over union of predicted and true high areas (1 = perfect, 0 = no overlap) |
| **MAE** | Mean absolute error of filled values |
| **Tolerance band** | Ignoring pixels whose true AOD is within ±0.05 of the threshold |
| **Noise floor** | Typical change between Terra and Aqua on the same day (0.077) |
| **Confidence interval (CI)** | Range that likely holds the true value; here from a bootstrap over dates |
| **Bootstrap** | Re-sampling the dates many times (2,000) to see how much a result varies |
| **Paired verdict** | "Better" / "worse" only if the CI of the per-date difference excludes 0; else "tie" |
| **Validation / test** | Data used to tune settings / data kept untouched to judge the final methods |
| **Freeze** | Fixing every setting and recording hash codes before testing |
| **SHA-256 hash** | A fingerprint of a file; any change to the file changes it |
| **Recall / precision** | Share of true high pixels that were found / share of flagged pixels that are truly high |
| **PM2.5** | Mass of fine particles smaller than 2.5 µm, measured at ground stations |
| **Spearman r** | Rank correlation between two variables (−1 to 1) |
| **Gate** | A pre-set condition that must hold before an analysis is reported |
