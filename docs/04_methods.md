# 4 · Methods

Every method outputs a high / not-high map for the hidden pixels. Value methods are thresholded with their own cut-off tuned on validation (frozen in `frozen_config.json`).

## 4.1 Baselines

| Method | Idea | Tuned cut-off |
|---|---|---:|
| Nearest neighbour | Copy the nearest visible pixel | – |
| IDW | Inverse-distance weighting of the 8 nearest visible pixels, weights 1/d² | 0.452 |
| Time-based fill | Same pixel from the nearest other-day overpass within ±3 days | – |
| Time + IDW | Time-based fill, IDW where it is missing | – |
| CAMS + offset | CAMS forecast + mean (MAIAC − CAMS) over visible pixels | 0.422 |
| CAMS-anchored IDW | CAMS + IDW of the visible residual (MAIAC − CAMS): forecast for the large-scale shape, visible pixels for local detail | 0.452 |

## 4.2 The two U-Net designs

```mermaid
flowchart LR
    I1[Masked AOD] --> U
    I2[Visible mask] --> U
    I3[IDW map] --> U
    I4[CAMS + offset] --> U
    I5[Distance to visible / 64] --> U
    U[Shared U-Net<br/>32-64-128 / 256 / 128-64-32<br/>1.95 M parameters] --> F[Fill head: residual r] --> FA[AOD = IDW + r<br/>L1 loss on hidden pixels] --> FT[AOD ≥ 0.452 → high map]
    U --> S[Segment head: logit] --> SP[P high<br/>BCE loss on hidden pixels] --> ST[P ≥ 0.34 → high map]
```

* **U-Net fill (fill then threshold, main model).** Predicts a residual added to the IDW map; L1 loss on hidden valid pixels only.
* **U-Net segment (direct segmentation).** Same network, inputs, data and budget; one logit per pixel, binary cross-entropy on hidden valid pixels.
* Each block: two 3 × 3 convolutions + batch normalisation + ReLU; skip connections between encoder and decoder. Code: `02_core_study/05_train_unet.py`.

### Segmentation fairness check

The first segment model used a positive-class weight of 10. To give segmentation every chance, two more versions were trained: weight 1, and BCE + soft Dice. Each was tuned on validation; the best (weight 1, `unet_segment_pw1.pt`) was frozen. Choosing the best of three on validation **favours** segmentation, so a fill win on test is conservative.

![Fairness check](../02_core_study/figures/fig_segment_fairness_diff.png)

### Extra models (rules fixed before training; never replace the main model)

* **U-Net fill (heavy):** trained with 2/3 of the masks grown to 65–99 % cover (`04b_build_heavy_cases.py`).
* **U-Net fill (CAMS base):** the same, but the base map (input 3 and the base of the residual) is CAMS-anchored IDW (`04c_build_anchored_cases.py`).

## 4.3 Training settings (all U-Nets)

| Setting | Value |
|---|---|
| Training data | 5,340 clear patches outside the box (winter 2023-24), 3 train-pool masks each, random 90° rotations and flips |
| Epochs / batch | 20 / 64 |
| Optimiser | AdamW, learning rate 1e-3, weight decay 1e-4, one-cycle schedule |
| Seed | 42 |
| Checkpoint | lowest validation loss |
| Hardware | Apple M1 laptop GPU (MPS), about 28 min per model; CUDA and CPU also work |

| Checkpoint | Model | SHA-256 (first 16) |
|---|---|---|
| `unet_fill.pt` | U-Net fill (main) | 4ae6a914d8083119 |
| `unet_segment_pw1.pt` | U-Net segment (frozen) | 3de2b74409996209 |
| `unet_fill_heavy.pt` | U-Net fill (heavy) | 4f6b3bfcea1a2b7c |
| `unet_fill_anchored.pt` | U-Net fill (CAMS base) | d81491c74ca3ac80 |
| `unet_segment.pt`, `unet_segment_dice.pt` | segment variants from the fairness check (not frozen) | – |

![Training curves](../02_core_study/figures/fig_training_curves.png)

*Training loss falls far below validation loss because training patches are outside the box and validation patches are inside it.*

Next: [05_results.md](05_results.md).
