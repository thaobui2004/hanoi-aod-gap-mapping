# 1 · The big picture

## The problem

**Aerosol optical depth (AOD)** tells us how much light the particles in the air block: a "haziness score". The MAIAC product from NASA's MODIS sensors (on the Terra and Aqua satellites) gives AOD for every 1 km × 1 km pixel, once or twice a day.

Hanoi's air is worst in winter (December–February), and that is also when the sky is most cloudy. A satellite cannot see through clouds, so in our 200 × 200 km box around Hanoi only about **5–8 % of the pixels have a value on an average overpass**. The maps are full of holes.

```mermaid
flowchart LR
    S[Satellite overpass] --> C{Cloud?}
    C -- no --> V[AOD value for the pixel]
    C -- yes --> H[Hole: no value]
    H --> Q[How hazy is it under the cloud?]
```

## What most studies do, and what people need

Many methods fill these holes, and they are usually scored by how close the filled **values** are to the truth (for example, mean absolute error). But a health warning needs a simpler answer: **which places are very hazy?** A filled map can have a small average error and still put the edge of the polluted area in the wrong place, because near a cut-off a small error flips a pixel to the wrong side.

So we treat the task as **computer vision segmentation inside a hole**: given a 64 × 64 km image with a cloud hole, output a mask of the "high AOD" pixels inside the hole. *High* means AOD ≥ 0.462 (the top 10 % of Hanoi-box values in winter 2023-24).

## The idea: two ways to build the model

![Overview](images/overview.png)

* **Fill then threshold:** a network predicts the AOD value of each hidden pixel; then we apply the cut-off.
* **Direct segmentation:** a network predicts "high" or "not high" for each hidden pixel.

Segmentation is normally trained directly. But here the label comes from thresholding a continuous value, so the value tells the network more: how far each pixel is from the cut-off. Which design wins is not obvious, so we compare them **fairly**: same U-Net, same inputs, same data, same training budget; only the output head and the loss differ.

## The three questions

| | Question | Short answer |
|---|---|---|
| Q1 | Fill then threshold, or direct segmentation? | **Fill then threshold**, by a small margin on the held-out winter (IoU 0.734 vs 0.728) |
| Q2 | Does it hold under *real* clouds? | Real cloud is mostly total (68–81 % of windows). As cover grows, all methods converge; under full cloud the best method (CAMS raw) does not clearly beat calling everything high on the test winter (on validation the CAMS forecast does; the CAMS cut-off was tuned on this validation winter) |
| Q3 | Can PM2.5 ground stations check the fills under real clouds? | They confirm the fills keep their link with PM2.5 (r ≈ 0.6), but cannot rank the methods |

The best method overall is a U-Net that **corrects a base map built from the CAMS weather-chemistry forecast** (IoU 0.739).

## Why you can trust the numbers

* Validation and test come from **different winters** (2023-24 and 2024-25); training patches come from **outside** the study box.
* Cloud shapes used to make holes are split **by date** between training, validation and test.
* Every threshold, cut-off and decision rule was **written down before** the data that tests it was seen.
* Before the test run, all scripts, models and data files were **locked with SHA-256 hash codes**; the test script refuses to run if anything changed. The test winter was **opened once**, on 19 Dec 2026, and the opening was logged.

Next: [02_data.md](02_data.md).
