# Stage 1 · Data, benchmark cases and simple baselines

Open `preliminary_analysis.ipynb` (locally from this folder, or on Google Colab). It audits the MAIAC data, fixes the "high AOD" threshold (0.462), splits the data by date, assigns donor cloud shapes, writes the benchmark case list `results/cases.csv`, and scores four simple baselines.

Stage 2 (`../02_core_study/`) reads `results/cases.csv` and `splits/`. Details: `../docs/02_data.md`, `../docs/03_benchmark_and_protocol.md`, `../docs/07_code_map.md`.

The folder keeps its original name because the freeze record refers to `01_preliminary_analysis/results/cases.csv`.
