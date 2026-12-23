# Paper

*Fill First or Segment Directly? Mapping High-Aerosol Areas Under Cloud Gaps, and Where It Stops Working Under Real Clouds*
Bui Thanh Thao, Fraser Harrison, Ton Manh Kien

This folder is self-contained: upload it as is to Overleaf.

| File | What it is |
|---|---|
| `main.tex` | The paper (two-column article): main text, references and appendix |
| `main.pdf` | Compiled version |
| `references.bib` | Bibliography; every entry with a DOI was fetched from doi.org / CrossRef / DataCite |
| `figures/` | All figures (vector PDF), made by `02_core_study/20_paper_figures.py` and `21_overview_figure.py` |

## Compile

* **Overleaf:** New Project → Upload Project → upload this folder as a ZIP. Compiler: **pdfLaTeX**. Main document: `main.tex`.
* **Locally:** `latexmk -pdf main.tex`, or `tectonic -X compile main.tex`.

Only standard packages are used (geometry, natbib with plainnat, booktabs, tikz, amsmath, placeins).
