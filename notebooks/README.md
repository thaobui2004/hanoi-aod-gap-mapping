# Notebooks

* `demo_end_to_end.ipynb`: the whole study, picture by picture, on a laptop CPU in a few minutes. It recomputes the validation numbers of the paper (equal at stored precision on an Apple M1 with the locked environment; in one Linux CPU run up to about 0.001 apart; see `../docs/06_reproduce.md`) and reads (does not recompute) the test results. Run it from this folder.
* `make_demo_notebook.py`: regenerates the notebook (`python make_demo_notebook.py demo_end_to_end.ipynb`, then run all cells).
