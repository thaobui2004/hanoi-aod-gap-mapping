"""Re-export the report figures for the paper (paper/figures/*.pdf).

Runs the existing figure functions of 07, 09, 17 and 19 unchanged, but
- saves vector PDF into paper/figures/ instead of PNG into figures/,
- drops the overall figure title (suptitle) and the title of single-panel figures,
  because in a paper the caption carries that text.
Panel titles of multi-panel figures are kept; they act as sub-captions.
Uses validation data and saved test results only; nothing is re-scored and the test set is not re-opened.
"""
from pathlib import Path
import importlib.util, runpy

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.figure import Figure

# Many publishers reject Type 3 fonts: embed TrueType (Type 42) fonts in every PDF.
matplotlib.rcParams['pdf.fonttype'] = 42
matplotlib.rcParams['ps.fonttype'] = 42

HERE = Path(__file__).resolve().parent
OUT = HERE.parent / 'paper' / 'figures'
OUT.mkdir(parents=True, exist_ok=True)

_savefig = Figure.savefig
Figure.suptitle = lambda self, *a, **k: None


def _paper_savefig(self, fname, *args, **kwargs):
    axes = [a for a in self.axes if a.get_visible() and (a.has_data() or a.images)]
    if len(axes) == 1:
        axes[0].set_title('')
        axes[0].set_title('', loc='left')
    kwargs.pop('dpi', None); kwargs['bbox_inches'] = 'tight'
    name = Path(str(fname)).stem
    _savefig(self, OUT / f'{name}.pdf', *args, **kwargs)
    print('saved', name + '.pdf')


Figure.savefig = _paper_savefig
plt.savefig = lambda fname, *a, **k: plt.gcf().savefig(fname, *a, **k)


STYLE = {
    'font.family': 'serif', 'font.serif': ['Times New Roman', 'Times', 'DejaVu Serif'],
    'mathtext.fontset': 'stix', 'pdf.fonttype': 42, 'ps.fonttype': 42,
    'axes.titleweight': 'normal', 'axes.titlesize': 9.5, 'axes.labelsize': 9,
    'axes.linewidth': 0.7, 'axes.spines.top': False, 'axes.spines.right': False,
    'xtick.major.width': 0.6, 'ytick.major.width': 0.6, 'legend.frameon': False,
    'grid.color': '#e6e6e6', 'grid.linewidth': 0.6}


def paper_style():
    """One academic style for every paper figure: Times (matches the paper text), thin spines, light grid."""
    matplotlib.rcParams.update(STYLE)


def load(name):
    spec = importlib.util.spec_from_file_location(name.replace('.py', '').replace('-', '_'), HERE / name)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    paper_style()  # the figure scripts set their own rcParams on import; restore the paper style
    return mod


if __name__ == '__main__':
    r = load('17_report_figures.py')
    r.r1_stations(); r.r2_gap_simulation(); r.r3_occurrence(); r.r6_pm25(); r.r7_station_cloud()
    px, sc = r.scenario_cases()
    r.r4_real_levels(sc); r.r5_smoothing(px)
    t = load('19_test_figures.py')
    t.t1(); t.t2(); t.t3(); t.t4()
    s = load('07_report_figures.py')
    s.training_curves(); s.cams_vs_maiac()  # example_case is replaced by 21_overview_figure.py (frozen models)
    import os; os.chdir(HERE)
    _rc = plt.rcParams.update; plt.rcParams.update = lambda d: (_rc(d), _rc(STYLE))  # 09 sets rcParams at top level
    runpy.run_path(str(HERE / '09_fairness_diff_figure.py'), run_name='__main__')
