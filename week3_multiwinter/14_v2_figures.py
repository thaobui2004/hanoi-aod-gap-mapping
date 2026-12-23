"""Figures for the Vietnamese v2 update (final_report/figures_v2/). Reads saved result files only; scores nothing.
Each figure is drawn only if its input files exist, so the script can be re-run as results arrive.
Labels are in Vietnamese (the update is for Kien)."""
from pathlib import Path
import matplotlib; matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
ROOT, RES = HERE.parent, HERE / 'results'
OUT = ROOT / 'final_report' / 'figures_v2'; OUT.mkdir(parents=True, exist_ok=True)
plt.rcParams.update({'font.family': 'serif', 'font.serif': ['Times New Roman', 'Times', 'DejaVu Serif'], 'font.size': 9,
                     'axes.spines.top': False, 'axes.spines.right': False, 'axes.grid': True, 'grid.alpha': 0.2,
                     'savefig.dpi': 200, 'savefig.bbox': 'tight'})
BLUE, ORANGE, GRAY, INK, GREEN, RED = '#257de0', '#f47230', '#9aa5b1', '#2c2c2c', '#2a9d8f', '#c0392b'
WN = {'2020_2021': '2020-21', '2021_2022': '2021-22', '2022_2023': '2022-23', '2023_2024': '2023-24', '2024_2025': '2024-25'}
METHOD_COL = {'IDW': GRAY, 'CAMS-anchored IDW': '#7b8794', 'U-Net segment': '#a06cd5', 'U-Net fill': ORANGE,
              'U-Net fill (CAMS base)': BLUE, 'U-Net fill + time': GREEN, 'CAMS + offset': '#c9b28a'}
made = []


def save(fig, name):
    fig.savefig(OUT / name); plt.close(fig); made.append(name)


# 1. Prevalence of high pixels vs IoU, per held-out winter (+ 2024-25 second look).
if (RES / 'winter_conditions.csv').exists():
    wc = pd.read_csv(RES / 'winter_conditions.csv')
    sl = pd.read_csv(RES / 'v2_secondlook_results.csv') if (RES / 'v2_secondlook_results.csv').exists() else None
    fig, ax = plt.subplots(figsize=(5.0, 3.2))
    for m, mk in (('IDW', 'o'), ('U-Net fill', 's')):
        x, y = wc.share_high_in_gaps.values.copy(), wc[f'iou_{m}'].values.copy()
        if sl is not None:
            y[wc.winter == '2024_2025'] = sl[(sl.scope == 'pooled') & (sl.method == m)].iou_tuned.values[0]
        ax.scatter(x * 100, y, marker=mk, s=40, color=METHOD_COL[m], label=m, zorder=3, edgecolor='white', linewidth=0.8)
        dev = wc.winter != '2024_2025'
        b = np.polyfit(x[dev] * 100, y[dev], 1); xx = np.linspace(0, 45, 50)
        ax.plot(xx, np.polyval(b, xx), color=METHOD_COL[m], lw=0.9, ls='--', alpha=0.7)
    for _, r in wc.iterrows():
        yv = r['iou_U-Net fill'] if np.isfinite(r['iou_U-Net fill']) else sl[(sl.scope == 'pooled') & (sl.method == 'U-Net fill')].iou_tuned.values[0]
        ax.annotate(WN[r.winter] + (' (xem lại)' if r.winter == '2024_2025' else ''), (r.share_high_in_gaps * 100, yv),
                    textcoords='offset points', xytext=(5, 4), fontsize=7.5)
    ax.set_xlabel('Tỷ lệ điểm ảnh thật sự "cao" trong vùng mây giả lập (%)')
    ax.set_ylabel('IoU (ngưỡng cắt đã chỉnh)')
    ax.set_title('IoU đi theo tỷ lệ điểm "cao" của mùa đông, không chỉ theo phương pháp', loc='left', fontsize=9)
    ax.legend(frameon=False, fontsize=8, loc='lower right'); ax.set_xlim(0, 46)
    save(fig, 'fig_v1_prevalence_vs_iou.png')

    # 2. Winter conditions.
    fig, axes = plt.subplots(1, 3, figsize=(7.4, 2.4))
    xs = [WN[w] for w in wc.winter]; col = [GRAY] * 4 + [ORANGE]
    for ax, (k, lab, f) in zip(axes, (('mean_aod', 'AOD trung bình (khi trời quang)', 1), ('clear_frac', 'Tỷ lệ điểm ảnh trời quang (%)', 100),
                                      ('share_above_thr_all', 'Tỷ lệ AOD ≥ ngưỡng của fold (%)', 100))):
        ax.bar(xs, wc[k] * f, color=col, width=0.65)
        for i, v in enumerate(wc[k] * f):
            ax.text(i, v, f'{v:.2f}' if f == 1 else f'{v:.1f}', ha='center', va='bottom', fontsize=7)
        ax.set_title(lab, loc='left', fontsize=8.5); ax.grid(axis='x', visible=False); ax.tick_params(axis='x', labelsize=7, rotation=30)
    fig.suptitle('Năm mùa đông rất khác nhau (cam = 2024-25, chỉ "xem lại")', x=0.01, ha='left', fontsize=9)
    fig.tight_layout(); save(fig, 'fig_v2_winter_conditions.png')

# 3. Paired differences (forest plot), pooled + per winter.
if (RES / 'v2_paired.csv').exists():
    pr = pd.read_csv(RES / 'v2_paired.csv'); pr = pr[pr.metric == 'iou_tuned']
    pairs = [('U-Net fill', 'IDW'), ('U-Net fill (CAMS base)', 'IDW'), ('CAMS-anchored IDW', 'IDW'),
             ('U-Net fill', 'U-Net segment'), ('U-Net fill + time', 'U-Net fill')]
    lab = {('U-Net fill', 'IDW'): 'U-Net fill − IDW', ('U-Net fill (CAMS base)', 'IDW'): 'U-Net fill (CAMS base) − IDW',
           ('CAMS-anchored IDW', 'IDW'): 'CAMS-anchored IDW − IDW', ('U-Net fill', 'U-Net segment'): 'fill − segment (O1)',
           ('U-Net fill + time', 'U-Net fill'): 'fill + time − fill'}
    fig, ax = plt.subplots(figsize=(5.6, 3.0))
    for i, (a, b) in enumerate(pairs[::-1]):
        g = pr[(pr.a == a) & (pr.b == b)]
        p = g[g.scope == 'pooled'].iloc[0]
        c = GREEN if p.lo > 0 else RED if p.hi < 0 else GRAY
        ax.errorbar(p['diff'], i, xerr=[[p['diff'] - p.lo], [p.hi - p['diff']]], fmt='D', color=c, ms=5, capsize=3, lw=1.2, zorder=3)
        for k, (_, r) in enumerate(g[g.scope != 'pooled'].iterrows()):
            ax.plot(r['diff'], i + 0.22, 'o', ms=3, color=c, alpha=0.55)
        ax.text(0.068, i, f"{p['diff']:+.3f} [{p.lo:+.3f}; {p.hi:+.3f}]", va='center', fontsize=7.5)
    ax.axvline(0, color=INK, lw=0.8)
    ax.set_yticks(range(len(pairs)), [lab[x] for x in pairs[::-1]]); ax.grid(axis='y', visible=False)
    ax.set_xlim(-0.05, 0.11); ax.set_xlabel('Chênh lệch IoU theo cặp (cùng ngày, cùng ô)')
    ax.set_title('v2, 4 fold gộp: hình thoi = trung bình, 95% CI; chấm nhỏ = từng mùa đông', loc='left', fontsize=9)
    save(fig, 'fig_v3_paired_differences.png')

# 4. Seed 42 vs seed 7 (addendum A1).
s7 = HERE / 'seed7' / 'results' / 'v2_paired.csv'
if s7.exists() and (RES / 'v2_paired.csv').exists():
    a42 = pd.read_csv(RES / 'v2_paired.csv'); a7 = pd.read_csv(s7)
    fig, ax = plt.subplots(figsize=(5.4, 2.6))
    rows = [('U-Net fill', 'IDW', 'U-Net fill − IDW'), ('U-Net fill + time', 'U-Net fill', 'fill + time − fill')]
    for i, (a, b, l) in enumerate(rows):
        for j, (df, s, c) in enumerate(((a42, 'seed 42', ORANGE), (a7, 'seed 7', BLUE))):
            p = df[(df.scope == 'pooled') & (df.a == a) & (df.b == b) & (df.metric == 'iou_tuned')]
            if len(p):
                p = p.iloc[0]; y = i + (0.15 if j else -0.15)
                ax.errorbar(p['diff'], y, xerr=[[p['diff'] - p.lo], [p.hi - p['diff']]], fmt='o', color=c, capsize=3, label=s if i == 0 else None)
                ax.text(p.hi + 0.002, y, f"{p['diff']:+.3f}", va='center', fontsize=7.5)
    ax.axvline(0, color=INK, lw=0.8); ax.set_yticks(range(len(rows)), [r[2] for r in rows]); ax.grid(axis='y', visible=False)
    ax.set_xlabel('Chênh lệch IoU theo cặp, 4 fold gộp (95% CI)'); ax.legend(frameon=False, fontsize=8)
    ax.set_title('Kết quả có lặp lại với hạt giống ngẫu nhiên khác không?', loc='left', fontsize=9)
    save(fig, 'fig_v4_seed_repeat.png')

# 5. Real-cloud scenarios with v2 models (addendum A2).
if (RES / 'realcloud_v2_results.csv').exists():
    rc = pd.read_csv(RES / 'realcloud_v2_results.csv'); occ = pd.read_csv(RES / 'realcloud_v2_occurrence.csv')
    fig, axes = plt.subplots(1, 2, figsize=(7.6, 3.0), gridspec_kw=dict(width_ratios=[1, 1.5]))
    order = ['< 20%', '20–65% (main benchmark)', '65–90%', '90–99%', '≥ 99%']
    cols = ['#d8e6f3', BLUE, '#f4c27a', ORANGE, INK]
    pv = occ.pivot(index='winter', columns='cloud_share', values='share')[order] * 100
    bottom = np.zeros(len(pv))
    for k, c in zip(order, cols):
        axes[0].bar([WN[w] for w in pv.index], pv[k], bottom=bottom, color=c, label=k, width=0.65, edgecolor='white', linewidth=0.5)
        bottom += pv[k].values
    axes[0].set_ylabel('% số ô 64×64 km'); axes[0].tick_params(axis='x', rotation=30, labelsize=7); axes[0].grid(axis='x', visible=False)
    axes[0].set_title('A. Mây thật: phần lớn là kín hoàn toàn', loc='left', fontsize=9)
    axes[0].legend(frameon=False, fontsize=6.5, loc='upper left', bbox_to_anchor=(0, -0.28), ncol=2)
    scen = ['Real 20–65%', 'Heavy 65–90%', 'Very heavy 90–99%']
    meth = ['IDW', 'CAMS-anchored IDW', 'U-Net segment', 'U-Net fill', 'U-Net fill (CAMS base)', 'U-Net fill + time']
    wdt = 0.13
    for j, m in enumerate(meth):
        g = rc[rc.method == m].set_index('scenario').reindex(scen)
        x = np.arange(len(scen)) + (j - 2.5) * wdt
        axes[1].bar(x, g.iou_tuned, wdt * 0.92, color=METHOD_COL[m], label=m)
        axes[1].errorbar(x, g.iou_tuned, yerr=[g.iou_tuned - g.iou_tuned_lo, g.iou_tuned_hi - g.iou_tuned], fmt='none', ecolor=INK, lw=0.6, capsize=1.5)
    fc = rc[rc.scenario == 'Full cloud 100%'].set_index('method')
    xf = len(scen)
    for j, (m, c) in enumerate((('CAMS raw', '#c9b28a'), ('CAMS + previous offset', '#8c6d3f'), ('Everything is high', RED))):
        if m in fc.index:
            axes[1].bar(xf + (j - 1) * 0.2, fc.loc[m, 'iou_tuned'], 0.18, color=c, label=m)
    axes[1].set_xticks(list(range(len(scen))) + [xf], ['20–65%', '65–90%', '90–99%', 'Kín 100%'])
    axes[1].set_ylabel('IoU (ngưỡng cắt từ fold)'); axes[1].grid(axis='x', visible=False)
    axes[1].set_title('B–C. Mây thật trên 4 mùa đông được giữ lại', loc='left', fontsize=9)
    axes[1].legend(frameon=False, fontsize=6.5, ncol=3, loc='upper left', bbox_to_anchor=(0, -0.16))
    fig.tight_layout(); save(fig, 'fig_v5_real_cloud_v2.png')

# 6. Time-input diagnosis.
if (RES / 'time_diag_cases.csv').exists():
    tc = pd.read_csv(RES / 'time_diag_cases.csv'); ts = pd.read_csv(RES / 'time_diag_summary.csv'); st = pd.read_csv(RES / 'time_diag_strata.csv')
    fig, axes = plt.subplots(1, 3, figsize=(8.0, 2.6))
    x = np.arange(len(ts))
    axes[0].bar(x - 0.18, ts.train_coverage_mean * 100, 0.34, color=GRAY, label='huấn luyện (ngoài Hà Nội)')
    axes[0].bar(x + 0.18, ts.eval_coverage_mean * 100, 0.34, color=GREEN, label='đánh giá (ô Hà Nội)')
    axes[0].set_xticks(x, [WN[w] for w in ts.winter], rotation=30, fontsize=7); axes[0].grid(axis='x', visible=False)
    axes[0].set_title('A. % điểm mây có lượt bay\n   trước/sau nhìn thấy', loc='left', fontsize=8.5); axes[0].legend(frameon=False, fontsize=6.5, loc='upper center', bbox_to_anchor=(0.5, -0.25)); axes[0].set_ylim(0, 60)
    axes[1].bar(x - 0.27, ts.persist_abs_err, 0.26, color=GREEN, label='lượt bay bên cạnh')
    axes[1].bar(x, ts.idw_abs_err_covered, 0.26, color=GRAY, label='IDW')
    axes[1].bar(x + 0.27, ts.fill_abs_err_covered, 0.26, color=ORANGE, label='U-Net fill')
    axes[1].set_xticks(x, [WN[w] for w in ts.winter], rotation=30, fontsize=7); axes[1].grid(axis='x', visible=False)
    axes[1].set_title('B. Sai số tuyệt đối trên các\n   điểm có lượt bên cạnh', loc='left', fontsize=8.5); axes[1].legend(frameon=False, fontsize=6.5, loc='upper center', bbox_to_anchor=(0.5, -0.25), ncol=3)
    g = st[st.metric == 'iou_tuned']
    yy = np.arange(len(g))
    axes[2].errorbar(g.time_minus_fill, yy, xerr=[g.time_minus_fill - g.lo, g.hi - g.time_minus_fill], fmt='D', color=GREEN, capsize=3)
    for yv, (_, r) in zip(yy, g.iterrows()):
        axes[2].text(r.hi + 0.004, yv, f"{r.time_minus_fill:+.3f} ({int(r.cases)} ca)", va='center', fontsize=7)
    axes[2].axvline(0, color=INK, lw=0.8); axes[2].set_yticks(yy, g.coverage.replace({'no coverage': 'không phủ'})); axes[2].grid(axis='y', visible=False)
    axes[2].set_title('C. IoU (time − fill) theo độ phủ\n   của lượt bên cạnh', loc='left', fontsize=8.5)
    fig.tight_layout(); save(fig, 'fig_v6_time_diagnosis.png')

print('made:', made)
