"""Case gallery for the Vietnamese v2 update: examples the models get right and wrong (seed-42 fold models).

Cases are chosen by FIXED rules (written before any image was looked at), from the eval cases of the
four held-out winters, using the case-level IoU of the high-AOD map at each fold's tuned cut-off.
Only cases with >= 150 truly high hidden pixels AND >= 150 not-high hidden pixels are eligible for
groups 1-5, so every chosen case has a real high/not-high boundary to find.
  1 correct       highest U-Net fill IoU (one per winter, best first)
  2 false alarm   most false-positive pixels as a share of hidden pixels (U-Net fill)
  3 missed        most false-negative pixels as a share of hidden pixels (U-Net fill)
  4 U-Net helps   largest IoU gain of U-Net fill over IDW
  5 U-Net hurts   largest IoU loss of U-Net fill against IDW
  6 far gap       largest mean distance to the nearest visible pixel (eligible: >= 150 high pixels only)
Each group shows 2 cases. Figures: final_report/figures_v2/fig_v7_gallery_<group>.png
Table: results/case_gallery.csv (the chosen cases) and results/case_stats.csv (every eval case)
"""
from pathlib import Path
import json, sys

import matplotlib; matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.colors import ListedColormap
import numpy as np
import pandas as pd
import torch

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import v2lib  # noqa: E402

RES, OUT = HERE / 'results', HERE.parent / 'final_report' / 'figures_v2'
MIN_PX, PER_GROUP = 150, 2
plt.rcParams.update({'font.family': 'serif', 'font.serif': ['Times New Roman', 'Times', 'DejaVu Serif'], 'font.size': 8,
                     'savefig.dpi': 200, 'savefig.bbox': 'tight'})
WN = {'2020_2021': '2020-21', '2021_2022': '2021-22', '2022_2023': '2022-23', '2023_2024': '2023-24'}
# high-map colours: 0 outside gap (light grey), 1 TN (white), 2 TP (green), 3 FP (orange), 4 FN (purple), 5 invalid (dark grey)
HMAP = ListedColormap(['#e6e6e6', '#ffffff', '#2a9d8f', '#f4a261', '#7b2cbf', '#555555'])


def predict(ds, ck, device):
    net = v2lib.v1.UNet(cin=5, base=v2lib.v1.CONFIG['base']).to(device)
    net.load_state_dict(torch.load(HERE / 'checkpoints' / ck, map_location=device)); net.eval()
    out = []
    with torch.no_grad():
        for x, _ in torch.utils.data.DataLoader(ds, batch_size=128, shuffle=False):
            out.append(x[:, 2].numpy() + net(x.to(device)).cpu().numpy())
    return np.concatenate(out)


def iou(t, p):
    u = (t | p).sum()
    return (t & p).sum() / u if u else np.nan


def main():
    device = 'cuda' if torch.cuda.is_available() else 'mps' if torch.backends.mps.is_available() else 'cpu'
    stats, keep = [], {}
    for w in v2lib.DEV:
        fold = f'hold{w}'
        cf = json.loads((RES / 'eval' / f'{fold}_cutoffs.json').read_text())
        thr, cu, ci = cf['threshold'], cf['tuned']['U-Net fill'], cf['tuned']['IDW']
        ds, meta = v2lib.box_set([w], 'eval', 'idw', False)
        pu = predict(ds, f'{fold}_fill.pt', device)
        for i, m in enumerate(meta.itertuples()):
            ref = ds.refs[i]; valid = np.isfinite(ref); gap = valid & ds.masks[i]
            t = ref[gap] >= thr; u = pu[i][gap] >= cu; d = ds.base[i][gap] >= ci
            stats.append(dict(winter=w, date=m.date, frame=m.frame, row=m.row, col=m.col, idx=i, thr=thr,
                              n_gap=int(gap.sum()), n_high=int(t.sum()), n_low=int((~t).sum()),
                              gap_share=float(ds.masks[i].mean()), mean_dist=float(ds.dist[i][gap].mean()),
                              near_thr=float((np.abs(ref[gap] - thr) < 0.05).mean()),
                              iou_unet=iou(t, u), iou_idw=iou(t, d),
                              fp_unet=float((~t & u).mean()), fn_unet=float((t & ~u).mean()),
                              mae_unet=float(np.abs(pu[i][gap] - ref[gap]).mean()),
                              mae_idw=float(np.abs(ds.base[i][gap] - ref[gap]).mean())))
        keep[w] = (ds, pu, cf)
    s = pd.DataFrame(stats); s.round(5).to_csv(RES / 'case_stats.csv', index=False)
    s['gain'] = s.iou_unet - s.iou_idw
    el = s[(s.n_high >= MIN_PX) & (s.n_low >= MIN_PX)]
    groups = {
        'correct': ('Dự đoán đúng (IoU cao nhất)', el.sort_values('iou_unet', ascending=False).drop_duplicates('winter')),
        'false_alarm': ('Báo động giả (dự đoán "cao" nhưng thật ra không cao)', el.sort_values('fp_unet', ascending=False)),
        'missed': ('Bỏ sót (thật ra cao nhưng dự đoán không cao)', el.sort_values('fn_unet', ascending=False)),
        'unet_helps': ('U-Net tốt hơn IDW nhiều nhất', el.sort_values('gain', ascending=False)),
        'unet_hurts': ('U-Net kém hơn IDW nhiều nhất', el.sort_values('gain')),
        'far_gap': ('Khoảng trống xa điểm nhìn thấy nhất', s[s.n_high >= MIN_PX].sort_values('mean_dist', ascending=False)),
    }
    chosen = []
    for g, (title, cand) in groups.items():
        cand = cand.drop_duplicates(['winter', 'date', 'frame', 'row', 'col'])     # one view per target patch
        sel = cand.head(PER_GROUP)
        chosen.append(sel.assign(group=g))
        fig, axes = plt.subplots(len(sel), 6, figsize=(10.5, 2.0 * len(sel) + 0.9), constrained_layout=True)
        axes = np.atleast_2d(axes)
        for r, c in enumerate(sel.itertuples()):
            ds, pu, cf = keep[c.winter]; i = c.idx
            ref = ds.refs[i]; valid = np.isfinite(ref); mask = ds.masks[i]; gap = valid & mask; vis = valid & ~mask
            thr = cf['threshold']
            def hm(pred, cut):
                h = np.zeros(ref.shape, int); h[~mask] = 0; h[mask & ~valid] = 5
                t = np.nan_to_num(ref) >= thr; p = pred >= cut
                h[gap & ~t & ~p] = 1; h[gap & t & p] = 2; h[gap & ~t & p] = 3; h[gap & t & ~p] = 4
                return h
            shown = np.where(vis, ref, np.nan)
            panels = [(np.where(valid, ref, np.nan), 'Sự thật (AOD MAIAC)'), (shown, 'Đầu vào (phần nhìn thấy)'),
                      (np.where(mask, ds.base[i], ref), f'IDW (MAE {c.mae_idw:.3f})'),
                      (np.where(mask, pu[i], ref), f'U-Net fill (MAE {c.mae_unet:.3f})')]
            for k, (img, lab) in enumerate(panels):
                ax = axes[r, k]; im = ax.imshow(img, vmin=0, vmax=max(1.0, thr * 1.6), cmap='magma')
                if k in (0, 2, 3):
                    ax.contour(mask, levels=[0.5], colors='cyan', linewidths=0.6)
                ax.set_title(lab, fontsize=7.5); ax.set_xticks([]); ax.set_yticks([])
            for k, (pred, cut, lab) in ((4, (ds.base[i], cf['tuned']['IDW'], 'IDW')), (5, (pu[i], cf['tuned']['U-Net fill'], 'U-Net fill'))):
                ax = axes[r, k]; ax.imshow(hm(pred, cut), cmap=HMAP, vmin=-0.5, vmax=5.5, interpolation='nearest')
                v = c.iou_idw if k == 4 else c.iou_unet
                ax.set_title(f'Bản đồ "cao": {lab} (IoU {v:.2f})', fontsize=7.5); ax.set_xticks([]); ax.set_yticks([])
            axes[r, 0].set_ylabel(f'{WN[c.winter]} · {c.date}\nmây {c.gap_share:.0%}, cao {c.n_high / c.n_gap:.0%}\n'
                                  f'k/c TB {c.mean_dist:.0f} km', fontsize=7)
        fig.colorbar(im, ax=axes[-1, :4], orientation='horizontal', fraction=0.08, aspect=40, label='AOD (550 nm); trắng = không có số liệu hoặc bị che')
        from matplotlib.patches import Patch
        fig.legend(handles=[Patch(color='#2a9d8f', label='đúng: cao'), Patch(color='#ffffff', ec='#999', label='đúng: không cao'),
                            Patch(color='#f4a261', label='báo động giả'), Patch(color='#7b2cbf', label='bỏ sót'),
                            Patch(color='#e6e6e6', label='ngoài vùng mây'), Patch(color='#555555', label='không có số liệu')],
                   loc='outside lower center', ncol=6, frameon=False, fontsize=7)
        fig.suptitle(f'{title}. Viền xanh = vùng mây giả lập; ngưỡng "cao" lấy theo từng fold', fontsize=9)
        fig.savefig(OUT / f'fig_v7_gallery_{g}.png'); plt.close(fig)
    pd.concat(chosen).round(4).to_csv(RES / 'case_gallery.csv', index=False)
    print(pd.concat(chosen)[['group', 'winter', 'date', 'n_gap', 'n_high', 'gap_share', 'mean_dist', 'near_thr',
                             'iou_idw', 'iou_unet', 'fp_unet', 'fn_unet', 'mae_idw', 'mae_unet']].round(3).to_string(index=False))


if __name__ == '__main__':
    main()
