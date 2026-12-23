"""Score every method on one fold (protocol_v2.json): per-date sums for the held-out winter.

Cut-offs are tuned on the fold's INNER-VALIDATION cases (training winters) only, pooled IoU over a
grid (fill methods: threshold +/- 0.15 step 0.01; segment: probability 0.05-0.95 step 0.05).
Per held-out date and method we store sums for: MAE, IoU at the fold threshold (fixed cut-off and
tuned cut-off), tolerance-band IoU (pixels with |truth - threshold| < 0.05 ignored), and IoU at the
v1 threshold 0.462 (sensitivity; fixed cut-off 0.462, segment re-labelled is not possible -> skipped).

  --holdout <winter>          fold evaluation on that development winter
  --holdout none --second-look  final models on 2024-25 (run ONCE, at the very end)
Output: results/eval/<fold>_per_date.csv, results/eval/<fold>_cutoffs.json
"""
from pathlib import Path
import argparse, json

import numpy as np
import pandas as pd
import torch

import v2lib

HERE = Path(__file__).resolve().parent
FILL = ['IDW', 'CAMS + offset', 'CAMS-anchored IDW', 'U-Net fill', 'U-Net fill (CAMS base)', 'U-Net fill + time']
UNET = {'U-Net fill': 'fill', 'U-Net fill (CAMS base)': 'fill_cams', 'U-Net fill + time': 'fill_time', 'U-Net segment': 'segment'}
V1_THRESHOLD, BAND = 0.462, 0.05


def predict(fold, split, winters, device):
    """Return per-case dict: truth (gap pixels), and per method the value (fill) or probability (segment)."""
    out = None
    for base_kind, time_input, methods in (('idw', False, ['U-Net fill', 'U-Net segment']),
                                           ('anchored', False, ['U-Net fill (CAMS base)']),
                                           ('idw', True, ['U-Net fill + time'])):
        ds, meta = v2lib.box_set(winters, split, base_kind, time_input)
        nets = {}
        for m in methods:
            ck = HERE / 'checkpoints' / f'{fold}_{UNET[m]}.pt'
            if ck.exists():
                net = v2lib.v1.UNet(cin=9 if time_input else 5, base=v2lib.v1.CONFIG['base']).to(device)
                net.load_state_dict(torch.load(ck, map_location=device)); nets[m] = net.eval()
            else:
                print(f'  (no checkpoint for {m}: skipped)')
        if out is None:
            out = [dict() for _ in range(len(ds))]
        loader = torch.utils.data.DataLoader(ds, batch_size=128, shuffle=False)
        i = 0
        with torch.no_grad():
            for x, y in loader:
                res = {m: net(x.to(device)).cpu().numpy() for m, net in nets.items()}
                xn, yn = x.numpy(), y.numpy()
                for k in range(len(x)):
                    gap = yn[k, 1].astype(bool)
                    o = out[i]
                    if base_kind == 'idw' and not time_input:
                        o['truth'] = yn[k, 0][gap]
                        o['IDW'] = xn[k, 2][gap]
                        o['CAMS + offset'] = xn[k, 3][gap]
                    if base_kind == 'anchored':
                        o['CAMS-anchored IDW'] = xn[k, 2][gap]
                    for m, r in res.items():
                        o[m] = (1 / (1 + np.exp(-r[k])))[gap] if m == 'U-Net segment' else (xn[k, 2] + r[k])[gap]
                    i += 1
    return out, meta


def tune(cases, method, thr):
    grid = np.round(np.arange(0.05, 0.951, 0.05), 2) if method == 'U-Net segment' else np.round(np.arange(thr - 0.15, thr + 0.151, 0.01), 3)
    best, arg = -1, None
    for g in grid:
        tp = fp = fn = 0
        for c in cases:
            if method not in c:
                break
            t = c['truth'] >= thr; p = c[method] >= g
            tp += (t & p).sum(); fp += (~t & p).sum(); fn += (t & ~p).sum()
        else:
            iou = tp / max(tp + fp + fn, 1)
            if iou > best:
                best, arg = iou, float(g)
    return arg


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--holdout', required=True, choices=v2lib.DEV + ['none'])
    ap.add_argument('--second-look', action='store_true')
    a = ap.parse_args()
    if a.holdout == 'none' and not a.second_look:
        ap.error('--holdout none is only for the --second-look on 2024-25')
    train_w = [w for w in v2lib.DEV if w != a.holdout]
    eval_w = [v2lib.SECOND_LOOK] if a.second_look else [a.holdout]
    fold = f'hold{a.holdout}' if a.holdout != 'none' else 'alldev'
    thr = v2lib.threshold(train_w)
    device = 'cuda' if torch.cuda.is_available() else 'mps' if torch.backends.mps.is_available() else 'cpu'
    print(f'{fold}: threshold {thr:.3f}; tuning on inner-val of {train_w}; scoring {eval_w}', flush=True)

    iv, _ = predict(fold, 'innerval', train_w, device)
    methods = [m for m in FILL + ['U-Net segment'] if m in iv[0]]
    cut = {m: tune(iv, m, thr) for m in methods}
    fixed = {m: (0.5 if m == 'U-Net segment' else thr) for m in methods}
    del iv
    ev, meta = predict(fold, 'eval', eval_w, device)
    rows = []
    for c, (_, mrow) in zip(ev, meta.iterrows()):
        t = c['truth']
        band = np.abs(t - thr) >= BAND
        for m in methods:
            p = c[m]
            r = dict(winter=mrow.winter, date=mrow.date, method=m, n=len(t))
            for tag, co in (('fixed', fixed[m]), ('tuned', cut[m])):
                ph = p >= co; th = t >= thr
                r[f'tp_{tag}'], r[f'fp_{tag}'], r[f'fn_{tag}'] = int((th & ph).sum()), int((~th & ph).sum()), int((th & ~ph).sum())
            ph, th = (p >= cut[m])[band], (t >= thr)[band]
            r['tp_band'], r['fp_band'], r['fn_band'] = int((th & ph).sum()), int((~th & ph).sum()), int((th & ~ph).sum())
            if m != 'U-Net segment':
                r['abs_err'] = float(np.abs(p - t).sum())
                ph, th = p >= V1_THRESHOLD, t >= V1_THRESHOLD
                r['tp_v1thr'], r['fp_v1thr'], r['fn_v1thr'] = int((th & ph).sum()), int((~th & ph).sum()), int((th & ~ph).sum())
            rows.append(r)
    df = pd.DataFrame(rows).groupby(['winter', 'date', 'method'], as_index=False).sum(numeric_only=True)
    (HERE / 'results' / 'eval').mkdir(parents=True, exist_ok=True)
    name = fold + ('_secondlook' if a.second_look else '')
    df.to_csv(HERE / 'results' / 'eval' / f'{name}_per_date.csv', index=False)
    (HERE / 'results' / 'eval' / f'{name}_cutoffs.json').write_text(json.dumps(dict(threshold=thr, fixed=fixed, tuned=cut), indent=2))
    print(f'{name}: {meta.date.nunique()} dates, {len(meta)} cases, methods {methods}; tuned cut-offs {cut}', flush=True)


if __name__ == '__main__':
    main()
