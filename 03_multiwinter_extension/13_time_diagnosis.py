"""Why does U-Net fill + time score below U-Net fill? (diagnosis for addendum A1, docs/27; descriptive, no tuning)

Per leave-one-winter-out fold (seed-42 checkpoints, fold cut-offs from results/eval/<fold>_cutoffs.json):
1  coverage: share of hidden (gap) pixels where the previous or next pass has a valid retrieval,
   for the held-out box cases and for the training samples (outside patches) of the same fold
2  lag: hours between the target pass and its previous / next pass
3  persistence error: |neighbour-pass AOD - truth| on covered gap pixels vs |IDW - truth|, |U-Net fill - truth|
4  stratified score: time - fill paired IoU (tuned) and MAE by coverage bin (0, 0-50%, >50%), bootstrap over dates
Outputs: results/time_diag_{cases,summary,strata}.csv
"""
from pathlib import Path
import importlib.util, json, sys

import numpy as np
import pandas as pd
import torch

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import v2lib  # noqa: E402

RES = HERE / 'results'
spec = importlib.util.spec_from_file_location('summ', HERE / '09_summarise.py')
summ = importlib.util.module_from_spec(spec); spec.loader.exec_module(summ)
BINS = [(-0.01, 0.0, 'no coverage'), (0.0, 0.5, '0–50%'), (0.5, 1.01, '> 50%')]


def predict(ds, ck, time_input, device):
    net = v2lib.v1.UNet(cin=9 if time_input else 5, base=v2lib.v1.CONFIG['base']).to(device)
    net.load_state_dict(torch.load(HERE / 'checkpoints' / ck, map_location=device)); net.eval()
    out = []
    with torch.no_grad():
        for x, _ in torch.utils.data.DataLoader(ds, batch_size=128, shuffle=False):
            out.append(x[:, 2].numpy() + net(x.to(device)).cpu().numpy())
    return np.concatenate(out)


def train_coverage(winters):
    tr = v2lib.training_set(winters, 'standard', True)
    cov = []
    for s in range(0, len(tr), 4096):
        r = tr.ref_index[s:s + 4096]; m = tr.masks[s:s + 4096]
        gap = np.isfinite(tr.refs[r]) & m
        nb = np.isfinite(tr.prev[r]) | np.isfinite(tr.next[r])
        cov.append((gap & nb).sum((1, 2)) / np.maximum(gap.sum((1, 2)), 1))
    return np.concatenate(cov)


def main():
    device = 'cuda' if torch.cuda.is_available() else 'mps' if torch.backends.mps.is_available() else 'cpu'
    rows, summary = [], []
    for w in v2lib.DEV:
        fold = f'hold{w}'; train_w = [x for x in v2lib.DEV if x != w]
        cf = json.loads((RES / 'eval' / f'{fold}_cutoffs.json').read_text()); thr, cut = cf['threshold'], cf['tuned']
        ds_t, meta = v2lib.box_set([w], 'eval', 'idw', True)
        ds_f, _ = v2lib.box_set([w], 'eval', 'idw', False)
        p_fill = predict(ds_f, f'{fold}_fill.pt', False, device)
        p_time = predict(ds_t, f'{fold}_fill_time.pt', True, device)
        frames = pd.read_csv(v2lib.DER / f'frames_{w}.csv')
        times = pd.to_datetime(frames.utc).dt.tz_localize(None).values
        pf, nf = v2lib.nbr.neighbour_frames(frames)
        lag = lambda a, b: np.where(b >= 0, np.abs((times[a] - times[np.maximum(b, 0)]) / np.timedelta64(1, 'h')), np.nan)
        for i, m in enumerate(meta.itertuples()):
            ref = ds_t.refs[i]; valid = np.isfinite(ref); gap = valid & ds_t.masks[i]
            pv, nv = ds_t.prev[i], ds_t.next[i]
            covered = gap & (np.isfinite(pv) | np.isfinite(nv))
            nb = np.where(np.isfinite(pv), pv, nv)            # previous pass first, else next
            t = ref[gap]
            r = dict(winter=w, date=m.date, case=i, n_gap=int(gap.sum()), coverage=covered.sum() / gap.sum(),
                     lag_prev_h=float(lag(m.frame, pf[m.frame])), lag_next_h=float(lag(m.frame, nf[m.frame])),
                     persist_abs_err=float(np.abs(nb[covered] - ref[covered]).mean()) if covered.any() else np.nan,
                     idw_abs_err_covered=float(np.abs(ds_t.base[i][covered] - ref[covered]).mean()) if covered.any() else np.nan,
                     fill_abs_err_covered=float(np.abs(p_fill[i][covered] - ref[covered]).mean()) if covered.any() else np.nan,
                     time_abs_err_covered=float(np.abs(p_time[i][covered] - ref[covered]).mean()) if covered.any() else np.nan)
            for name, p in (('fill', p_fill[i][gap]), ('time', p_time[i][gap])):
                th, ph = t >= thr, p >= cut['U-Net fill' if name == 'fill' else 'U-Net fill + time']
                r[f'tp_{name}'], r[f'fp_{name}'], r[f'fn_{name}'] = int((th & ph).sum()), int((~th & ph).sum()), int((th & ~ph).sum())
                r[f'abs_err_{name}'] = float(np.abs(p - t).sum())
            rows.append(r)
        tc = train_coverage(train_w)
        c = pd.DataFrame([x for x in rows if x['winter'] == w])
        summary.append(dict(winter=w, eval_cases=len(c), eval_coverage_mean=c.coverage.mean(),
                            eval_share_no_coverage=(c.coverage == 0).mean(), train_samples=len(tc),
                            train_coverage_mean=tc.mean(), train_share_no_coverage=(tc == 0).mean(),
                            lag_prev_median_h=c.lag_prev_h.median(), lag_next_median_h=c.lag_next_h.median(),
                            persist_abs_err=c.persist_abs_err.mean(), idw_abs_err_covered=c.idw_abs_err_covered.mean(),
                            fill_abs_err_covered=c.fill_abs_err_covered.mean(), time_abs_err_covered=c.time_abs_err_covered.mean()))
        print(summary[-1], flush=True)
        del ds_t, ds_f
    cases = pd.DataFrame(rows); cases.to_csv(RES / 'time_diag_cases.csv', index=False)
    pd.DataFrame(summary).round(4).to_csv(RES / 'time_diag_summary.csv', index=False)
    rng = np.random.default_rng(42); strata = []
    for lo, hi, lab in BINS:
        g = cases[(cases.coverage > lo) & (cases.coverage <= hi)]
        pdt = g.groupby(['winter', 'date']).sum(numeric_only=True)
        iou = lambda k: pdt[f'tp_{k}'] / (pdt[f'tp_{k}'] + pdt[f'fp_{k}'] + pdt[f'fn_{k}']).replace(0, np.nan)
        mae = lambda k: pdt[f'abs_err_{k}'] / pdt.n_gap
        for metric, a, b in (('iou_tuned', iou('time'), iou('fill')), ('mae', mae('time'), mae('fill'))):
            m, l, h, n = summ.boot((a - b).to_numpy(dtype=float), rng)
            strata.append(dict(coverage=lab, cases=len(g), metric=metric, time_minus_fill=m, lo=l, hi=h, dates=n,
                               verdict=summ.verdict(metric, l, h)))
    st = pd.DataFrame(strata); st.round(4).to_csv(RES / 'time_diag_strata.csv', index=False)
    print(st.round(4).to_string(index=False))


if __name__ == '__main__':
    main()
