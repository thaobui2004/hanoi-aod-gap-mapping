"""Step 0 of the v2 plan (docs/26): does U-Net fill still improve with more training data?

Retrains U-Net fill (v1 architecture, inputs, loss, seed rule) on a random fraction of the
winter 2023-24 training patches, sampled by FRAME (overpass) so that whole overpasses are kept
or dropped. Number of gradient steps is held equal to the v1 run (epochs scaled by 1/fraction),
so the curve measures data, not compute. Scored on the v1 validation cases (999, winter 2023-24
Hanoi box): MAE and IoU at the fixed threshold 0.462, pooled per date, dates averaged.
v1 files are only read; outputs go to week3_multiwinter/.
"""
from pathlib import Path
import argparse, importlib.util, json, time

import numpy as np
import pandas as pd
import torch

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
spec = importlib.util.spec_from_file_location('v1', ROOT / 'week2_aod_pipeline' / '05_train_unet.py')
v1 = importlib.util.module_from_spec(spec); spec.loader.exec_module(v1)
THR = v1.THRESHOLD


def evaluate(model, val, v, device):
    rows = []
    if model is not None: model.eval()
    loader = torch.utils.data.DataLoader(val, batch_size=128, shuffle=False)
    i = 0
    with torch.no_grad():
        for x, y in loader:
            fill = (x[:, 2] + model(x.to(device)).cpu()).numpy() if model is not None else x[:, 2].numpy()
            ref, gap = y[:, 0].numpy(), y[:, 1].numpy().astype(bool)
            for k in range(len(x)):
                rows.append(dict(date=v['date'][i], err=np.abs(fill[k] - ref[k])[gap[k]].sum(), n=gap[k].sum(),
                                 inter=((fill[k] >= THR) & (ref[k] >= THR))[gap[k]].sum(),
                                 union=((fill[k] >= THR) | (ref[k] >= THR))[gap[k]].sum())); i += 1
    d = pd.DataFrame(rows).groupby('date').sum()
    d = d[d.n > 0]
    iou = (d.inter / d.union.where(d.union > 0)).mean()
    return dict(mae=round(float((d.err / d.n).mean()), 4), iou_fixed=round(float(iou), 4), dates=len(d))


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--fraction', type=float, required=True)
    p.add_argument('--seed', type=int, default=42)
    p.add_argument('--eval-only-v1', action='store_true', help='score the frozen v1 checkpoint and IDW (sanity check)')
    a = p.parse_args()
    device = 'cuda' if torch.cuda.is_available() else 'mps' if torch.backends.mps.is_available() else 'cpu'
    train, val, _ = v1.load(device, 'standard')
    with np.load(ROOT / 'data' / 'unet' / 'val_cases.npz') as d:
        v = {'date': d['date']}
    out = HERE / 'results' / 'learning_curve.csv'
    def save(row):
        df = pd.concat([pd.read_csv(out), pd.DataFrame([row])]) if out.exists() else pd.DataFrame([row])
        df.to_csv(out, index=False); print(row, flush=True)
    if a.eval_only_v1:
        save(dict(model='IDW', fraction=1.0, seed=None, **evaluate(None, val, v, device)))
        m = v1.UNet(base=v1.CONFIG['base']).to(device)
        m.load_state_dict(torch.load(ROOT / 'week2_aod_pipeline' / 'checkpoints' / 'unet_fill.pt', map_location=device))
        save(dict(model='U-Net fill (v1 checkpoint)', fraction=1.0, seed=42, **evaluate(m, val, v, device)))
        return
    with np.load(ROOT / 'data' / 'Hanoi_AOD' / 'outside.npz') as d:
        frame = d['patch_index'][:, 0]
    rng = np.random.default_rng(a.seed)
    frames = np.unique(frame)
    keep_frames = rng.choice(frames, int(round(a.fraction * len(frames))), replace=False)
    keep = np.isin(frame[train.ref_id], keep_frames)
    for attr in ('ref_id', 'mask_id', 'idw', 'dist'):
        setattr(train, attr, getattr(train, attr)[keep])
    epochs = int(round(v1.CONFIG['epochs'] / a.fraction))
    torch.manual_seed(a.seed); np.random.seed(a.seed)
    loader = torch.utils.data.DataLoader(train, batch_size=v1.CONFIG['batch'], shuffle=True, drop_last=True)
    vloader = torch.utils.data.DataLoader(val, batch_size=128, shuffle=False)
    model = v1.UNet(base=v1.CONFIG['base']).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=v1.CONFIG['lr'], weight_decay=v1.CONFIG['weight_decay'])
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, v1.CONFIG['lr'], total_steps=epochs * len(loader))
    name = f'fill_frac{a.fraction:g}_seed{a.seed}'
    print(f'{name}: frames {len(keep_frames)}/{len(frames)} cases {len(train)} epochs {epochs} steps {epochs*len(loader)}', flush=True)
    best = np.inf
    for ep in range(1, epochs + 1):
        t = time.time(); model.train()
        for x, y in loader:
            x, y = x.to(device), y.to(device)
            loss = v1.loss_fn('fill', model(x), x, y, None)
            opt.zero_grad(); loss.backward(); opt.step(); sched.step()
        model.eval(); num = den = 0.0
        with torch.no_grad():
            for x, y in vloader:
                x, y = x.to(device), y.to(device); n = y[:, 1].sum().item()
                num += v1.loss_fn('fill', model(x), x, y, None).item() * n; den += n
        if num / den < best:
            best = num / den; torch.save(model.state_dict(), HERE / 'checkpoints' / f'{name}.pt')
        print(f'epoch {ep} val {num/den:.4f} ({time.time()-t:.0f}s)', flush=True)
    model.load_state_dict(torch.load(HERE / 'checkpoints' / f'{name}.pt', map_location=device))
    save(dict(model='U-Net fill', fraction=a.fraction, seed=a.seed, frames=len(keep_frames), cases=len(train),
              epochs=epochs, best_val_loss=round(best, 5), **evaluate(model, val, v, device)))


if __name__ == '__main__':
    main()
