"""Train one v2 model for one fold (protocol_v2.json).

  --holdout <winter>  leave-one-winter-out fold: train on the other three development winters
  --holdout none      final model on all four development winters (for the single 2024-25 second look)
  --model fill | fill_cams | segment | fill_time
  --steps 5000 (frozen): epochs = ceil(steps / batches per epoch)

Checkpoint = lowest inner-validation loss (Hanoi-box cases of the TRAINING winters only).
The held-out winter and 2024-25 are never loaded here.
Outputs: 03_multiwinter_extension/checkpoints/<fold>_<model>.pt, results/train/<fold>_<model>.{csv,json}
"""
from pathlib import Path
import argparse, json, time

import numpy as np
import pandas as pd
import torch

import v2lib

HERE = Path(__file__).resolve().parent


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--holdout', required=True, choices=v2lib.DEV + ['none'])
    ap.add_argument('--model', required=True, choices=list(v2lib.MODELS))
    ap.add_argument('--steps', type=int, default=5000, help="gradient steps (protocol: v1 budget 20 epochs x 250 batches = 5000)")
    ap.add_argument('--smoke', action='store_true', help='tiny run to test the code (results not kept)')
    a = ap.parse_args()
    task, kind, base_kind, time_input = v2lib.MODELS[a.model]
    winters = [w for w in v2lib.DEV if w != a.holdout]
    fold = f'hold{a.holdout}' if a.holdout != 'none' else 'alldev'
    name = f'{fold}_{a.model}' + ('_smoke' if a.smoke else '')
    thr = v2lib.threshold(winters)
    cfg = v2lib.v1.CONFIG
    torch.manual_seed(cfg['seed']); np.random.seed(cfg['seed'])
    device = 'cuda' if torch.cuda.is_available() else 'mps' if torch.backends.mps.is_available() else 'cpu'

    train = v2lib.training_set(winters, kind, time_input)
    val, _ = v2lib.box_set(winters, 'innerval', base_kind, time_input)
    if a.smoke:
        train.ref_index, train.masks, train.base, train.dist = (x[:256] for x in (train.ref_index, train.masks, train.base, train.dist))
    loader = torch.utils.data.DataLoader(train, batch_size=cfg['batch'], shuffle=True, drop_last=True)
    vloader = torch.utils.data.DataLoader(val, batch_size=128, shuffle=False)
    a.epochs = max(1, -(-a.steps // len(loader)))          # ceil: at least the step budget
    model = v2lib.v1.UNet(cin=9 if time_input else 5, base=cfg['base']).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=cfg['lr'], weight_decay=cfg['weight_decay'])
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, cfg['lr'], total_steps=a.epochs * len(loader))
    print(f'{name}: train winters {winters}, threshold {thr:.3f}, train {len(train)}, inner-val {len(val)}, '
          f'channels {9 if time_input else 5}, epochs {a.epochs}, device {device}', flush=True)

    (HERE / 'checkpoints').mkdir(exist_ok=True); (HERE / 'results' / 'train').mkdir(parents=True, exist_ok=True)
    ckpt = HERE / 'checkpoints' / f'{name}.pt'
    hist, best = [], np.inf
    for ep in range(1, a.epochs + 1):
        t0, losses = time.time(), []
        model.train()
        for x, y in loader:
            x, y = x.to(device), y.to(device)
            loss = v2lib.loss_fn(task, model(x), x, y, thr)
            opt.zero_grad(); loss.backward(); opt.step(); sched.step(); losses.append(loss.item())
        model.eval(); num = den = 0.0
        with torch.no_grad():
            for x, y in vloader:
                if a.smoke and den > 0:
                    break
                x, y = x.to(device), y.to(device); n = y[:, 1].sum().item()
                num += v2lib.loss_fn(task, model(x), x, y, thr).item() * n; den += n
        vl = num / den
        if vl < best:
            best = vl; torch.save(model.state_dict(), ckpt)
        hist.append(dict(epoch=ep, train_loss=np.mean(losses), val_loss=vl, seconds=time.time() - t0))
        print(f'epoch {ep:2d} train {np.mean(losses):.4f} inner-val {vl:.4f}{" *best" if vl == best else ""} '
              f'({time.time() - t0:.0f}s)', flush=True)
    pd.DataFrame(hist).to_csv(HERE / 'results' / 'train' / f'{name}.csv', index=False)
    (HERE / 'results' / 'train' / f'{name}.json').write_text(json.dumps(dict(
        cfg, model=a.model, task=task, cases=kind, base=base_kind, time_input=time_input, holdout=a.holdout,
        train_winters=winters, threshold=round(thr, 4), epochs=a.epochs, n_train=len(train), n_innerval=len(val),
        steps=a.epochs * len(loader), best_innerval_loss=round(best, 5), device=device), indent=2))


if __name__ == '__main__':
    main()
