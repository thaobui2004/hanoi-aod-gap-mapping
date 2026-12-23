"""Train one U-Net: --task fill (predict AOD) or --task segment (predict high / not high).

Both tasks use the same architecture, inputs, epochs, batch size, optimiser and seed;
only the output head and loss differ. Loss is computed on hidden valid pixels only.
Runs on Apple GPU (mps), CUDA (e.g. Colab) or CPU, whichever is available.

Inputs (5 channels): masked AOD, visible mask, IDW fill, CAMS + offset, distance to visible / 64
  fill:    AOD = IDW fill + U-Net output          loss = L1 on hidden pixels
  segment: logit for AOD >= threshold             loss = weighted BCE on hidden pixels
The checkpoint with the lowest validation loss is kept (validation = winter 2023-24 Hanoi box).
"""
from pathlib import Path
import argparse, json, time

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F

ROOT = Path(__file__).resolve().parents[1]
DATA, CAMS, UNET = ROOT / 'data' / 'Hanoi_AOD', ROOT / 'data' / 'CAMS', ROOT / 'data' / 'unet'
OUT = Path(__file__).resolve().parent
THRESHOLD = json.loads((ROOT / '01_preliminary_analysis' / 'splits' / 'preliminary_config.json').read_text())['threshold']
CONFIG = dict(epochs=20, batch=64, lr=1e-3, weight_decay=1e-4, base=32, seed=42, pos_weight_cap=10.0)


class Samples(torch.utils.data.Dataset):
    def __init__(self, refs, cams, masks, ref_id, mask_id, idw, dist, augment):
        self.refs, self.cams, self.masks = refs, cams, masks
        self.ref_id, self.mask_id, self.idw, self.dist, self.augment = ref_id, mask_id, idw, dist, augment

    def __len__(self):
        return len(self.ref_id)

    def __getitem__(self, i):
        ref = self.refs[self.ref_id[i]]
        cams = self.cams[self.ref_id[i]]
        mask = self.masks[self.mask_id[i]]
        valid = np.isfinite(ref)
        visible, gap = valid & ~mask, valid & mask
        ref0 = np.nan_to_num(ref)
        offset = (ref0[visible] - cams[visible]).mean()
        x = np.stack([np.where(visible, ref0, 0), visible, self.idw[i].astype('float32'),
                      cams + offset, self.dist[i] / 64.0]).astype('float32')
        y = np.stack([ref0, gap]).astype('float32')
        if self.augment:                                   # random rotation / flip
            k = np.random.randint(4)
            x, y = np.rot90(x, k, (1, 2)), np.rot90(y, k, (1, 2))
            if np.random.rand() < 0.5:
                x, y = x[:, :, ::-1], y[:, :, ::-1]
        return torch.from_numpy(x.copy()), torch.from_numpy(y.copy())


def block(cin, cout):
    return nn.Sequential(nn.Conv2d(cin, cout, 3, padding=1), nn.BatchNorm2d(cout), nn.ReLU(inplace=True),
                         nn.Conv2d(cout, cout, 3, padding=1), nn.BatchNorm2d(cout), nn.ReLU(inplace=True))


class UNet(nn.Module):
    def __init__(self, cin=5, base=32):
        super().__init__()
        c = [base, base * 2, base * 4, base * 8]
        self.down = nn.ModuleList([block(cin, c[0]), block(c[0], c[1]), block(c[1], c[2])])
        self.mid = block(c[2], c[3])
        self.up = nn.ModuleList([block(c[3] + c[2], c[2]), block(c[2] + c[1], c[1]), block(c[1] + c[0], c[0])])
        self.head = nn.Conv2d(c[0], 1, 1)

    def forward(self, x):
        skips = []
        for d in self.down:
            x = d(x); skips.append(x); x = F.max_pool2d(x, 2)
        x = self.mid(x)
        for u, s in zip(self.up, reversed(skips)):
            x = u(torch.cat([F.interpolate(x, scale_factor=2, mode='bilinear', align_corners=False), s], 1))
        return self.head(x)[:, 0]


def loss_fn(task, out, x, y, pos_weight, loss='bce'):
    target, gap = y[:, 0], y[:, 1]
    if task == 'fill':
        err = (x[:, 2] + out - target).abs()
        return (err * gap).sum() / gap.sum().clamp(min=1)
    label = (target >= THRESHOLD).float()
    err = F.binary_cross_entropy_with_logits(out, label, pos_weight=pos_weight, reduction='none')
    bce = (err * gap).sum() / gap.sum().clamp(min=1)
    if loss == 'bce':
        return bce
    # Soft Dice on hidden pixels of the whole batch: rewards overlap with the "high" area directly.
    p = torch.sigmoid(out) * gap
    dice = 1 - (2 * (p * label).sum() + 1) / (p.sum() + (label * gap).sum() + 1)
    return bce + dice


def load(device, cases='standard'):
    with np.load(DATA / 'outside.npz') as d:
        patches, masks = d['patch'], d['mask']
    with np.load(CAMS / 'cams_outside_patches.npz') as d:
        cams_out = d['cams']
    if cases in ('heavy', 'anchored'):                     # 04b / 04c: masks stored per sample
        with np.load(UNET / f'train_cases_{cases}.npz') as d:
            hm = np.unpackbits(d['masks'], axis=-1)[..., :64].astype(bool)
            train = Samples(patches, cams_out, hm, d['ref_id'], np.arange(len(hm)), d['idw'], d['dist'], augment=True)
    else:
        with np.load(UNET / 'train_cases.npz') as d:
            train = Samples(patches, cams_out, masks, d['ref_id'], d['mask_id'], d['idw'], d['dist'], augment=True)
    with np.load(UNET / ('val_cases_anchored.npz' if cases == 'anchored' else 'val_cases.npz')) as d:
        n = len(d['ref'])
        val = Samples(d['ref'], d['cams'], masks, np.arange(n), d['mask_id'], d['idw'], d['dist'], augment=False)
    high = np.nanmean(patches >= THRESHOLD)
    pos_weight = torch.tensor(min((1 - high) / high, CONFIG['pos_weight_cap']), device=device)
    return train, val, pos_weight


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--task', choices=['fill', 'segment'], required=True)
    parser.add_argument('--epochs', type=int, default=CONFIG['epochs'])
    parser.add_argument('--pos-weight', type=float, default=None,
                        help='segment only: fixed positive weight (default: class ratio, capped at 10)')
    parser.add_argument('--loss', choices=['bce', 'dice_bce'], default='bce', help='segment only')
    parser.add_argument('--tag', default='', help='suffix for checkpoint/result names, e.g. pw1')
    parser.add_argument('--cases', choices=['standard', 'heavy', 'anchored'], default='standard',
                        help='standard (20-65%% donors), heavy (04b) or anchored (04c: heavy gaps, CAMS-anchored IDW base)')
    args = parser.parse_args()
    name = f'unet_{args.task}' + (f'_{args.tag}' if args.tag else '')
    torch.manual_seed(CONFIG['seed']); np.random.seed(CONFIG['seed'])
    device = 'cuda' if torch.cuda.is_available() else 'mps' if torch.backends.mps.is_available() else 'cpu'
    train, val, pos_weight = load(device, args.cases)
    if args.pos_weight is not None:
        pos_weight = torch.tensor(args.pos_weight, device=device)
    loader = torch.utils.data.DataLoader(train, batch_size=CONFIG['batch'], shuffle=True, num_workers=0, drop_last=True)
    val_loader = torch.utils.data.DataLoader(val, batch_size=128, shuffle=False, num_workers=0)
    model = UNet(base=CONFIG['base']).to(device)
    optimiser = torch.optim.AdamW(model.parameters(), lr=CONFIG['lr'], weight_decay=CONFIG['weight_decay'])
    schedule = torch.optim.lr_scheduler.OneCycleLR(optimiser, CONFIG['lr'], total_steps=args.epochs * len(loader))
    print(f'task={args.task} device={device} params={sum(p.numel() for p in model.parameters()):,} '
          f'train={len(train)} val={len(val)} pos_weight={pos_weight.item():.1f} loss={args.loss} name={name}', flush=True)

    (OUT / 'checkpoints').mkdir(exist_ok=True)
    history, best = [], np.inf
    for epoch in range(1, args.epochs + 1):
        start, model_loss = time.time(), []
        model.train()
        for x, y in loader:
            x, y = x.to(device), y.to(device)
            loss = loss_fn(args.task, model(x), x, y, pos_weight, args.loss)
            optimiser.zero_grad(); loss.backward(); optimiser.step(); schedule.step()
            model_loss.append(loss.item())
        model.eval()
        num = den = 0.0
        with torch.no_grad():
            for x, y in val_loader:
                x, y = x.to(device), y.to(device)
                n = y[:, 1].sum().item()
                num += loss_fn(args.task, model(x), x, y, pos_weight, args.loss).item() * n; den += n
        val_loss = num / den
        history.append(dict(epoch=epoch, train_loss=np.mean(model_loss), val_loss=val_loss, seconds=time.time() - start))
        if val_loss < best:
            best = val_loss
            torch.save(model.state_dict(), OUT / 'checkpoints' / f'{name}.pt')
        print(f'epoch {epoch:2d}  train {np.mean(model_loss):.4f}  val {val_loss:.4f}'
              f'{"  *best" if val_loss == best else ""}  ({time.time() - start:.0f}s)', flush=True)
    (OUT / 'results').mkdir(exist_ok=True)
    pd.DataFrame(history).to_csv(OUT / 'results' / f'{name}_history.csv', index=False)
    (OUT / 'results' / f'{name}_config.json').write_text(json.dumps(
        dict(CONFIG, task=args.task, loss=args.loss, tag=args.tag, cases=args.cases, epochs=args.epochs, device=device, threshold=THRESHOLD,
             pos_weight=round(pos_weight.item(), 3), best_val_loss=round(best, 5)), indent=2))


if __name__ == '__main__':
    main()
