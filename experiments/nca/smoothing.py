"""Exploratory sensitivity to diffusion duration. Do not select a model on these results."""
from nca import ROOT, lap, np
from evaluate import write, compare

with np.load(ROOT/'cache/val.npz') as a:
    base,dist,truth,dates = (a[k] for k in ('base','dist','truth','dates'))
nca = np.load(ROOT/'cache/validation_prediction.npy')
rows = []
for date in sorted(set(dates)):
    i = dates==date
    fixed = base[i].copy()
    active = dist[i]>0
    hidden = np.isfinite(truth[i])
    y = truth[i][hidden]
    def metrics(p):
        high = y>=0.462
        pred = p>=0.462
        union = (pred|high).sum()
        return np.abs(y-p).mean(dtype='float64'),(high&pred).sum()/union if union else np.nan
    mae,iou = metrics(nca[i][hidden])
    for step in range(65):
        if step in (0,1,2,4,8,16,32,64):
            err,overlap = metrics(fixed[hidden])
            rows.append(dict(date=date,steps=step,mae_fixed=err,iou_fixed=overlap,mae_NCA=mae,iou_NCA=iou))
        if step < 64:
            fixed += 0.75*lap(fixed)*active
write('smoothing_daily.csv',rows)
summary=[]
for step in sorted(set(r['steps'] for r in rows)):
    subset=[r for r in rows if r['steps']==step]
    row=dict(steps=step)
    for metric in ('mae','iou'):
        row[metric]=np.nanmean([r[metric+'_fixed'] for r in subset])
        stats=compare(subset,metric,'NCA','fixed')
        for k in ('difference','lo','hi'):
            row[metric+'_'+k]=stats[k]
    print(step,round(row['mae'],6),round(row['iou'],6))
    summary.append(row)
write('smoothing.csv',summary)
