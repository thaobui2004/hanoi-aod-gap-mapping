"""Validation only. Pool hidden pixels by date before averaging."""
from nca import ROOT, STEPS, np, lap, evolve
import csv
import time


def write(name, rows):
    with (ROOT/name).open('w',newline='') as f:
        writer = csv.DictWriter(f,fieldnames=rows[0].keys())
        writer.writeheader()
        writer.writerows(rows)


def compare(rows, metric, method, other):
    diff = np.array([r[metric+'_'+method]-r[metric+'_'+other] for r in rows])
    diff = diff[np.isfinite(diff)]
    rng = np.random.default_rng(42)
    samples = rng.choice(diff,(10000,len(diff))).mean(1)
    lo,hi = np.percentile(samples,[2.5,97.5])
    return dict(metric=metric,method=method,against=other,dates=len(diff),
                difference=diff.mean(),lo=lo,hi=hi)


def main():
    with np.load(ROOT/'cache/val.npz') as a:
        base,dist,truth,dates = (a[k] for k in ('base','dist','truth','dates'))
    with np.load(ROOT/'weights.npz') as a:
        params = a['w'],a['v']
    assert len(base)==999 and len(set(dates))==17 and np.isfinite(truth).sum()==1637373
    fixed = base.copy()
    for _ in range(STEPS):
        fixed += 0.75*lap(fixed)*(dist>0)
    start = time.perf_counter()
    nca = np.concatenate([evolve(base[i:i+8], dist[i:i+8],params)[0] for i in range(0,len(base),8)])
    print('NCA update seconds',time.perf_counter()-start)
    assert np.isfinite(nca).all() and np.array_equal(base[dist==0],nca[dist==0])
    methods = dict(IDW=base, smooth=fixed, NCA=nca)
    if (ROOT/'wide.npz').exists():
        with np.load(ROOT/'wide.npz') as a:
            params = a['w'],a['v']
        wide = np.concatenate([evolve(base[i:i+8],dist[i:i+8],params)[0] for i in range(0,len(base),8)])
        assert np.isfinite(wide).all() and np.array_equal(wide[dist==0],base[dist==0])
        multi = base.copy()
        for _ in range(STEPS):
            multi += 0.25*(lap(multi)+lap(multi,2)+lap(multi,4))*(dist>0)
        methods.update(multi=multi, wide=wide)
        np.save(ROOT/'cache/wide_prediction.npy',wide)
    daily,summary,paired = [],[],[]
    for label,lo,hi in [('all',0,100),('near',0,4),('middle',4,16),('deep',16,100)]:
        rows = []
        for date in sorted(set(dates)):
            idx = dates==date
            gap = np.isfinite(truth[idx]) & (dist[idx]>=lo) & (dist[idx]<hi)
            y = truth[idx][gap]
            if not len(y):
                continue
            row = dict(stratum=label,date=date,n=len(y))
            high = y>=0.462
            for method, result in methods.items():
                pred = result[idx][gap]
                row['mae_'+method] = np.abs(pred-y).mean(dtype='float64')
                for metric, threshold in [('iou',0.462),('iou452',0.452)]:
                    ph = pred>=threshold
                    union = (high|ph).sum()
                    row[metric+'_'+method] = (high&ph).sum()/union if union else np.nan
            rows.append(row)
        daily.extend(rows)
        for method in methods:
            stats = dict(stratum=label,method=method,pixels=sum(r['n'] for r in rows))
            for metric in ('mae','iou','iou452'):
                scores = np.array([r[metric+'_'+method] for r in rows])
                stats[metric] = np.nanmean(scores)
                stats[metric+'_dates'] = np.isfinite(scores).sum()
                if method in ('IDW','smooth'):
                    paired.append(dict(stratum=label,**compare(rows,metric,'NCA',method)))
                if 'wide' in methods and method!='wide':
                    paired.append(dict(stratum=label,**compare(rows,metric,'wide',method)))
            summary.append(stats)
            print(label,method,*(round(stats[k],6) for k in ('mae','iou','iou452')))
    write('daily.csv',daily)
    write('summary.csv',summary)
    write('paired.csv',paired)
    np.save(ROOT/'cache/validation_prediction.npy',nca)


if __name__=='__main__':
    main()
