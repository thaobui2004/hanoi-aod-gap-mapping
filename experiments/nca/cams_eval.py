"""Validation-only paired evaluation. Do not count seed replicates as dates."""
from cams_train import OUT, load, SEEDS, MODES, np, predict
import csv


def save(name, rows):
    with (OUT/name).open('w',newline='') as f:
        w=csv.DictWriter(f,fieldnames=rows[0])
        w.writeheader()
        w.writerows(rows)


def summarise(data):
    date=data['dates']
    assert len(date)==999 and len(set(date))==17
    valid=np.isfinite(data['truth'])
    assert valid.sum()==1637373
    y=data['truth'][valid]
    frame=np.nonzero(valid)[0]
    days,labels=np.unique(date,return_inverse=True)
    groups=labels[frame]
    d=data['dist'][valid]
    scores={}
    rows=[]
    for seed in SEEDS:
        predictions={'IDW':data['base'][valid], 'CAMS_IDW':data['anchored'][valid]}
        for mode in MODES:
            predictions[mode]=predict(data,mode,seed)[valid]
        for band,low,high in [('all',0,100),('near',0,4),('middle',4,16),('deep',16,100)]:
            use=(d>=low)&(d<high)
            target=y[use]
            actual=target>=0.462
            ids=groups[use]
            def count(values):
                return np.bincount(ids,weights=values,minlength=len(days))
            n=count(np.ones(len(ids)))
            for mode,values in predictions.items():
                p=values[use]
                def ratio(a,b):
                    return np.divide(a,b,out=np.full_like(a,np.nan),where=b>0)
                metrics={'MAE':ratio(count(abs(p-target)),n)}
                for metric,cut in [('IoU',.462),('IoU452',.452)]:
                    ph=p>=cut
                    metrics[metric]=ratio(count(actual&ph),count(actual|ph))
                for metric,v in metrics.items():
                    scores.setdefault((band,mode,metric),[]).append(v)
                for i,day in enumerate(days):
                    rows.append(dict(seed=seed,band=band,model=mode,date=day,n=int(n[i]),
                                     **{k:v[i] for k,v in metrics.items()}))
        print('Evaluated',seed,flush=True)
    save('daily.csv',rows)
    return {key:np.stack(value) for key,value in scores.items()}


def main():
    scores=summarise(load('val'))
    summary=[]
    pairs=[]
    for (band,model,metric),matrix in scores.items():
        # Report means across seeds on dates with defined scores for every seed.
        means=matrix.mean(0)
        keep=np.isfinite(means)
        summary.append(dict(band=band,model=model,metric=metric,dates=keep.sum(),
                            mean=means[keep].mean(),**{f'seed_{s}':a[keep].mean() for s,a in zip(SEEDS,matrix)}))
        if model not in ('features','anchor'):
            continue
        for control in ['plain','IDW','CAMS_IDW']:
            delta=means-scores[band,control,metric].mean(0)
            delta=delta[np.isfinite(delta)]
            rng=np.random.default_rng(42)
            lo,hi=np.percentile(rng.choice(delta,(10000,len(delta))).mean(1),[2.5,97.5])
            pairs.append(dict(band=band,model=model,control=control,metric=metric,dates=len(delta),
                              difference=delta.mean(),low=lo,high=hi))
    save('summary.csv',summary)
    save('paired.csv',pairs)
    for r in summary:
        if r['band']=='all':
            print(r['model'],r['metric'],r['dates'],round(r['mean'],6))

if __name__=='__main__':
    main()
