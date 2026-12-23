"""Run validation on the pilot and final checkpoints. No training code or GPU required."""
from nca import ROOT, np, evolve
from evaluate import compare
import csv

OUT=ROOT/'full_results'
RUNS=['pilot','one','four']
BANDS=[('all',0,100),('near',0,4),('middle',4,16),('deep',16,100)]
METRICS=['mae','iou','iou452']

def write(name,rows):
    with (OUT/name).open('w',newline='') as f:
        w=csv.DictWriter(f,fieldnames=rows[0].keys())
        w.writeheader()
        w.writerows(rows)


def load_data():
    with np.load(ROOT/'cache/cams_val.npz') as data:
        return {k:data[k] for k in ['base','anchored','dist','truth','dates']}


def predict(x,d,model):
    y=np.empty_like(x)
    for i in range(0,len(x),8):
        y[i:i+8]=evolve(x[i:i+8],d[i:i+8],model)[0]
    assert np.isfinite(y).all() and np.array_equal(y[d==0],x[d==0])
    return y


def score(values,day_ids,truth):
    def counts(x):
        return np.bincount(day_ids,weights=x,minlength=17)
    def ratio(a,b):
        return np.divide(a,b,where=b>0,out=np.full(17,np.nan))
    high=truth>=0.462
    result={'mae':ratio(counts(abs(values-truth)),counts(np.ones_like(values)))}
    for metric,threshold in [('iou',0.462),('iou452',0.452)]:
        pred=values>=threshold
        result[metric]=ratio(counts(pred&high),counts(pred|high))
    return result


def main():
    data=load_data()
    d=data['dist']
    visible=d==0
    assert np.array_equal(data['base'][visible],data['anchored'][visible])
    mask=np.isfinite(data['truth'])
    assert len(mask)==999 and mask.sum()==1637373 and not (mask&visible).any()
    dates,ids=np.unique(data['dates'],return_inverse=True)
    assert len(dates)==17 and dates[-1]<'2024-03-01'
    day_ids=ids[np.nonzero(mask)[0]]
    truth=data['truth'][mask]
    distance=d[mask]
    preds={'IDW':data['base'][mask],'CAMS_IDW':data['anchored'][mask]}
    for name in RUNS:
        path=ROOT/'wide.npz' if name=='pilot' else OUT/name/'epoch20.npz'
        with np.load(path) as a:
            model=a['w'],a['v']
        for source,suffix in [('base',''),('anchored','_CAMS')]:
            preds[name+suffix]=predict(data[source],d,model)[mask]
        print('Validated',name,flush=True)
    summary,daily,paired=[],[],[]
    comparisons=[('four','one'),('four_CAMS','one_CAMS'),('four','pilot'),('four_CAMS','pilot_CAMS'),
                 ('four','IDW'),('four_CAMS','CAMS_IDW'),('one_CAMS','CAMS_IDW')]
    comparisons.extend((k+'_CAMS',k) for k in RUNS)
    for band,lo,hi in BANDS:
        use=(distance>=lo)&(distance<hi)
        group=day_ids[use]
        n=np.bincount(group,minlength=17)
        rows=[dict(band=band,date=day,pixels=n[i]) for i,day in enumerate(dates)]
        for name,pred in preds.items():
            metrics=score(pred[use],group,truth[use])
            row=dict(band=band,model=name,pixels=n.sum())
            for key,values in metrics.items():
                row[key]=np.nanmean(values)
                row[key+'_dates']=np.isfinite(values).sum()
                for i,v in enumerate(values):
                    rows[i][key+'_'+name]=v
            summary.append(row)
        for x,y in comparisons:
            for metric in METRICS:
                paired.append(dict(band=band,**compare(rows,metric,x,y)))
        daily.extend(rows)
    write('daily.csv',daily)
    write('summary.csv',summary)
    write('paired.csv',paired)
    for r in summary:
        if r['band']=='all':
            print(r['model'],*[round(r[m],6) for m in METRICS])


if __name__=='__main__':
    main()
