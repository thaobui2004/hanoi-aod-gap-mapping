"""Apply the previous four-winter weights unchanged. Only the initial map changes."""
from cams_train import np, load, evolve, OUT, ROOT
from cams_eval import save
from evaluate import compare

data=load('val')
with np.load(ROOT/'wide.npz') as model:
    params=model['w'],model['v']
predictions={}
for name in ['base','anchored']:
    x=data[name]
    d=data['dist']
    result=np.concatenate([evolve(x[i:i+8],d[i:i+8],params)[0] for i in range(0,len(d),8)])
    assert np.isfinite(result).all() and np.array_equal(result[d==0],x[d==0])
    predictions[name]=result

rows=[]
for day in sorted(set(data['dates'])):
    idx=(data['dates']==day)[:,None,None] & np.isfinite(data['truth'])
    ref=data['truth'][idx]
    row=dict(date=day)
    for key,pred in predictions.items():
        p=pred[idx]
        row['mae_'+key]=abs(ref-p).mean(dtype='float64')
        for metric,cutoff in [('iou',.462),('iou452',.452)]:
            high=ref>=.462
            ph=p>=cutoff
            count=(high|ph).sum()
            row[metric+'_'+key]=(high&ph).sum()/count if count else np.nan
    rows.append(row)
save('transfer_daily.csv',rows)
stats=[]
for metric in ['mae','iou','iou452']:
    means={name:np.nanmean([r[metric+'_'+name] for r in rows]) for name in predictions}
    stats.append(dict(**means,**compare(rows,metric,'anchored','base')))
    print(metric,means)
save('transfer.csv',stats)
