"""Score saved checkpoints on the development cases. Final reporting uses full_eval.py."""
from full_eval import np,write,OUT,score,load_data,predict
from gpu import Backend
import sys

def curves(run):
    gpu=Backend(64)
    data=load_data()
    mask=np.isfinite(data['truth'])
    labels=np.unique(data['dates'],return_inverse=True)[1][np.nonzero(mask)[0]]
    y=data['truth'][mask]
    inputs={k:np.stack([data[k],data['dist'],data['truth']],axis=1) for k in ('base','anchored')}
    rows=[]
    elapsed=0.
    for epoch in range(1,21):
        with np.load(OUT/run/f'epoch{epoch:02}.npz') as a:
            model=a['w'],a['v']
            elapsed+=float(a['seconds'])
            row=dict(epoch=epoch,updates=int(a['updates']),training_loss=float(a['loss']),elapsed=elapsed)
        for label,arr in inputs.items():
            forecast=np.concatenate([gpu.predict(arr[i:i+64],model) for i in range(0,len(arr),64)])
            if epoch in (1,20):
                ref=predict(arr[:8,0],arr[:8,1],model)
                print(run,epoch,label,'CPU vs GPU max difference',abs(ref-forecast[:8]).max())
                np.testing.assert_allclose(ref,forecast[:8],atol=0.00001,rtol=0)
            for name,values in score(forecast[mask],labels,y).items():
                row[label+'_'+name]=np.nanmean(values)
        rows.append(row)
    write(run+'_curve.csv',rows)
    print(rows[-1])

if __name__=='__main__':
    curves(sys.argv[1])
