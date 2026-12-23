"""Train the wide 120-weight NCA with Adam and save independent epoch checkpoints."""
from nca import ROOT, np, initialise, SCALE, time
from gpu import Backend,verify
import csv

OUT=ROOT/'full_results'
BATCH=64
EPOCHS=20

def read_rows(ids):
    return np.stack([np.load(ROOT/'cache/full'/f'{i//512*512:05}.npy',mmap_mode='r')[i%512].copy() for i in ids])


def train(data,run,gpu):
    path=OUT/run
    path.mkdir(parents=True,exist_ok=True)
    params=initialise(wide=True)
    mean=[np.zeros_like(p) for p in params]
    var=[np.zeros_like(p) for p in params]
    rng=np.random.default_rng(42)
    total=EPOCHS*((len(data)+BATCH-1)//BATCH)
    t=0
    for epoch in range(1,EPOCHS+1):
        order=rng.permutation(len(data))
        file=path/f'epoch{epoch:02}.npz'
        if not file.exists() and (path / 'epoch20.npz').exists():
            raise RuntimeError("Incomplete epoch series. Use a fresh work folder for training.")
        if file.exists():
            with np.load(file) as saved:
                params=[saved['w'],saved['v']]
                mean=[saved['mw'],saved['mv']]
                var=[saved['sw'],saved['sv']]
                t=int(saved['updates'])
            continue
        start=time.perf_counter()
        losses=[]
        for i in range(0,len(data),BATCH):
            idx=order[i:i+BATCH]
            batch=data[idx]
            t+=1
            loss,grads=gpu.grad(batch,params)
            losses.append(loss*SCALE)
            rate=0.001+0.004*(1+np.cos(np.pi*t/total))
            for p,m,s,g in zip(params,mean,var,grads):
                m*=0.9
                m+=0.1*g
                s*=0.999
                s+=0.001*g*g
                p-=rate*(m/(1-0.9**t))/(np.sqrt(s/(1-0.999**t))+1e-8)
        if epoch in [1,20]:
            verify(gpu,read_rows(batch[:5]),params)
        elapsed=time.perf_counter()-start
        temp=path/'saving.npz'
        np.savez(temp,w=params[0],v=params[1],mw=mean[0],mv=mean[1],sw=var[0],sv=var[1],
                 updates=t,examples=len(data),seconds=elapsed,loss=np.mean(losses))
        temp.replace(file)
        print(run,epoch,t,round(float(np.mean(losses)),7),round(elapsed,1),flush=True)
    assert t==total

if __name__=='__main__':
    gpu=Backend(BATCH)
    gpu.upload(ROOT/'cache/full',78477)
    data=np.arange(78477)
    ids=np.array([0,511,512,16019,16020,52333,78476])
    batch=read_rows(ids)
    params=initialise(wide=True)
    loss,grad=gpu.grad(ids,params)
    ref,expected=gpu.grad(batch,params)
    assert abs(loss-ref)<1e-5 and max(np.max(abs(a-b)) for a,b in zip(grad,expected))<1e-5
    print('GPU case selection passed',flush=True)
    verify(gpu,batch,params)
    train(data[:16020],'one',gpu)
    train(data,'four',gpu)
