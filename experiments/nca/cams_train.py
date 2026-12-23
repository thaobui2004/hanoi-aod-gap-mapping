"""Run paired 2023-24 trials with no forecast, extra features or a forecast anchor."""
from nca import ROOT, np, initialise, loss_grad, evolve, SCALE
from concurrent.futures import ProcessPoolExecutor
from itertools import product
import time

OUT=ROOT/'cams_results'
SEEDS=(42,43,44)
MODES=('plain','features','anchor')


def load(split):
    with np.load(ROOT/'cache'/('cams_'+split+'.npz')) as src:
        return {k:src[k] for k in src.files}


def model_inputs(data,mode):
    base,dist=data['base'],data['dist']
    if mode=='anchor':
        return data['anchored'],None
    if mode=='plain':
        return base,None
    # Channel 1: patch bias adjustment from visible pixels only.
    # Channel 2: forecast contribution to local residual interpolation.
    seen=dist==0
    offset=np.mean(base-data['cams'],where=seen,axis=(1,2),keepdims=True)
    context=np.stack([(data['cams']+offset-base)/0.2,
                      (data['anchored']-base)/SCALE],axis=-1)
    return base,context


def fit(job):
    seed,mode=job
    data=load('train')
    base,context=model_inputs(data,mode)
    params=initialise(seed,wide=True)
    if context is not None:
        # Zero new weights so the first forward pass equals the plain model.
        params[0]=np.vstack([params[0],np.zeros((2,8),dtype='f')])
    rng=np.random.default_rng(seed)
    first=[np.zeros_like(p) for p in params]
    second=[np.zeros_like(p) for p in params]
    t=0
    start=time.perf_counter()
    for epoch in range(4):
        for idx in rng.permutation(len(base)).reshape(-1,4):
            t+=1
            ctx=None if context is None else context[idx]
            loss,grads=loss_grad(base[idx],data['dist'][idx],data['truth'][idx],params,context=ctx)
            assert np.isfinite(loss)
            rate=0.001+0.004*(1+np.cos(np.pi*t/len(base)))
            for p,m,s,g in zip(params,first,second,grads):
                m*=0.9
                m+=0.1*g
                s*=0.999
                s+=0.001*g*g
                p-=rate*(m/(1-0.9**t))/(np.sqrt(s/(1-0.999**t))+1e-8)
    np.savez(OUT/f'{mode}_{seed}.npz',w=params[0],v=params[1])
    print(mode,seed,t,'updates',round(time.perf_counter()-start,1),'seconds',flush=True)


def predict(data,mode,seed):
    base,context=model_inputs(data,mode)
    with np.load(OUT/f'{mode}_{seed}.npz') as src:
        params=src['w'],src['v']
    result=np.empty_like(base)
    for start in range(0,len(base),8):
        idx=slice(start,start+8)
        ctx=None if context is None else context[idx]
        result[idx]=evolve(base[idx],data['dist'][idx],params,context=ctx)[0]
    visible=data['dist']==0
    assert np.isfinite(result).all() and np.array_equal(result[visible],data['base'][visible])
    return result


if __name__=='__main__':
    OUT.mkdir(exist_ok=True)
    with ProcessPoolExecutor(max_workers=3) as pool:
        list(pool.map(fit,product(SEEDS,MODES)))
