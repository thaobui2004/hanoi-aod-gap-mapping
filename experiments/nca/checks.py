from nca import np, initialise, loss_grad, evolve, lap, ROOT
from prepare import inputs

rng = np.random.default_rng(7)
ref = rng.random((8,8)).astype('f')
mask = np.zeros_like(ref,dtype=bool)
mask[2:6,2:6] = True
x,d = inputs(ref,mask)
ref[mask] += 100
other, dist = inputs(ref,mask)
assert np.array_equal(x,other) and np.array_equal(d,dist)
base = x[None].astype(float)
dist = dist[None].astype(float)
for wide in (False, True):
    params = [p.astype(float) for p in initialise(wide=wide)]
    target = np.where(dist>0,base+0.03,np.nan)
    loss,grads = loss_grad(base,dist,target,params)
    errors = []
    for p,g in zip(params,grads):
        for index in np.ndindex(p.shape):
            original = p[index]
            p[index] = original+1e-6
            plus = loss_grad(base,dist,target,params)[0]
            p[index] = original-1e-6
            minus = loss_grad(base,dist,target,params)[0]
            p[index] = original
            errors.append(abs((plus-minus)/2e-6-g[index]))
    print('Max gradient error',max(errors))
    assert max(errors)<1e-6
    assert np.array_equal(evolve(base,dist,params,0)[0],base)
    print('Masking, gradient and zero-step checks passed')
