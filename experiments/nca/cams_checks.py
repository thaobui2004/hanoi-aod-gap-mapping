from cams_train import load, np, model_inputs, initialise, loss_grad, evolve, ROOT

data=load('val')
x,ctx=model_inputs(data,'features')
d=data['dist']
for name in ('base','anchored'):
    assert np.isfinite(data[name]).all()
seen=d==0
assert np.array_equal(data['anchored'][seen],x[seen])
params=initialise(wide=True)
extra=[np.vstack((params[0],np.zeros((2,8),dtype='f'))),params[1]]
assert np.allclose(evolve(x[:2],d[:2],params)[0],evolve(x[:2],d[:2],extra,context=ctx[:2])[0])
extra[0][-2:]=0.01
params=[p.astype(float) for p in extra]
sl=np.s_[:1,::4,::4]
args=[data[k][sl].astype(float) for k in ('base','dist','truth')]
context=ctx[sl].astype(float)
_,grads=loss_grad(*args,params,context=context)
errors=[]
for p,g in zip(params,grads):
    for index in np.ndindex(p.shape):
        value=p[index]
        p[index]=value+1e-6
        plus=loss_grad(*args,params,context=context)[0]
        p[index]=value-1e-6
        minus=loss_grad(*args,params,context=context)[0]
        p[index]=value
        errors.append(abs((plus-minus)/2e-6-g[index]))
print('Largest gradient error', max(errors))
assert max(errors)<1e-6
data['truth'][:]=100
assert np.array_equal(model_inputs(data,'features')[1],ctx)
print('Checks passed')
