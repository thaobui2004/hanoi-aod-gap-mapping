"""Small, synchronous neural cellular automaton for residual AOD reconstruction."""
import os
os.environ['OPENBLAS_NUM_THREADS'] = '1'
os.environ['MKL_NUM_THREADS'] = '1'
import numpy as np
from pathlib import Path
import time

ROOT = Path(__file__).resolve().parent / 'work'
SCALE = 0.05
STEPS = 8


def lap(x, radius=1):
    # Mean of four neighbours minus centre. Reflect at edges, never wrap.
    y = np.zeros_like(x)
    delta = (x[:,radius:,:] - x[:,:-radius,:]) * 0.25
    y[:,:-radius,:] += delta
    y[:,radius:,:] -= delta
    delta = (x[:,:,radius:] - x[:,:,:-radius]) * 0.25
    y[:,:,:-radius] += delta
    y[:,:,radius:] -= delta
    return y


def initialise(seed=42, wide=False):
    rng = np.random.default_rng(seed)
    return [rng.normal(0,0.45,(14 if wide else 8,8)).astype('f'), rng.normal(0,0.03,(8,1)).astype('f')]


def evolve(base, dist, params, steps=STEPS, train=False, context=None):
    # State is the correction in units of 0.05 AOD. Observations are clamped.
    w, v = params
    active = (dist > 0).astype(base.dtype)
    residual = np.zeros_like(base)
    static = np.stack([lap(base)/SCALE, (base-0.3)*2, np.minimum(dist/8,2),
                       lap(active), lap(dist), np.ones_like(base)],axis=-1)
    wide = len(w) >= 14
    if wide:
        extra = np.stack([lap(base,2)/SCALE,lap(base,4)/SCALE,lap(active,2),lap(active,4)],axis=-1)
        static = np.concatenate([static,extra],axis=-1)
    if context is not None:
        static = np.concatenate([static,context],axis=-1)
    features = np.empty(base.shape+(len(w),), dtype=base.dtype)
    features[...,4 if wide else 2:] = static
    history = []
    for _ in range(steps):
        features[...,0] = residual
        features[...,1] = lap(residual)
        if wide:
            features[...,2] = lap(residual,2)
            features[...,3] = lap(residual,4)
        flat = features.reshape(-1,len(w))
        hidden = np.tanh(flat @ w)
        change = (hidden @ v).reshape(base.shape)
        residual += active * change * 0.25
        if train:
            history.append((flat.copy(),hidden))
    return base + SCALE*residual, history


def loss_grad(base, dist, truth, params, steps=STEPS, context=None):
    pred, history = evolve(base, dist, params, steps, train=True, context=context)
    valid = np.isfinite(truth)
    error = np.where(valid, (pred-truth)/SCALE, 0)
    # Smooth approximation of absolute error for stable derivatives at zero.
    norm = np.sqrt(error**2 + 0.02**2)
    loss = (norm[valid]-0.02).mean()
    grad = (error / norm) / valid.sum().astype(base.dtype)
    w, v = params
    dw, dv = np.zeros_like(w), np.zeros_like(v)
    for features, hidden in reversed(history):
        update_grad = (grad * (dist>0) * 0.25).reshape(-1,1)
        dv += hidden.T @ update_grad
        pre_grad = (update_grad * v.T) * (1-hidden**2)
        dw += features.T @ pre_grad
        # The reflected Laplacian is symmetric, so its adjoint is itself.
        channels = 4 if len(w)>=14 else 2
        inputs_grad = (pre_grad @ w[:channels].T).reshape(base.shape+(channels,))
        grad += inputs_grad[...,0] + lap(inputs_grad[...,1])
        if channels == 4:
            grad += lap(inputs_grad[...,2],2) + lap(inputs_grad[...,3],4)
    return loss, [dw,dv]


def train(wide=False):
    with np.load(ROOT/'cache/train.npz') as data:
        arrays = [data[k] for k in ('base','dist','truth')]
    params = initialise(wide=wide)
    mean = [np.zeros_like(p) for p in params]
    variance = [np.zeros_like(p) for p in params]
    rng = np.random.default_rng(42)
    start = time.perf_counter()
    t = 0
    for epoch in range(4):
        losses = []
        for idx in rng.permutation(len(arrays[0])).reshape(-1,4):
            t += 1
            loss, grads = loss_grad(*(x[idx] for x in arrays), params)
            if not np.isfinite(loss):
                raise ValueError('Nonfinite loss')
            losses.append(loss*SCALE)
            rate = 0.001 + 0.004*(1+np.cos(np.pi*t/(len(arrays[0]))))
            for p, m, s, g in zip(params,mean,variance,grads):
                m *= 0.9
                m += 0.1*g
                s *= 0.999
                s += 0.001*g*g
                p -= rate * (m/(1-0.9**t)) / (np.sqrt(s/(1-0.999**t))+1e-8)
        print(epoch+1, np.mean(losses), round(time.perf_counter()-start,2), flush=True)
    np.savez(ROOT/('wide.npz' if wide else 'weights.npz'), w=params[0], v=params[1])


if __name__ == '__main__':
    import sys
    train(wide="--wide" in sys.argv)
