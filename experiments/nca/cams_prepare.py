"""Map the released development forecast to the pilot patches only."""
import csv
import hashlib
import zlib
import numpy as np
from scipy.spatial import cKDTree
from scipy.interpolate import RegularGridInterpolator
from prepare import DATA, REPO, CACHE

def read_forecast(path):
    try:
        import h5py
    except ImportError:
        # Fallback only for the exact release file. Its one AOD dataset chunk
        # uses deflate and HDF5 byte shuffling. Offsets are file specific.
        raw = path.read_bytes()
        if hashlib.sha256(raw).hexdigest() != 'a2e79beb5221b493828c9780f839b63b7de93b8ca7198d55d9a960077549a4b2':
            raise ValueError('Install h5py to read a different file')
        runs = np.frombuffer(raw,'<i8',91,0x17a4)
        leads = np.frombuffer(raw,'<f8',9,0x175c)
        lat = np.frombuffer(raw,'<f8',28,0x1a7c)
        lon = np.frombuffer(raw,'<f8',54,0x1b5c)
        unzipped = zlib.decompress(raw[0x8b21:])
        values = np.frombuffer(unzipped,'u1').reshape(4,-1).T.copy().view('<f4').reshape(9,91,28,54)
    else:
        with h5py.File(path) as f:
            runs, leads, lat, lon, values = [f[k][:] for k in
                ('forecast_reference_time','forecast_period','latitude','longitude','aod550')]
    assert values.shape == (9,91,28,54) and np.array_equal(leads,np.arange(13,22))
    return runs.astype('datetime64[s]'), leads, lat, lon, values


def grid(r,c):
    tile = 1111950.5197665
    radius = 6371007.181
    lat = (3*tile-(r+0.5)*(tile/1200))/radius
    lon = (9*tile+(c+0.5)*(tile/1200))/(radius*np.cos(lat))
    return np.stack([np.degrees(lat),np.degrees(lon)],axis=-1)


def rows(path):
    with path.open() as f:
        return list(csv.DictReader(f))


def anchor(base, d, cams):
    # Interpolate visible retrieval minus forecast, then add the forecast.
    seen = d==0
    distances, ix = cKDTree(np.argwhere(seen)).query(np.argwhere(~seen), k=8)
    w = 1/distances**2
    residual = base[seen] - cams[seen]
    result = base.copy()
    result[~seen] = (cams[~seen]+(w*residual[ix]).sum(1)/w.sum(1)).astype('float16')
    return result


def main(include_training=True):
    runs, leads, lat, lon, values = read_forecast(DATA/'CAMS/cams_aod550_2023-24.nc')
    frames = rows(DATA/'Hanoi_AOD/frames.csv')
    fields = {}
    for f,frame in enumerate(frames):
        if frame['utc'][:10] >= '2024-03-01':
            continue
        utc = np.datetime64(frame['utc'].rstrip('Z'))
        run = utc.astype('datetime64[D]') - np.timedelta64(12,'h')
        j, = np.flatnonzero(runs==run)
        hours = (utc-run)/np.timedelta64(1,'h')
        i = int(np.clip(np.searchsorted(leads,hours)-1,0,len(leads)-2))
        alpha = np.clip(hours-leads[i],0,1)
        field = (1-alpha)*values[i,j]+alpha*values[i+1,j]
        fields[f] = RegularGridInterpolator((lat,lon),field,bounds_error=True)

    box = grid(*np.indices((200,200)) + np.array([977,953])[:,None,None])
    forecast = np.stack([fields[f](box).astype('f') for f in range(len(fields))])
    with np.load(DATA/'Hanoi_AOD/hanoi.npz') as a:
        observed = a['aod'][:len(fields)]
    good = np.isfinite(observed)
    x,y=forecast[good],observed[good]
    check = [x.mean(),np.abs(x-y).mean(),np.corrcoef(x,y)[0,1]]
    print('CAMS mean, MAE, r',check,flush=True)
    assert good.sum()==637279 and np.allclose(check,[.3442,.1062,.6973],atol=.000051)
    splits = []
    if include_training:
        with np.load(DATA/'Hanoi_AOD/outside.npz') as a:
            locations = a['patch_index']
            patches = a['patch']
        rr,cc = np.indices((64,64))
        selection = rows(CACHE/'selection.csv')
        train = [i for i,r in enumerate(selection) if r['winter']=='2023-24']
        splits.append(('train', train))
    val = [r for r in rows(REPO/'01_preliminary_analysis/results/cases.csv') if r['split']=='val']
    splits.append(('val', list(range(len(val)))))
    for split, indices in splits:
        with np.load(CACHE/(split+'.npz')) as a:
            base, dist, truth, dates = [a[k][indices] for k in ('base','dist','truth','dates')]
        cams = []
        for k,idx in enumerate(indices):
            if split=='train':
                s=selection[idx]
                pid=int(s['patch_id'])
                f,r,c=locations[pid]
                assert int(s['frame'])==f
                patch=patches[pid]
                mapped=fields[f](grid(rr+r,cc+c))
            else:
                f,r,c=[int(val[idx][key]) for key in ('frame','row','col')]
                mapped=forecast[f,r:r+64,c:c+64]
                patch=observed[f,r:r+64,c:c+64]
            assert frames[f]['utc'][:10]==dates[k]
            valid=dist[k]==0
            assert np.array_equal(base[k][valid],patch[valid])
            cams.append(mapped)
        cams=np.asarray(cams,dtype='f')
        assert np.isfinite(cams).all()
        anchored=np.stack([anchor(b,d,c) for b,d,c in zip(base,dist,cams)])
        np.savez(CACHE/('cams_'+split+'.npz'),base=base,dist=dist,truth=truth,dates=dates,cams=cams,anchored=anchored)
        print(split,len(base),len(set(dates)),np.isfinite(truth).sum(),flush=True)

if __name__=='__main__':
    main()
