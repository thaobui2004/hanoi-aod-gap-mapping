"""Cache IDW inputs in case list order. A completed block is safe to resume."""
import os
os.environ['OPENBLAS_NUM_THREADS']='1'
from prepare import CACHE, EXTRA, DATA, REPO, inputs, np, csv
from concurrent.futures import ThreadPoolExecutor

def main():
    with open(EXTRA/'training_cases.csv') as f:
        cases=list(csv.DictReader(f))
    with np.load(EXTRA/'patches.npz') as a:
        patches=a['patch']
        frames=a['patch_index'][:,0]
    with np.load(DATA/'Hanoi_AOD/outside.npz') as a:
        masks=a['mask']
    with np.load(REPO/'01_preliminary_analysis/splits/preliminary_splits.npz') as a:
        pool=set(a['train_donor_masks'])
    assert len(cases)==78477 and len(patches)==26159
    for i,c in enumerate(cases):
        assert (c['winter']=='2023-24')==(i<16020)
        assert c['date']<'2024-03-01' and int(c['mask_id']) in pool
        assert int(c['patch_id'])==i//3 and int(c['frame'])==frames[i//3]
    folder=CACHE/'full'
    folder.mkdir(parents=True, exist_ok=True)
    def block(start):
        path=folder/f'{start:05}.npy'
        if path.exists(): return
        rows=cases[start:start+512]
        arr=np.empty((len(rows),3,64,64),dtype='f')
        for i,r in enumerate(rows):
            ref=patches[int(r['patch_id'])]
            mask=masks[int(r['mask_id'])]
            base,d=inputs(ref,mask)
            gap=mask & np.isfinite(ref)
            assert gap.sum()==int(r['hidden'])
            arr[i]=base,d,np.where(gap,ref,np.nan)
        temp=path.with_suffix('.tmp.npy')
        np.save(temp,arr)
        temp.replace(path)
    with ThreadPoolExecutor(5) as pool_exec:
        for j,_ in enumerate(pool_exec.map(block,range(0,len(cases),512))):
            if j%10==0: print(j+1,'blocks',flush=True)
    print('Ready',len(cases))
if __name__=='__main__':main()
