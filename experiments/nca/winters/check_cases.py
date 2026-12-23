"""Reproduce the original donor draws first, then extend with the same training pool."""
import csv
import json
from collections import Counter
import numpy as np
from prepare import ROOT, OUT, BASE

def main():
    config = json.loads((ROOT/'02_core_study/frozen_config.json').read_text())
    threshold = config['threshold']
    with (OUT/'frames.csv').open() as f:
        frames = list(csv.DictReader(f))
    dates = np.array([r['utc'][:10] for r in frames])
    with np.load(OUT/'patches.npz') as data:
        patches, index = data['patch'], data['patch_index']
    with np.load(BASE/'outside.npz') as original:
        masks = original['mask']
        md = dates[original['mask_index'][:,0]]
        n = len(original['patch_index'])
        np.testing.assert_array_equal(original['patch_index'], index[:n])
        np.testing.assert_array_equal(original['patch'], patches[:n])
    with np.load(ROOT/'01_preliminary_analysis/splits/preliminary_splits.npz') as split:
        pool = split['train_donor_masks']
        for key in ('val_donor_masks','test_donor_masks'):
            if set(md[pool]) & set(md[split[key]]):
                raise ValueError('Overlapping donor dates')
    rng = np.random.default_rng(42)
    rows = []
    for i,(patch,(frame,r,c)) in enumerate(zip(patches,index)):
        day = dates[frame]
        if day >= '2024-03-01':
            raise ValueError('Unexpected training date')
        year = int(day[:4]) - int(day[5:7]!='12')
        winter = f'{year}-{str(year+1)[-2:]}'
        eligible = pool[md[pool]!=day]
        valid = np.isfinite(patch)
        for m in rng.choice(eligible,3,replace=False):
            hidden = valid & masks[m]
            if hidden.sum()<50 or (valid & ~masks[m]).sum()<20:
                continue
            high = np.count_nonzero(hidden & (patch>=threshold))
            rows.append((winter,day,frame,i,m,int(hidden.sum()),high))
    with (OUT/'training_cases.csv').open('w',newline='') as f:
        writer=csv.writer(f)
        writer.writerow(['winter','date','frame','patch_id','mask_id','hidden','high'])
        writer.writerows(rows)
    with (OUT/'summary.csv').open('w',newline='') as f:
        writer=csv.writer(f)
        writer.writerow(['winter','dates','frames','patches','cases','hidden','high','high_pct','top5_high_pct','high_dates','cases_with_high'])
        for label in ['2023-24','2020-21','2021-22','2022-23','combined']:
            group=[r for r in rows if label=='combined' or r[0]==label]
            by_day=Counter()
            for r in group:
                by_day[r[1]]+=r[-1]
            high=sum(by_day.values())
            total=sum(r[-2] for r in group)
            top=sum(v for _,v in by_day.most_common(5))
            if label=='2023-24' and (len(group),total,high)!=(16020,27698383,1440041):
                raise ValueError('Baseline does not reproduce')
            writer.writerow([label,len(by_day),len(set(r[2] for r in group)),len(set(r[3] for r in group)),
                             len(group),total,high,round(100*high/total,3),round(100*top/high,3),
                             sum(v>0 for v in by_day.values()),sum(r[-1]>0 for r in group)])
    print((OUT/'summary.csv').read_text())

if __name__=='__main__':
    main()
