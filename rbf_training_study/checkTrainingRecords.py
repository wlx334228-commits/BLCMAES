"""Join selected history IDs to saved evaluation records, including refined old elites."""
import csv
import gzip
import json
from pathlib import Path
import sys
import pandas as pd
import numpy as np

root=Path(sys.argv[1]); dest=root/'analysis'; count=[]
for part in ['frozen','full']:
    with gzip.open(dest/(part+'_selected_lower_status.csv.gz'),'wt',encoding='utf-8',newline='') as fd:
        writer=csv.writer(fd);writer.writerow(['SMD','run','source_generation','variant','ids','training_UF','train_LF','train_RF','C4_quality12_RF_fraction'])
        for smd in range(1,9):
            cols=['generation','slot','post_UF','post_LF','post_RF','run_no','variant']
            ind=pd.read_csv(dest/f'individuals_SMD{smd}.csv',usecols=cols)
            ind=ind[ind.variant.str.startswith('C')]
            ext=pd.read_csv(dest/f'external_refinements_SMD{smd}.csv')
            ext['variant']='C'+ext.strategy.astype(str);ext['slot']=9
            ext=ext.rename(columns={'UF':'post_UF','LF':'post_LF','RF':'post_RF'})
            ind=pd.concat([ind,ext[cols]],ignore_index=True)
            lookup={}
            for (run,var),df in ind.groupby(['run_no','variant']):
                lookup[(run,var)]={(g,s):(u,l,r) for g,s,u,l,r in df[['generation','slot','post_UF','post_LF','post_RF']].itertuples(index=False,name=None)}
            checked=0;ext_count=0;qualities=[]
            with (root/part/f'models_SMD{smd}.csv').open() as src:
                for row in csv.DictReader(src):
                    t=int(row['source_generation']);var=row['variant'];run=int(row['run'])
                    ids=list(map(tuple,json.loads(row['ids']))); lut=lookup[(run,'C1' if part=='frozen' else var)]
                    records=[lut[i] for i in ids];ufs,lfs,rfs=zip(*records); ext_count+=sum(i[1]==9 for i in ids)
                    assert np.isclose(max(ufs),float(row['UF_best']),rtol=1e-12,atol=1e-14)
                    assert np.isclose(np.median(ufs),float(row['UF_median']),rtol=1e-12,atol=1e-14)
                    recorded=np.array(json.loads(row['train_LF']),float);mask=np.isfinite(recorded)
                    assert np.allclose(recorded[mask],np.array(lfs)[mask],rtol=1e-12,atol=1e-14)
                    q=None
                    if var=='C4':
                        assert int(row['pool'])<120
                        available=[(gen,s) for gen in range(t-9,t+1) for s in range(1,10) if (gen,s) in lut]
                        assert len(available)==int(row['pool'])
                        target=sorted((lut[i][0] for i in set(available)-set(ids[:16])),reverse=True)[:12]
                        assert np.allclose(ufs[16:28],target,rtol=1e-12,atol=1e-14)
                        q=float(np.mean(rfs[16:28]));qualities.append(q)
                    writer.writerow([smd,run,t,var,row['ids'],json.dumps(ufs),json.dumps(lfs),json.dumps(rfs),q])
                    checked+=1
            count.append([part,smd,checked,ext_count,np.mean(qualities)])
pd.DataFrame(count,columns=['mode','SMD','model_records','external_id_occurrences','C4_priority_RF_state_mean']).to_csv(dest/'training_record_checks.csv',index=False)
