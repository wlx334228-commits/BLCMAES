"""Compare retained point locations and held-out rankings on paired frozen states."""
import json
import sys
from pathlib import Path
from itertools import combinations
import numpy as np
import pandas as pd
base=Path(sys.argv[1]); out=base/'analysis'
points=pd.read_csv(out/'frozen_retained_points.csv').sort_values('rank')
coords={a:g[['z1','z2']].to_numpy() for a,g in points.groupby(['SMD','run_no','source_generation','strategy'])}
models=pd.concat([pd.read_csv(base/'frozen'/f'models_SMD{i}.csv',usecols=['SMD','run','source_generation','variant','stage','validation_slots','validation_true_F','validation_predicted_F','retained']) for i in range(1,9)])
pairs=pd.concat([pd.read_csv(base/'frozen'/f'pairs_SMD{i}.csv',usecols=['SMD','run','source_generation','strategy1','strategy2','p1_distance','overlap_fraction']) for i in range(1,9)]).set_index(['SMD','run','source_generation','strategy1','strategy2'])
def winner(yp,yt):
    if len(yt)<2 or not np.isfinite(yt).all() or not np.isfinite(yp).all() or np.ptp(yt)==0: return np.nan
    picks=np.flatnonzero(yp <= np.min(yp)+np.ptp(yp)*1e-10)
    if len(picks)!=1: return np.nan
    return int(yt[picks[0]]<=min(yt)+np.ptp(yt)*1e-10)
data=[]
for key,g in models.groupby(['SMD','run','source_generation']):
    assert len(g)==4 and g.validation_true_F.nunique(dropna=False)==g.validation_slots.nunique(dropna=False)==1
    true=np.atleast_1d(json.loads(g.validation_true_F.iat[0])).astype(float)
    z={};correct={};stage=g.stage.iat[0]
    for m in g.itertuples(index=False):
        k=int(m.variant[-1]);z[k]=coords.get((*key,k),np.empty((0,2)))
        assert len(z[k])==m.retained
        correct[k]=winner(np.atleast_1d(json.loads(m.validation_predicted_F)).astype(float),true)
    for a,b in combinations(range(1,5),2):
        res=dict(SMD=key[0],run=key[1],generation=key[2],stage=stage,first=a,second=b,both_valid=bool(len(z[a]) and len(z[b])))
        saved=pairs.loc[(*key,a,b)]
        res['sample_overlap']=saved.overlap_fraction
        if res['both_valid']:
            d=np.linalg.norm(z[a][:,None,:]-z[b][None,:,:],axis=2)
            assert np.isclose(d[0,0],saved.p1_distance,atol=1e-10)
            res['p1_dist']=d[0,0]
            for val,suf in [(0.01,'01'),(.10,'10')]:
                res['p1_over_'+suf]=d[0,0]>val
                res['second_p1_new_'+suf]=min(d[:,0])>val
                res['second_any_new_'+suf]=max(d.min(axis=0))>val
            if np.isfinite(correct[a]) and np.isfinite(correct[b]):
                res.update(first_correct=correct[a],second_correct=correct[b],only_first=correct[a]*(1-correct[b]),only_second=correct[b]*(1-correct[a]),either_correct=max(correct[a],correct[b]))
        data.append(res)
states=pd.DataFrame(data)
cols=states.columns[6:];states[cols]=states[cols].astype(float)
assert len(states)==6313*6
runs=states.groupby(['SMD','run','first','second'])[list(cols)].mean().reset_index()
res=runs.groupby(['first','second'])[list(cols)].mean().reset_index()
cnt=states.groupby(['first','second']).agg(states=('generation','size'),paired=('p1_dist','count'),validation_pairs=('either_correct','count')).reset_index()
res=res.merge(cnt)
res.to_csv(out/'冻结状态预测点互补性.csv',index=False,float_format='%.8g')
by=runs.groupby(['SMD','first','second'])[list(cols)].mean().reset_index()
by.to_csv(out/'冻结状态预测点互补性_逐题.csv',index=False,float_format='%.8g')
print(res.round(4).to_string(index=False))
print(by[(by['first']==1)&(by['second']==2)][['SMD','p1_dist','p1_over_01','second_p1_new_10','only_first','only_second']].round(3).to_string(index=False))
