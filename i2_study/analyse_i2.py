"""Run from the project root after exportI2. One statistical unit is one seed."""
from pathlib import Path
import sys
import numpy as np
import pandas as pd
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'joint_weight_study'))
from analyse import signed,holm,transform,save

root=Path('results_i2')
files=sorted((root/'tables').glob('SMD*_run*/runs.csv'))
assert len(files)==160
keys=['SMD','run','seed']
def read(name):
    frames=[]
    for file in files:
        s,r=map(int,file.parent.name[3:].split('_run'))
        x=pd.read_csv(file.with_name(name+'.csv'))
        if x.empty:continue
        if name!='runs':
            x.insert(0,'seed',(s-1)*20+r)
            x.insert(0,'run',r)
            x.insert(0,'SMD',s)
        frames.append(x)
    x=pd.concat(frames,ignore_index=True)
    save(x,root/(name+'.csv'))
    return x

r=read('runs')
assert len(r)==480 and not r.duplicated(['seed','variant']).any()
assert (r.seed==(r.SMD-1)*20+r.run).all() and (r.TFE==r.UFE+r.LFE).all()
r['joint_success']=r.upper_success*r.lower_success
save(r,root/'runs.csv')
metrics=['upper_error','lower_error','UFE','LFE','TFE','seconds']
by=r.groupby(['SMD','variant'])
summary=by[metrics].median().join((by[metrics].quantile(.75)-by[metrics].quantile(.25)).add_suffix('_IQR'))
summary=summary.join(by[['upper_success','lower_success','joint_success']].sum())
summary=summary.join(by.termination.value_counts().unstack(fill_value=0))
save(summary.reset_index(),root/'summary.csv')
tests=[]
for s,g in r.groupby('SMD'):
    for metric in metrics:
        w=transform(g.pivot(index='seed',columns='variant',values=metric),metric)
        assert len(w)==20 and not w.isna().any().any()
        for ref in ['A0','A1']:
            tests.append([s,metric,ref,*signed(w.I2-w[ref])])
tests=pd.DataFrame(tests,columns=['SMD','metric','ref','pairs','nonzero','paired_median','rank_biserial','p_raw'])
tests['p_holm']=tests.groupby(['ref','metric']).p_raw.transform(holm)
tests['symbol']=np.where(tests.p_holm>.05,'=',np.where(tests.rank_biserial<0,'+','-'))
save(tests,root/'wilcoxon.csv')
save(tests.groupby(['ref','metric','symbol']).size().unstack(fill_value=0).reset_index(),root/'test_counts.csv')
g=read('generations');a=read('archive');l=read('models');p=read('points');nodes=read('nodes');sp=read('splits')
assert len(a)==8*len(g) and len(p)==g.injected.sum() and len(sp)==g.splits.sum()
assert a.groupby(['seed','generation']).label.sum().eq(2).all()
assert (sp.gain>=.03).all() and (sp[['left','right']]>=20).all().all()
assert g.depth.max()<=2 and g.leaves.max()<=4
assert l.loc[l.attempted==1,'samples'].between(20,40).all()
assert g.groupby('seed').leaves.diff().fillna(0).eq(g.splits).all()
assert (g.groupby('seed').chosen_next.shift(1).fillna(0)==g.injected).all()
src=g[(g.generation>=10)&(g.has_next==1)].copy()
active=l.merge(src[keys+['generation']],on=keys+['generation'])
save(active.groupby(['SMD','reason']).size().rename('count').reset_index(),root/'leaf_outcomes.csv')
src['root_only']=src.leaves==1
src['root_prediction']=src.root_only & src.chosen_next.eq(1)
src['multiple_models']=src.attempted.ge(2)
src['multiple_valid']=src.valid.ge(2)
for k in range(3):src['inject'+str(k)]=src.chosen_next.eq(k)
by=src.groupby(keys)
diag=by[['root_only','root_prediction','multiple_models','multiple_valid','inject0','inject1','inject2','chosen_next','attempted']].mean()
diag['opportunities']=by.size()
diag['fit_rate']=by.fitted.sum()/by.attempted.sum()
diag['valid_per_attempt']=by.valid.sum()/by.attempted.sum()
diag['root_share_of_active']=by.root_prediction.sum()/by.chosen_next.apply(lambda x:x.gt(0).sum()).replace(0,np.nan)
diag=diag.join(g.groupby(keys)[['tree_seconds','fit_seconds','splits']].sum())
diag=diag.join(g.groupby(keys)[['depth','leaves']].max())
diag=diag.join(g.groupby(keys).pair_distance.mean())
p['best']=p['rank']==1
p['origin']=np.where(p.id==1,'root','child')
diag=diag.join(p.groupby(keys)[['parent','best','rank','weight']].mean())
save(diag.reset_index(),root/'tree_runs.csv')
save(diag.groupby(level=0).mean().reset_index(),root/'tree_summary.csv')
for field in ['origin','priority']:
    v=p.groupby(keys+[field])[['parent','best','rank','weight']].mean()
    v['points']=p.groupby(keys+[field]).size()
    save(v.reset_index(),root/('by_'+field+'.csv'))
curves=read('convergence')
curves['TFE']=curves.UFE+curves.LFE
save(curves,root/'convergence.csv')
rows=[]
for (s,seed,v),h in curves.groupby(['SMD','seed','variant']):
    for axis in ['UFE','LFE','TFE']:
        used=h[axis].to_numpy()
        assert np.all(np.diff(used)>0)
        grid=np.unique(np.geomspace(10 if axis=='UFE' else 1000,2500 if axis=='UFE' else 150000,160).round())
        grid=grid[(grid>=used[0])&(grid<=used[-1])]
        ix=used.searchsorted(grid,side='right')-1
        rows.extend([s,seed,v,axis,b,u,d] for b,(u,d) in zip(grid,h[['upper_error','lower_error']].to_numpy()[ix]))
z=pd.DataFrame(rows,columns=['SMD','seed','variant','budget','checkpoint','upper_error','lower_error'])
b=z.groupby(['SMD','variant','budget','checkpoint'])
curve=b[['upper_error','lower_error']].median()
curve['observed']=b.size()
save(curve.reset_index(),root/'curve_medians.csv')
print(summary[['UFE','LFE','upper_error','lower_error','joint_success']].to_string())
print(tests.query('symbol!="=" and metric!="seconds"').to_string(index=False))
print(diag.mean().round(5))
print('splits',diag.splits.value_counts(), 'opportunities',len(src),src.chosen_next.value_counts())
print(p.groupby(['origin','priority']).agg({'parent':['size','count','mean'],'rank':'mean','best':'mean'}))
print(active.reason.value_counts())
