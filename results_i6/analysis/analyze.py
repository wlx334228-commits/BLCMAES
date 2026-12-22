import pandas as pd, numpy as np,sys
from pathlib import Path
from zipfile import ZipFile,ZIP_DEFLATED
out=Path(__file__).resolve().parent
root=out.parents[1]
sys.path.insert(0,str(root/'joint_weight_study'))
from analyse import signed,holm,transform,METRICS as M
def read(name):
 files=sorted(out.parent.glob('D*_I6_'+name+'.csv'))
 assert len(files)==480
 return pd.concat([pd.read_csv(f) for f in files],ignore_index=True)
def save(x,name):
 x.to_csv(out/(name+'.csv'),index=False,encoding='utf-8-sig',float_format='%.15g')
i=read('run');g=read('generations');p=read('points')
k=['dimension','SMD','run','seed'];v=['dimension','SMD','variant']
i=i.sort_values(k)
group=g.groupby(k)
assert len(i)==480 and group.ngroups==480 and (group.cumcount()+1==g.generation).all()
for c in ['injected','cross_leaf_injected','parents']:
 np.testing.assert_array_equal(group[c].sum(),i[c])
for c in M[:4]:
 np.testing.assert_allclose(group[c].last(),i[c],rtol=1e-10)
assert len(p)==i.injected.sum() and p.cross_leaf.sum()==i.cross_leaf_injected.sum()
assert (p.cross_leaf==(p.source_leaf!=p.destination_leaf)).all()
assert (group.retained.shift(fill_value=0)==g.injected).all()
old=root/'results_i2'
r=pd.concat([pd.read_csv(old/'runs.csv').assign(dimension=5).rename(columns={'seconds':'runtime_seconds'}),pd.read_csv(old/'high_dim/runs.csv'),i],ignore_index=True)[k+['variant']+M+['termination']]
assert len(r)==1920 and not r.duplicated(['dimension','variant','seed']).any() and (r.seed==20*(r.SMD-1)+r.run).all()
assert (r.TFE==r.UFE+r.LFE).all() and np.isfinite(r[M]).all().all()
r['upper_ok']=r.upper_error<1e-6;r['lower_ok']=r.lower_error<1e-6
r['joint']=r.upper_ok&r.lower_ok
save(r.sort_values(v+['run']),'runs')
b=r.groupby(v)
assert b.ngroups==96 and b.size().eq(20).all()
s=b[M].median().join((b[M].quantile(.75)-b[M].quantile(.25)).add_suffix('_IQR')).join(b[['upper_ok','lower_ok','joint']].sum()).join(b.termination.value_counts().unstack(fill_value=0)).reset_index()
save(s,'summary')
t=[]
for (d,sm),q in r.groupby(v[:2]):
 for m in M:
  w=transform(q.pivot(index='seed',columns='variant',values=m),m)
  for ref in ['A0','A1','I2']:
   t.append([d,sm,m,ref,*signed(w.I6-w[ref])])
t=pd.DataFrame(t,columns=['dimension','SMD','metric','ref','n','nonzero','median_delta','rank_biserial','p'])
t['holm']=t.groupby(['dimension','metric','ref']).p.transform(holm)
t['result']=np.where(t.holm>.05,'=',np.where(t.rank_biserial<0,'+','-'))
save(t,'wilcoxon')
g['root_points']=g.retained*(g.leaves==1)
g['two']=g.injected==2;g['multi_fit']=g.attempts>=2;g['eligible']=g.generation>10
g['active']=g.injected>0
i=i.merge(group[['root_points','two','multi_fit','eligible','active','attempts','splits']].sum().reset_index(),on=k)
i['unsplit']=i.splits==0;i['zero']=i.injected==0;i['rate']=i.active/i.eligible
dg=i.groupby(k[:2])
di=dg[['unsplit','zero','active','eligible','injected','root_points','multi_fit','two','attempts','cross_leaf_injected','parents']].sum().join(dg.rate.mean()).reset_index()
save(di,'tree');save(i,'tree_runs')
p['best']=p['rank']==1
pe=p.groupby(['dimension','cross_leaf']).agg(n=('rank','size'),competed=('parent','count'),selected=('parent','sum'),best=('best','sum'))
save(pe.reset_index(),'points_summary')
print(pe)
print(di.groupby('dimension').sum().T)
print(s.groupby(['dimension','variant'])[['upper_ok','lower_ok','joint','flat_progress','maximum_UFE']].sum())
print(t[t.result!='='].groupby(['dimension','ref','metric']).apply(lambda x:' '.join(x.result+x.SMD.astype(str)),include_groups=False).to_string())
print(s[s.variant=='I6'][v[:2]+M[:4]+['joint','flat_progress']].to_string(index=False))
