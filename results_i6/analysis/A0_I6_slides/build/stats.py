from pathlib import Path
import sys,numpy as np,pandas as pd
base=Path('../../')
sys.path.insert(0,str(base/'../../joint_weight_study'))
from analyse import signed,holm,transform
r=pd.read_csv(base/'runs.csv',encoding='utf-8-sig').query("variant in ['I6','A0']").copy()
mets=['upper_error','lower_error','UFE','LFE']
keys=['dimension','SMD','run','variant']
a=pd.read_csv(base/'A0_I6_joint/audit.csv')
a['variant']=a.id.map({0:'A0',6:'I6'})
v=r.merge(a,on=keys,validate='one_to_one')
assert len(v)==len(r)==960
np.testing.assert_allclose(v[mets],v[['u_mat','l_mat','ufe_mat','lfe_mat']],rtol=1e-10,atol=0)
assert r.groupby(['dimension','SMD','run']).seed.nunique().eq(1).all()
tests=[]
for (d,s),q in r.groupby(['dimension','SMD']):
 for m in mets:
  w=q.pivot(index='seed',columns='variant',values=m)
  assert w.shape==(20,2) and np.isfinite(w).all().all()
  x=transform(w,m)
  ys=[v for k in ['A0','I6'] for v in (w[k].median(),w[k].quantile(.75)-w[k].quantile(.25))]
  tests.append([d,s,m,*ys,*signed(x.I6-x.A0)])
t=pd.DataFrame(tests,columns=['dimension','SMD','metric','A0_median','A0_IQR','I6_median','I6_IQR','n','nonzero','median_delta','rank_biserial','p'])
t['holm']=t.groupby(['dimension','metric']).p.transform(holm)
t['result']=np.where(t.holm>=.05,'=',np.where(t.rank_biserial<0,'+','−'))
prior=pd.read_csv(base/'wilcoxon.csv',encoding='utf-8-sig').query("ref=='A0'")
c=t.merge(prior,on=['dimension','SMD','metric'],validate='one_to_one')
assert len(c)==96
print('max differences',[(m,(c[m+'_x']-c[m+'_y']).abs().max()) for m in ['p','holm']])
print(t[t.result!='='].to_string(index=False,columns=['dimension','SMD','metric','A0_median','I6_median','holm','result']))
t.to_json('stats.json',orient='records',double_precision=15)
t['dimension']=t.dimension.map({5:'2+3',10:'5+5',20:'10+10'})
t['SMD']='SMD'+t.SMD.astype(str)
t['scale']=t.metric.map(dict(upper_error='log10',lower_error='log10',UFE='raw',LFE='raw'))
t.to_csv('../output/A0_I6_Wilcoxon_Holm.csv',index=False,encoding='utf-8-sig',float_format='%.15g')
