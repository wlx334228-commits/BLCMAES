from pathlib import Path
import pandas as pd,numpy as np
from math import comb
out=Path(__file__).resolve().parent
p=out.parent
df=pd.read_csv(p/'runs.csv',float_precision='round_trip').query("variant in ['A0','I6']")
idx=['dimension','SMD','seed','run']
assert df.shape[0]==960 and (df.seed==20*(df.SMD-1)+df.run).all()
a=df.query('variant=="A0"').merge(df.query('variant=="I6"'),on=idx,suffixes=('_A0','_I6'),validate='one_to_one')
assert len(a)==480
rows=[];details=[]
def test(d):
 x=np.abs(d)
 y=x[x>0]
 rank2=((x[:,None]>y).sum(axis=1)*2+(x[:,None]==y).sum(axis=1)+1)*(x>0)
 obs=abs(int(np.sign(d)@rank2))
 vals=np.zeros(1,dtype=np.int16)
 for r in rank2[rank2>0]:
  vals=np.concatenate([vals+int(r),vals-int(r)])
 return np.mean(abs(vals)>=obs),rank2*.5
for (d,s),g in a.groupby(['dimension','SMD']):
 dim={5:'2+3',10:'5+5',20:'10+10'}[d]
 assert len(g)==20 and g.seed.nunique()==20
 for m in ['upper_error','lower_error','UFE','LFE']:
  u,v=[g[m+'_'+n].to_numpy() for n in ['A0','I6']]
  delta=v-u
  logdiff=np.log10(np.maximum(v,1e-16))-np.log10(np.maximum(u,1e-16)) if 'error' in m else delta
  pval,r=test(logdiff)
  rawval,_=test(delta)
  w,l=(delta<0).sum(),(delta>0).sum()
  sign=min(1,2*sum(comb(w+l,i) for i in range(min(w,l)+1))/2**(w+l))
  rows.append([dim,'SMD'+str(s),m,np.median(u),np.median(v),np.median(delta),w,20-w-l,l,r[delta<0].sum(),r[delta>0].sum(),pval,rawval,sign])
  if (d,s) in [(5,8),(10,7),(20,2),(20,8)]:
   for i,(_,j) in enumerate(g.iterrows()):
    details.append([dim,'SMD'+str(s),m,j.run,j.seed,u[i],v[i],delta[i],r[i],('更优' if delta[i]<0 else '更差' if delta[i]>0 else '平'),j.termination_A0,j.termination_I6])
t=pd.DataFrame(rows,columns='dimension SMD metric A0_median I6_median median_paired_difference I6_better ties I6_worse rank_sum_better rank_sum_worse p p_raw_scale p_sign_test'.split())
for col in ['p','p_raw_scale','p_sign_test']:
 def adj(x):
  return pd.Series([min(1,max((x>=y).sum()*y for y in x if y<=z)) for z in x],index=x.index)
 t[col+'_holm']=t.groupby(['dimension','metric'])[col].transform(adj)
orig=pd.read_csv(p/'A0_I6_slides/output/A0_I6_Wilcoxon_Holm.csv')
c=t.merge(orig,on=['dimension','SMD','metric'],suffixes=['','_prev'],validate='1:1')
print('diff', (c.p-c.p_prev).abs().max(),(c.p_holm-c.holm).abs().max())
print(t.query("(dimension=='2+3' and SMD=='SMD8') or (dimension=='5+5' and SMD=='SMD7') or (dimension=='10+10' and SMD in ['SMD2','SMD8'])").to_string(index=False))
print('Changed when raw',t[(t.p_holm<.05)!=(t.p_raw_scale_holm<.05)].to_string(index=False))
print('5+5 smd7',a.query('dimension==10 and SMD==7').groupby('termination_A0')[['upper_error_A0','upper_error_I6','lower_error_A0','lower_error_I6']].median())
t.to_csv(out/'recheck.csv',encoding='utf-8-sig',index=False)
pd.DataFrame(details,columns='维度 问题 指标 运行 种子 A0 I6 差值_I6减A0 检验中差值绝对值的秩 I6表现 A0终止原因 I6终止原因'.split()).to_csv(out/'pairs.csv',index=False,encoding='utf-8-sig')
