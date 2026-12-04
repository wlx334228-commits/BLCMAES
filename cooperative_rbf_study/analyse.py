"""Summarize paired runs, actual injected points and observable budget checkpoints."""
import sys
from pathlib import Path
import numpy as np
import pandas as pd
from itertools import product

out=Path(sys.argv[1])
variants=['A0','A1','C1','C2','D1','D2','D3']
metrics=['upper_error','lower_error','UFE','LFE','TFE','runtime_seconds']
contrasts=[('D3',v) for v in variants[:-1]]+[('D1','C1'),('D2','C2')]

def read(name,**kwargs):
    return pd.concat([pd.read_csv(out/f'{name}_SMD{i}.csv',**kwargs) for i in range(1,9)],ignore_index=True)
def save(data,name):
    data.to_csv(out/(name+'.csv'),index=False,float_format='%.15g')
def signedrank(d):
    d=d[d.ne(0)]
    if d.empty:return 1.,0.
    ranks=np.rint(2*d.abs().rank().to_numpy()).astype(int)
    counts=np.zeros(1+ranks.sum(),dtype='int64');counts[0]=1
    for rank in ranks:counts[rank:]+=counts[:-rank].copy()
    pos=ranks[d.to_numpy()>0].sum()
    return min(1.,2*min(counts[:pos+1].sum(),counts[pos:].sum())/2**len(d)), (2*pos-ranks.sum())/ranks.sum()
def holm(p):
    arr=p.to_numpy();ix=np.where(np.isfinite(arr))[0];ix=ix[np.argsort(arr[ix])]
    ans=np.full(len(arr),np.nan)
    ans[ix]=np.minimum(1,np.maximum.accumulate(arr[ix]*(len(ix)-np.arange(len(ix)))))
    return ans
r=read('runs');assert len(r)==1120 and not r.duplicated(['SMD','seed','variant']).any()
assert (r.TFE==r.UFE+r.LFE).all() and r.groupby(['SMD','variant']).size().eq(20).all()
save(r,'runs'); summary=[]; pairs=[];wide=[]
for smd,df in r.groupby('SMD'):
    for name,g in df.groupby('variant'):
        row={'问题':f'SMD{smd}','版本':name}
        for m in metrics:
            q1,med,q3=g[m].quantile([.25,.5,.75])
            summary.append([smd,name,m,med,q1,q3,q3-q1])
            fmt='.3e' if m.endswith('error') else '.4f' if m=='runtime_seconds' else ',.1f'
            row[m]=f'{med:{fmt}} ({q3-q1:{fmt}})'
        for m in ['upper_success','lower_success','joint_success']:row[m]=f'{g[m].sum()}/20'
        wide.append(row)
    for test,ref in contrasts:
        a=df[df.variant.eq(test)].set_index('seed').sort_index()
        b=df[df.variant.eq(ref)].set_index('seed').sort_index()
        assert a.index.equals(b.index)
        for subset,mask in [('all',np.ones(len(a),bool)),('both_success',(a.joint_success*b.joint_success).astype(bool))]:
            for m in metrics:
                d=(a[m]-b[m])[mask]
                p,e=signedrank(d) if len(d) else (np.nan,np.nan)
                pairs.append([smd,test,ref,subset,m,len(d),d.ne(0).sum(),d.median(),e,p])
s=pd.DataFrame(summary,columns=['SMD','variant','metric','median','q1','q3','IQR']);save(s,'summary')
w=pd.DataFrame(wide).rename(columns={'upper_error':'上层误差','lower_error':'下层误差','runtime_seconds':'运行秒数','upper_success':'上层达标','lower_success':'下层达标','joint_success':'联合达标'});save(w,'逐题终值')
t=pd.DataFrame(pairs,columns=['SMD','variant','reference','subset','metric','n','nonzero','paired_median','rank_biserial','p_raw'])
t['p_holm']=t.groupby(['SMD','subset','metric']).p_raw.transform(holm)
t['result']=np.select([t.p_holm.isna(),t.p_holm.ge(.05),t.rank_biserial.lt(0)],['无配对','无显著差异','显著更优'],'显著更差')
save(t,'wilcoxon_holm')
save(r.groupby(['SMD','variant','termination_reason']).size().rename('n').reset_index(),'termination')
g=read('generations');d3=g[g.variant.eq('D3') & g.eligible_injection.eq(1)].copy()
both=d3.injected.eq(2);parent=both & d3.real_parent_selection.eq(1)
winner=d3.c1_UF-d3.c2_UF
d3['dual_update']=parent
d3['two_generated']=d3.c1_valid.eq(1)&d3.c2_valid.eq(1)
assert (d3.two_generated & (d3.pair_distance>.01)).eq(both).all()
d3['duplicates']=d3.two_generated & ~both
for k in range(3):d3[f'inject{k}']=d3.injected.eq(k)
for k1,k2 in product([0,1],repeat=2):
    d3[f'parent_{k1}{k2}']=parent & d3.c1_parent.eq(k1)&d3.c2_parent.eq(k2)
for tag,mask in [('C1',winner>0),('C2',winner<0),('tie',winner==0)]:
    d3['wins_'+tag]=both&mask
assert d3.filter(regex='^parent_[01]').sum(axis=1).eq(parent).all()
assert d3.filter(regex='^wins_').sum(axis=1).eq(both).all()
rows=[]
for (smd,seed),x in d3.groupby(['SMD','seed']):
    n=len(x);dual=int(x.inject2.sum());updated=int(x.dual_update.sum());two=int(x.two_generated.sum())
    row=dict(SMD=smd,seed=seed,opportunities=n,both_generated=two,dual_injected=dual,dual_updated=updated,overlap=x.overlap.mean(),distance=x.pair_distance.mean(),angle=x.angle_degrees.mean())
    for m in ['c1_valid','c2_valid','inject0','inject1','inject2','duplicates']+list(x.filter(regex='^parent_[01]|^wins_').columns):
        events=x[m].sum();row[m+'_n']=int(events);row[m+'_all']=events/n
        den=updated if m.startswith('parent_') else dual if m.startswith('wins_') else two if m=='duplicates' else 0
        if den or m.startswith(('parent_','wins_')) or m=='duplicates':row[m+'_conditional']=events/den if den else np.nan
    rows.append(row)
compl=pd.DataFrame(rows);save(compl,'complementarity_run')
cols=[c for c in compl.columns if c.endswith(('_all','_conditional')) or c in ['overlap','distance','angle']]
problem=compl.groupby('SMD')[cols].mean();save(problem.reset_index(),'complementarity_problem')
overall=compl[cols].mean();save(overall.rename_axis('metric').reset_index(name='mean_over_runs'),'complementarity_overall')
# Per-model quality after actual injection. Track raw UF rank and actual selection independently.
inds=read('individuals',usecols=['SMD','run_no','variant','generation','source','raw_UF','raw_LF','raw_RF','raw_rank','selection_rank','parent','weight','signed_error_F','abs_error_F'])
points=read('individuals')
save(points[points.source.ne('normal')],'prediction_points')
del points
z=inds[inds.variant.eq('D3') & inds.source.isin(['C1','C2'])].copy()
z['raw_best']=z.raw_rank.eq(1);z['selected_best']=z.selection_rank.eq(1)
quality=['raw_UF','raw_LF','raw_RF','raw_rank','selection_rank','raw_best','selected_best','parent','weight','signed_error_F','abs_error_F']
q=z.groupby(['SMD','run_no','source'])[quality].mean().reset_index();save(q,'point_quality_run')
save(q.groupby(['SMD','source'])[quality].mean().reset_index(),'point_quality_problem')
# Alternative opportunity denominators, including ties among raw-best points.
zz=z.merge(d3[['SMD','run_no','generation','inject2','dual_update']],on=['SMD','run_no','generation'],validate='many_to_one')
events=[]
for _,rr in compl.iterrows():
    smd=int(rr.SMD);seed=int(rr.seed);run_no=seed-20*(smd-1)
    group=zz[(zz.SMD==smd)&(zz.run_no==run_no)]
    for source in ['C1','C2']:
        x=group[group.source==source];sel=x[x.dual_update];dual=x[x.inject2]
        events.append([smd,seed,source,len(x),x.parent.count(),x.parent.sum()/rr.opportunities,sel.parent.mean(),x.raw_best.sum()/rr.opportunities,dual.raw_best.mean()])
ee=pd.DataFrame(events,columns=['SMD','seed','source','injected','updates','parent_all_opportunities','parent_given_dual_update','raw_best_all_opportunities','raw_best_given_dual'])
save(ee,'source_denominators')
m=read('models',usecols=['SMD','run_no','variant','reached_next','source','fit_valid','valid','selection_seconds','fit_seconds','search_seconds','surrogate_evaluations'])
model_cols=['fit_valid','valid','selection_seconds','fit_seconds','search_seconds','surrogate_evaluations']
cost=m[m.reached_next.eq(1)].groupby(['SMD','run_no','variant','source'])[model_cols].mean().reset_index()
save(cost,'model_cost_run')
save(cost.groupby(['SMD','variant','source'])[model_cols].mean().reset_index(),'model_cost_problem')
curve=[]
for (smd,v),sub in g.groupby(['SMD','variant']):
    for budget in ['UFE','LFE']:
        checkpoints=np.unique(np.rint(np.geomspace(sub[budget].min(),sub[budget].max(),110)).astype(int));arrays=[]
        for _,path in sub.groupby('seed'):
            path=path.sort_values('generation');used=path[budget].to_numpy();idx=np.searchsorted(used,checkpoints,side='right')-1
            keep=(idx>=0)&(checkpoints<=used[-1]);vals=np.full((len(idx),2),np.nan);vals[keep]=path[['upper_error','lower_error']].to_numpy()[idx[keep]];arrays.append(vals)
        for b,vals in zip(checkpoints,np.swapaxes(arrays,0,1)):
            keep=np.isfinite(vals).all(axis=1)
            if keep.any():curve.append([smd,v,budget,b,sum(keep),*np.median(vals[keep],axis=0)])
save(pd.DataFrame(curve,columns=['SMD','variant','budget','checkpoint','runs_observed','upper_error','lower_error']),'convergence')
