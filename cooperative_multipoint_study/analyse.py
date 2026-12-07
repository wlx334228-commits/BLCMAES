"""Offline D4 diagnostics. Run with the new result directory as the sole argument."""
import sys
from pathlib import Path
import numpy as np
import pandas as pd

out=Path(sys.argv[1]).resolve()
old=out.parent.parent/'results_cooperative_rbf'/'SMD1_2_3_4_5_6_7_8_20runs'
names=['A0','A1','C1','C2','D1','D2','D3','D4']
metrics=['upper_error','lower_error','UFE','LFE','TFE','runtime_seconds']
rid=['SMD','run_no']
def read(label,folder=out,cols=None):
    return pd.concat([pd.read_csv(folder/f'{label}_SMD{s}.csv',usecols=cols) for s in range(1,9)],ignore_index=True)
def save(df,label):
    df.to_csv(out/(label+'.csv'),index=False,float_format='%.16g')
def signedrank(d):
    # Exact sign permutation, ties via double midranks, zero differences excluded.
    d=d.dropna();d=d[d!=0]
    if len(d)==0:return 1.,0.
    rank=(2*d.abs().rank()).astype(int);total=rank.sum();pos=rank[d>0].sum()
    counts=np.zeros(total+1,dtype=np.int64);counts[0]=1
    for v in rank:counts[v:]+=counts[:-v].copy()
    return min(1.,2*min(counts[:pos+1].sum(),counts[pos:].sum())/2**len(d)),2*pos/total-1
def holm(series):
    v=series.to_numpy();result=np.full(len(v),np.nan);idx=np.flatnonzero(np.isfinite(v))
    idx=idx[np.argsort(v[idx])];result[idx]=np.minimum(1,np.maximum.accumulate(v[idx]*(len(idx)-np.arange(len(idx)))))
    return result
def staged(x):
    return pd.concat([x,x.assign(stage='all')],ignore_index=True)
def summarize_runs(run,keys,cols,label):
    save(run,label+'_run')
    for group,scope in [(['SMD']+keys,'problem'),(keys,'overall')]:
        df=run.groupby(group,as_index=False)[cols].mean()
        counts=run.groupby(group,as_index=False).size().rename(columns={'size':'represented_runs'})
        save(counts.merge(df,on=group),label+'_'+scope)

r=pd.concat([pd.read_csv(old/'runs.csv'),read('runs')],ignore_index=True)
assert len(r)==1280 and not r.duplicated(['SMD','seed','variant']).any()
assert (r.TFE==r.UFE+r.LFE).all() and r.groupby(['SMD','variant']).size().eq(20).all()
save(r,'runs'); rows=[];wide=[];tests=[]
for smd,g in r.groupby('SMD'):
    for name,x in g.groupby('variant'):
        row={'SMD':smd,'版本':name}
        for m in metrics:
            a,b,c=x[m].quantile([.25,.5,.75])
            rows.append([smd,name,m,b,a,c,c-a])
            fmt='.3e' if m.endswith('error') else '.3f' if m=='runtime_seconds' else ',.1f'
            row[m]=f'{b:{fmt}} ({c-a:{fmt}})'
        for m in ['upper_success','lower_success','joint_success']:row[m]=int(x[m].sum())
        wide.append(row)
    d4=g[g.variant=='D4'].set_index('seed').sort_index()
    for name in names[:-1]:
        b=g[g.variant==name].set_index('seed').sort_index()
        assert d4.index.equals(b.index)
        for subset,ix in [('all',np.ones(20,bool)),('both_success',(d4.joint_success*b.joint_success).astype(bool))]:
            for m in metrics:
                diff=(d4[m]-b[m])[ix]
                p,e=signedrank(diff) if len(diff) else (np.nan,np.nan)
                tests.append([smd,name,subset,m,len(diff),sum(diff!=0),diff.median(),e,p])
save(pd.DataFrame(rows,columns=['SMD','variant','metric','median','q1','q3','IQR']),'summary')
w=pd.DataFrame(wide).rename(columns={'upper_error':'上层误差','lower_error':'下层误差','runtime_seconds':'耗时_秒','upper_success':'上层达标数','lower_success':'下层达标数','joint_success':'联合达标数'})
save(w,'逐问题终值')
t=pd.DataFrame(tests,columns=['SMD','reference','subset','metric','n_pairs','nonzero','median_D4_minus_ref','rank_biserial','p_raw'])
t['p_holm']=t.groupby(['SMD','subset','metric']).p_raw.transform(holm)
t['result']=np.select([t.p_holm.isna(),t.p_holm.ge(.05),t.rank_biserial.lt(0)],['无配对','无显著差异','显著更优'],'显著更差')
t['timing_descriptive_only']=t.metric.eq('runtime_seconds')
save(t,'wilcoxon_holm')
save(r.groupby(['SMD','variant','termination_reason','joint_success']).size().rename('runs').reset_index(),'termination')
g=read('generations').sort_values(rid+['generation']);df=g[g.eligible_injection==1].copy()
assert (df.generation>10).all() and (df.normal_count+df.injected==8).all()
assert (df.pre_merge==df.c1_outputs+df.c2_outputs).all() and (df.injected==df.pre_merge-df.cross_removed).all()
# Look forward only within actual logged generations; missing follow-up is never filled.
best=g.groupby(rid).historical_best_UF
delta_cols=[]
for h in [0,1,3,5]:
    v='gain_'+str(h);dv= g.historical_best_UF-best.shift(1) if h==0 else best.shift(-h)-g.historical_best_UF
    assert (dv.dropna()>=-1e-15).all()
    df[v]=dv.loc[df.index];df[v+'_positive']=(df[v]>0).where(df[v].notna()).astype(float);delta_cols += [v,v+'_positive']
df['parent_rate']=df.selected.div(df.injected.replace(0,np.nan)).where(df.real_parent_selection==1)
df['normal_weight']=1-df.pred_parent_weight
v=df[['pred_step_x','pred_step_y']].to_numpy();u=df[['normal_step_x','normal_step_y']].to_numpy()
den=np.linalg.norm(v,axis=1)*np.linalg.norm(u,axis=1);aa=np.full(len(df),np.nan)
np.divide((v*u).sum(axis=1),den,out=aa,where=den>0)
df['pred_normal_update_angle']=np.degrees(np.arccos(np.clip(aa,-1,1)))
for k in range(7):df['k'+str(k)]=(df.injected==k).astype(float)
for c in [1,2]:
    for k in range(4):df[f'c{c}_n{k}']=(df[f'c{c}_outputs']==k).astype(float)
df['four_or_more']=df.injected.ge(4)
save(df,'injection_events')
x=staged(df);dist_cols=[f'k{k}' for k in range(7)]+[f'c{c}_n{k}' for c in [1,2] for k in range(4)]+['injected','pre_merge','cross_removed','four_or_more','pred_parent_weight']
agg=x.groupby(rid+['stage']);dr=agg[dist_cols].mean().join(agg.size().rename('opportunities')).join(agg.injected.max().rename('max_k')).reset_index()
summarize_runs(dr,['stage'],dist_cols,'injection_distribution')
save(df.groupby(['SMD','injected']).size().rename('observed_generations').reset_index(),'generation_counts')
df['phase']=df.stage
group=x.groupby(rid+['stage','injected'])
cols=['parent_rate','pred_parent_weight','normal_weight','pred_normal_update_angle','generation_best_injected','normal_count','sigma','normal_best_raw_UF']+delta_cols
by=group[cols].mean().join(group.size().rename('generations'))
for h in [0,1,3,5]:by[f'observed_h{h}']=group['gain_'+str(h)].count()
by=by.reset_index()
summarize_runs(by,['stage','injected'],cols,'return_by_count')
save(by.groupby(['SMD','stage','injected'])[['generations','observed_h0','observed_h1','observed_h3','observed_h5']].sum().reset_index(),'followup_counts')
p=read('individuals');p=p[p.component>0].copy()
assert len(p)==df.injected.sum()
save(p,'prediction_points')
zz=staged(p);group=zz.groupby(rid+['stage','point'])
quality=['raw_UF','raw_LF','raw_RF','raw_LFE','parent','generation_best','weight','fitness_rank']
q=group[quality].mean().join(group.size().rename('count')).join(group.parent.count().rename('updatable')).reset_index()
summarize_runs(q,['stage','point'],quality,'point_quality')
first=p[p.within_model_rank==1][rid+['generation','component','raw_UF','parent']].rename(columns={'raw_UF':'first_UF','parent':'first_parent'})
comp=p[p.within_model_rank>1].merge(first,on=rid+['generation','component'],validate='many_to_one')
comp['win']=comp.raw_UF>comp.first_UF;comp['rescue']=((comp.parent==1)&(comp.first_parent==0)).astype(float).where(comp.parent.notna())
group=staged(comp).groupby(rid+['stage','point'])
co=group[['win','rescue']].mean().join(group.size().rename('paired')).join(group.rescue.count().rename('both_update')).reset_index()
summarize_runs(co,['stage','point'],['win','rescue'],'extra_vs_first')
keys=rid+['generation','stage']
c=p.groupby(keys+['component']).agg(raw_best=('raw_UF','max'),any_parent=('parent',lambda s:s.max()),weight=('weight',lambda s:s.sum(min_count=1))).unstack()
c=c.dropna(subset=[('raw_best',1),('raw_best',2)]);du=c.reset_index()[keys].copy();du.columns=keys
for i,j in [(1,2),(2,1)]:
    du[f'c{i}_better']=(c['raw_best',i]>c['raw_best',j]).to_numpy()
    du[f'only_c{i}_parent']=((c['any_parent',i]==1)&(c['any_parent',j]==0)).astype(float).where(c['any_parent',i].notna()).to_numpy()
du['both_parent']=((c['any_parent',1]==1)&(c['any_parent',2]==1)).astype(float).where(c['any_parent',1].notna()).to_numpy()
cols=[v for v in du if v not in keys];cg=staged(du).groupby(rid+['stage'])
summarize_runs(cg[cols].mean().join(cg.size().rename('paired')).reset_index(),['stage'],cols,'cross_model')
models=read('models'); active=models[models.used_next==1].copy();active['generation']=active.source_generation+1
active=active.merge(df[rid+['generation','stage']],on=rid+['generation'],validate='many_to_one')
cols=['pre_dedup','distinct','component_outputs','kept_after_merge','history_selection_seconds','fit_seconds','start_selection_seconds','descent_seconds','surrogate_evaluations']
summarize_runs(staged(active).groupby(rid+['stage','component'])[cols].mean().reset_index(),['stage','component'],cols,'model_funnel')
# Checkpoints are shared across all versions within a problem. No carry-forward after a run ends.
budget=['UFE','LFE','TFE'];curvecols=['SMD','variant','seed','generation','UFE','LFE','upper_error','lower_error']
cg=pd.concat([g[curvecols],read('generations',old,curvecols)],ignore_index=True);cg['TFE']=cg.UFE+cg.LFE
curves=[]
for smd,sg in cg.groupby('SMD'):
    for b in budget:
        xx=np.unique(np.rint(np.geomspace(sg[b].min(),sg[b].max(),120)).astype(int))
        for name,z in sg.groupby('variant'):
            vals=[]
            for _,path in z.groupby('seed'):
                path=path.sort_values('generation');used=path[b].to_numpy()
                assert (np.diff(used)>0).all()
                idx=np.searchsorted(used,xx,side='right')-1;mask=(idx>=0)&(xx<=used[-1])
                arr=np.full((len(xx),2),np.nan);arr[mask]=path[['upper_error','lower_error']].to_numpy()[idx[mask]];vals.append(arr)
            for checkpoint,a in zip(xx,np.swapaxes(vals,0,1)):
                ok=np.isfinite(a).all(axis=1)
                if ok.any():curves.append([smd,name,b,checkpoint,int(sum(ok)),*np.median(a[ok],axis=0)])
save(pd.DataFrame(curves,columns=['SMD','variant','budget','checkpoint','runs_observed','upper_error','lower_error']),'convergence')
# Maximum common checkpoint reached by all 40 D3/D4 runs in each problem.
at_budget=[]
for smd,z in cg[cg.variant.isin(['D3','D4'])].groupby('SMD'):
    for b in budget:
        cap=int(z.groupby(['variant','seed'])[b].max().min())
        for (v,seed),path in z.groupby(['variant','seed']):
            e=path[path[b]<=cap].sort_values('generation').iloc[-1]
            at_budget.append([smd,b,cap,v,seed,e[b],e.upper_error,e.lower_error])
cp=pd.DataFrame(at_budget,columns=['SMD','budget','checkpoint','variant','seed','last_logged_budget','upper_error','lower_error'])
save(cp,'matched_budget_runs')
save(cp.groupby(['SMD','budget','checkpoint','variant'])[['upper_error','lower_error']].median().reset_index(),'matched_budget_medians')
# Direction is observable only if the normal-parent and total upper mean steps are nonzero.
vx=df[['pred_step_x','pred_step_y']].to_numpy();vn=df[['normal_step_x','normal_step_y']].to_numpy()
both=vx+vn;den=np.linalg.norm(vn,axis=1)*np.linalg.norm(both,axis=1);cos=np.full(len(df),np.nan)
np.divide((vn*both).sum(axis=1),den,out=cos,where=den>0)
df['angle_total_to_normal']=np.degrees(np.arccos(np.clip(cos,-1,1)))
df['multiple_predicted_parents']=(df.selected>=2).astype(float).where(df.real_parent_selection.eq(1))
x=staged(df[df.real_parent_selection.eq(1)]);cols=['angle_total_to_normal','normal_weight','pred_parent_weight','gain_0_positive','gain_1_positive','gain_3_positive','gain_5_positive']
group=x.groupby(rid+['stage','multiple_predicted_parents'])
summarize_runs(group[cols].mean().join(group.angle_total_to_normal.count().rename('angle_n')).reset_index(),
               ['stage','multiple_predicted_parents'],cols,'direction')
all_gen=g.groupby(rid+['injected']).size().unstack(fill_value=0).reindex(columns=range(7),fill_value=0)
total=all_gen.sum(axis=1)
all_gen.columns=[f'k{i}_count' for i in range(7)]
for i in range(7):all_gen[f'k{i}_rate']=all_gen[f'k{i}_count']/total
all_gen['n_generations']=total
save(all_gen.reset_index(),'all_generation_distribution_run')
save(all_gen.filter(like='_rate').groupby(level='SMD').mean().reset_index(),'all_generation_distribution_problem')
