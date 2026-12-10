"""Summarize the frozen and full experiments without objective evaluations."""
from itertools import combinations
from pathlib import Path
import json
import sys
import numpy as np
import pandas as pd

ROOT = Path(sys.argv[1])
OUT = ROOT / 'analysis'
OUT.mkdir(exist_ok=True)
F = ['F1','F2','F3','F4']
C = ['C1','C2',*F]
NAMES = ['A0', 'A1', *C]
PERF = ['upper_error', 'lower_error', 'UFE', 'LFE', 'TFE', 'runtime_seconds']
PAIRS = [('F2','F1'),('F3','F2'),('F4','F2'),('F4','F3')] + [(j,i) for j in F for i in ['C1','C2','A0','A1']]
FROZEN = [(a,b) for a,b in PAIRS if b in C]
RUN = ['SMD','run_no','variant']
MODEL = ['pool','norm_dist_mean','norm_dist_max','pair_mean','nearest_mean','area','duplicate_fraction',
         'duplicate_UF_range_max','UF_best','UF_median','UF_variance','fit_ok','condition','train_RMSE',
         'validation_n','MAE','RMSE','MAE_common_scale','spearman','precap_distinct','retained','convergence_rate',
         'duplicate_rate','outside_rate','nearest_train','select_sec','fit_sec','gd_sec']

def load(folder, prefix):
    return pd.concat([pd.read_csv(ROOT/folder/f'{prefix}_SMD{i}.csv') for i in range(1,9)],ignore_index=True)

def save(df,name):
    df.to_csv(OUT / name,index=False,float_format='%.15g')

def exact_rank(diff):
    # Exact conditional signed-rank distribution with tied absolute differences.
    d=np.asarray(diff); d=d[np.isfinite(d) & (d!=0)]
    if not len(d): return 1.,0.
    r=np.rint(2*pd.Series(abs(d)).rank().to_numpy()).astype(int)
    dist=np.zeros(r.sum()+1,dtype='int64'); dist[0]=1
    for val in r: dist[val:]+=dist[:-val].copy()
    pos=r[d>0].sum()
    prob=min(1.,2*min(dist[:pos+1].sum(),dist[pos:].sum())/2**len(r))
    return prob,(2*pos-r.sum())/r.sum()

def holm(x):
    p=x.to_numpy(); idx=np.where(np.isfinite(p))[0];idx=idx[np.argsort(p[idx])]
    out=np.full(len(p),np.nan); out[idx]=np.minimum(1,np.maximum.accumulate(p[idx]*(len(idx)-np.arange(len(idx)))))
    return out

def tests(df,metrics,contrasts,lower,subset=False):
    rows=[]
    for smd,g in df.groupby('SMD'):
        for v,ref in contrasts:
            a=g[g.variant==v].set_index('run_no');b=g[g.variant==ref].set_index('run_no')
            assert a.index.is_unique and b.index.is_unique
            for sample in (['all','both_joint_success'] if subset else ['all']):
                ids=a.index.intersection(b.index)
                if sample!='all': ids=ids[(a.loc[ids,'joint_success']*b.loc[ids,'joint_success']).astype(bool)]
                for m in metrics:
                    d=(a.loc[ids,m]-b.loc[ids,m]).dropna()
                    p,eff=exact_rank(d) if len(d) else (np.nan,np.nan)
                    rows.append([smd,v,ref,sample,m,len(d),int(d.ne(0).sum()),d.median(),eff,p])
    out=pd.DataFrame(rows,columns=['SMD','variant','reference','sample','metric','n_paired','n_nonzero','median_paired_difference','rank_biserial','p_raw'])
    out['p_holm']=out.groupby(['SMD','sample','metric']).p_raw.transform(holm)
    favorable=np.where(out.metric.isin(lower),-out.rank_biserial,out.rank_biserial)
    out['result']=np.select([out.p_holm.isna(),out.p_holm.ge(.05),favorable>0],['无有效配对','无显著差异','显著更优'],'显著更差')
    return out

def run_averages(df,cols,name,extra=()):
    keys=[*RUN,*extra]
    within=df.groupby(keys)[cols].mean().reset_index()
    save(within,name+'_run.csv')
    for grouping,suffix in [(['SMD','variant',*extra],'problem'),(['variant',*extra],'overall')]:
        save(within.groupby(grouping)[cols].mean().reset_index(),name+'_'+suffix+'.csv')
    return within

runs=load('full','runs').sort_values(RUN)
assert len(runs)==1280 and not runs.duplicated(RUN).any() and runs.groupby(['SMD','variant']).size().eq(20).all()
assert (runs.seed==20*(runs.SMD-1)+runs.run_no).all() and (runs.TFE==runs.UFE+runs.LFE).all()
save(runs,'runs.csv')
rows=[]; wide=[]
for (smd,var),g in runs.groupby(['SMD','variant']):
    line={'问题':f'SMD{smd}','版本':var}
    for m in PERF:
        q1,med,q3=g[m].quantile([.25,.5,.75]); rows.append([smd,var,m,20,med,q1,q3,q3-q1])
        if m.endswith('error'): cell=f'{med:.3e} ({q3-q1:.3e})'
        elif m=='runtime_seconds': cell=f'{med:.4f} ({q3-q1:.4f})'
        else: cell=f'{med:,.1f} ({q3-q1:,.1f})'
        line[m]=cell
    for m in ['upper_success','lower_success','joint_success']:line[m]=f'{int(g[m].sum())}/20'
    wide.append(line)
save(pd.DataFrame(rows,columns=['SMD','variant','metric','n','median','q1','q3','IQR']),'terminal_summary.csv')
save(pd.DataFrame(wide).rename(columns=dict(zip(PERF,['上层误差','下层误差','UFE','LFE','TFE','时间（秒）']))).rename(columns={'upper_success':'上层达标','lower_success':'下层达标','joint_success':'联合达标'}),'各问题最终精度与评价次数.csv')
stat=tests(runs,PERF,PAIRS,PERF,True);stat['runtime_reference_only']=(stat.metric=='runtime_seconds')&~stat.reference.isin(F)
save(stat,'paired_wilcoxon_holm.csv')
all_pairs=stat[stat['sample'].eq('all')]
score=all_pairs.groupby(['variant','reference','metric','result']).size().unstack(fill_value=0)
save(score.reindex(columns=['显著更优','无显著差异','显著更差'],fill_value=0).reset_index(),'significance_across_problems.csv')
base=runs.loc[runs.variant.eq('A0'),['SMD','seed','UFE','LFE','TFE','runtime_seconds']]
ratios=runs.merge(base,on=['SMD','seed'],validate='many_to_one',suffixes=('','_A0'))
relative=[m+'_ratio_to_A0' for m in ['UFE','LFE','TFE','runtime_seconds']]
for col in relative:
    m=col.removesuffix('_ratio_to_A0')
    ratios[col]=ratios[m]/ratios[m+'_A0']
per_problem=ratios.groupby(['SMD','variant'])[relative].median().reset_index()
save(per_problem,'relative_cost_by_problem.csv')
overall=per_problem.groupby('variant')[relative].mean().join(runs.groupby('variant')[['upper_success','lower_success','joint_success']].mean())
save(overall.reset_index(),'relative_cost_overall.csv')
save(runs.groupby(['SMD','variant','termination_reason']).size().rename('runs').reset_index(),'termination.csv')
save(runs.groupby(['SMD','variant'])[['upper_success','lower_success','joint_success','inject0_rate','inject1_rate','inject2_rate','inject3_rate','parent_rate','fit_seconds','search_seconds']].mean().reset_index(),'run_diagnostics.csv')

for folder in ['frozen','full']:
    m=load(folder,'models').rename(columns={'run':'run_no'})
    assert m.selected.eq(40).all() and m.pool.between(40,120).all()
    assert all(len(set(map(tuple,json.loads(ids))))==40 for ids in m.ids)
    m['convergence_rate']=m.converged/5
    if folder=='frozen':
        group=m.groupby(['SMD','run_no','source_generation'])
        assert len(group)==6313 and group.size().eq(6).all()
        assert group[['validation_true_F','validation_slots','pool','center','radius','validation_xy']].nunique(dropna=False).eq(1).all().all()
    series=[]
    for a in m.itertuples():
        y=np.atleast_1d(json.loads(a.validation_true_F)).astype(float)
        p=np.atleast_1d(json.loads(a.validation_predicted_F)).astype(float)
        top=np.argsort(y,kind='stable')[:int(np.ceil(len(y)/4))]
        err=np.abs(y-p)
        mae=err[top].mean() if len(top) else np.nan
        hit=float(y[p.argmin()]==y.min()) if len(y) and np.isfinite(p).all() else np.nan
        ages=json.loads(a.age)
        ranks=[x or 0 for x in json.loads(a.rank_in_generation)]
        ac=np.bincount(ages,minlength=10);rc=np.bincount(ranks,minlength=9)
        if a.variant in F:
            assert rc[0]==0 and (np.array_equal(ac,[8]*5+[0]*5) if a.variant=='F1' else (ac==4).all())
            if a.variant=='F3':assert (rc[1:5]==10).all()
            if a.variant=='F4':assert (rc[[1,3,5,8]]==10).all()
        series.append([mae,mae/a.common_scale,hit,*ac,*rc])
    features=['top25_MAE','top25_scaled','best_hit']+['age_'+str(i) for i in range(10)]+['rank_'+str(i) for i in range(9)]
    m[features]=series
    save(m[RUN+['source_generation','stage','validation_n']+features],folder+'_quality_details.csv')
    diagnostic=MODEL+features+['old_dist','old_outside','train_outside','start_sec']
    # Validate physical units using the stored out-of-sample predictions.
    for y,p,e in zip(m.validation_true_F,m.validation_predicted_F,m.MAE):
        y=np.atleast_1d(json.loads(y));p=np.atleast_1d(json.loads(p))
        if len(y): assert np.isclose(np.abs(p-y).mean(), e,rtol=1e-9,atol=1e-14)
    v=run_averages(m,diagnostic,folder+'_models')
    run_averages(m,diagnostic,folder+'_stage',('stage',))
    if folder=='frozen':
        metrics=['top25_MAE','top25_scaled','best_hit','MAE','MAE_common_scale','spearman','outside_rate','retained','duplicate_rate','RMSE']
        t=tests(v,metrics,FROZEN,['top25_MAE','top25_scaled','MAE','MAE_common_scale','outside_rate','duplicate_rate','RMSE'])
        counts=t.metric.isin(['duplicate_rate','retained','outside_rate']) & t.p_holm.lt(.05)
        t.loc[counts,'result']=np.where(t.loc[counts,'rank_biserial']>0,'显著更高','显著更低')
        save(t,'frozen_paired_tests.csv')

pairs=load('frozen','pairs')
pair_metrics=['overlap_fraction','p1_distance','closest','duplicate_pair_rate']
by=pairs.groupby(['SMD','run','strategy1','strategy2'])[pair_metrics].mean().reset_index()
save(by,'frozen_pair_run.csv')
save(by.groupby(['SMD','strategy1','strategy2'])[pair_metrics].mean().reset_index(),'frozen_pair_problem.csv')
save(by.groupby(['strategy1','strategy2'])[pair_metrics].mean().reset_index(),'frozen_pair_overall.csv')

c=load('full','injected'); c=c[c.variant.isin(C)].copy()
c['selected_when_updated']=c.selected_parent.where(c.update_applied.eq(1))
c['absolute_error_F']=c.signed_error_F.abs()
assert c.conditional_lower_gap.isna().all()
cm=['weight','generation_best','true_UF','predicted_F','signed_error_F','absolute_error_F','standard_abs_error','nearest_train','outside_hull','fitness_rank','selected_when_updated','beats_P1','rescues_P1','distance_P1','angle_P1']
run_averages(c,cm,'injected_rank',('model_rank',))
run_averages(c,cm,'injected_stage',('stage','model_rank'))
run_averages(c,cm,'injected_all')
counts=c.groupby(['SMD','variant','model_rank']).agg(injected=('slot','size'),runs_with_points=('run_no','nunique'),eligible_parent=('selected_when_updated','count'),parent_count=('selected_when_updated','sum')).reset_index()
save(counts,'injected_rank_counts.csv')

# UFE/LFE curves only cover actually observed budgets. One value per run per checkpoint.
g=load('full','generations'); curves=[]
for (smd,variant),rows in g.groupby(['SMD','variant']):
    for budget in ['UFE','LFE','TFE']:
        grouped=list(rows.groupby('run_no')); max_b=int(rows[budget].max())
        grid=np.unique(np.round(np.geomspace(max(1,rows.groupby('run_no')[budget].first().min()),max_b,140)).astype(int))
        U=[];L=[]
        for _,rg in grouped:
            rg=rg.sort_values('generation'); xp=rg[budget].to_numpy()
            assert np.all(np.diff(xp)>0)
            idx=np.searchsorted(xp,grid,side='right')-1
            mask=(idx>=0)&(grid<=xp[-1]);u=np.full(len(grid),np.nan);l=u.copy()
            u[mask]=rg.upper_error.to_numpy()[idx[mask]];l[mask]=rg.lower_error.to_numpy()[idx[mask]]
            U.append(u);L.append(l)
        for k,x in enumerate(grid):
            uv=np.array(U)[:,k];lv=np.array(L)[:,k];valid=np.isfinite(uv)&np.isfinite(lv)
            if valid.any():curves.append([smd,variant,budget,x,sum(valid),np.median(uv[valid]),np.median(lv[valid])])
save(pd.DataFrame(curves,columns=['SMD','variant','budget','checkpoint','n_observed','upper_error','lower_error']),'convergence.csv')

g=g[g.variant.isin(C)].copy()
g['stage']=g.groupby(RUN).UFE.transform(lambda x:np.minimum(3,1+np.floor(3*(x.shift()-x.iloc[9])/(x.iloc[-1]-x.iloc[9]))))
g=g[g.generation>10]
for i in range(4):g['count'+str(i)]=g.injected.eq(i)
run_averages(g,['injected','count0','count1','count2','count3'],'stage_injection',('stage',))
for i in range(1,9):
    ind=pd.read_csv(ROOT/'full'/f'individuals_SMD{i}.csv')
    assert len(ind)==8*runs.loc[runs.SMD==i,'generations'].sum()
    assert ind.groupby(RUN+['generation']).size().eq(8).all()
print('Validated 1280 runs and 6313 matched model states')
# Independent runs, signed errors in F=-UF. No conditional lower gap inferred.
ir=pd.read_csv(OUT/'injected_all_run.csv')
save(tests(ir,['fitness_rank','selected_when_updated','generation_best','standard_abs_error','weight'],FROZEN,['fitness_rank','standard_abs_error']),'injected_paired.csv')
for section in ['full','frozen']:
    z=pd.read_csv(OUT/(section+'_stage_run.csv'))
    dz=z[z.stage.eq(3)].merge(z[z.stage.eq(1)],on=RUN,suffixes=('_late','_early'))
    for col in ['old_dist','old_outside','top25_scaled','best_hit','spearman']:
        dz[col+'_change']=dz[col+'_late']-dz[col+'_early']
    save(dz[RUN+[k for k in dz if k.endswith('_change')]],section+'_late_minus_early.csv')
    z=z[z.variant.isin(F[1:])]
    # Association within each run using late states only, controlling issue/run by grouping.
    states=load(section,'models').rename(columns={'run':'run_no'})
    quality=pd.read_csv(OUT/(section+'_quality_details.csv'))
    late=states[(states.stage==3)&states.variant.isin(F[1:])].merge(quality[RUN+['source_generation','top25_scaled','best_hit']],on=RUN+['source_generation'],validate='1:1')
    def association(frame):
        r=frame[['old_dist','top25_scaled','best_hit']].rank().corr().iloc[0]
        return pd.Series({'states':len(frame),'rho_dist_error':r.iloc[1],'rho_dist_hit':r.iloc[2]})
    save(late.groupby(RUN)[['old_dist','top25_scaled','best_hit']].apply(association).reset_index(),section+'_late_association.csv')
