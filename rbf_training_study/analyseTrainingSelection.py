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
C = ['C1', 'C2', 'C3', 'C4']
NAMES = ['A0', 'A1', *C]
PERF = ['upper_error', 'lower_error', 'UFE', 'LFE', 'TFE', 'runtime_seconds']
PAIRS = [(j,i) for i,j in combinations(C,2)] + [(j,i) for j in C for i in ['A0','A1']]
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
assert len(runs)==960 and not runs.duplicated(RUN).any() and runs.groupby(['SMD','variant']).size().eq(20).all()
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
stat=tests(runs,PERF,PAIRS,PERF,True);save(stat,'paired_wilcoxon_holm.csv')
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
        assert len(group)==6313 and group.size().eq(4).all()
        assert group[['validation_true_F','validation_slots','pool']].nunique(dropna=False).eq(1).all().all()
    # Validate physical units using the stored out-of-sample predictions.
    for y,p,e in zip(m.validation_true_F,m.validation_predicted_F,m.MAE):
        y=np.atleast_1d(json.loads(y));p=np.atleast_1d(json.loads(p))
        if len(y): assert np.isclose(np.abs(p-y).mean(), e,rtol=1e-9,atol=1e-14)
    v=run_averages(m,MODEL,folder+'_models')
    run_averages(m,MODEL,folder+'_stage',('stage',))
    if folder=='frozen':
        metrics=['MAE_common_scale','spearman','outside_rate','retained','duplicate_rate','RMSE']
        t=tests(v,metrics,PAIRS[:6],['MAE_common_scale','outside_rate','duplicate_rate','RMSE'])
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
cm=['true_UF','predicted_F','signed_error_F','absolute_error_F','standard_abs_error','nearest_train','outside_hull','fitness_rank','selected_when_updated','beats_P1','rescues_P1','distance_P1','angle_P1']
run_averages(c,cm,'injected_rank',('model_rank',))
counts=c.groupby(['SMD','variant','model_rank']).agg(injected=('slot','size'),runs_with_points=('run_no','nunique'),eligible_parent=('selected_when_updated','count'),parent_count=('selected_when_updated','sum')).reset_index()
save(counts,'injected_rank_counts.csv')

# UFE/LFE curves only cover actually observed budgets. One value per run per checkpoint.
g=load('full','generations'); curves=[]
for (smd,variant),rows in g.groupby(['SMD','variant']):
    for budget in ['UFE','LFE']:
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
