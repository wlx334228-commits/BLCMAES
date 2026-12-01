"""Summarize the MAT exports. The unit of inference is one independent seed."""
from pathlib import Path
import sys
from itertools import combinations
import pandas as pd
import numpy as np
from math import comb

out=Path(sys.argv[1])
keys=['SMD','run_no','variant']
scales=['B1','B2','B3']
all_names=['A0','A1',*scales]
def read(folder,table):
    return pd.concat([pd.read_csv(folder/f'{table}_SMD{i}.csv') for i in range(1,9)],ignore_index=True)
def save(tab,folder,name):
    tab.to_csv(folder/(name+'.csv'),index=False,float_format='%.15g')
def signed_rank(d):
    d=np.asarray(d,dtype=float); d=d[np.isfinite(d)&(d!=0)]
    if not len(d):return 1.
    w=np.rint(2*pd.Series(abs(d)).rank().to_numpy()).astype(int)
    counts=np.zeros(w.sum()+1,dtype=np.int64); counts[0]=1
    for value in w: counts[value:]+=counts[:-value].copy()
    obs=w[d>0].sum()
    return min(1.,2*min(counts[:obs+1].sum(),counts[obs:].sum())/2**len(w))
def holm(p):
    a=p.to_numpy(); idx=np.argsort(a); idx=idx[np.isfinite(a[idx])]
    adj=np.full(len(a),np.nan); adj[idx]=np.minimum(1,np.maximum.accumulate(a[idx]*(len(idx)-np.arange(len(idx)))))
    return adj
def tests(data,metrics,variants,folder,name,split_success=False):
    result=[]
    for smd,group in data.groupby('SMD'):
        for ref,var in combinations(variants,2):
            x=group[group.variant==var].set_index('run_no'); y=group[group.variant==ref].set_index('run_no')
            for subset in (['all','both_success'] if split_success else ['all']):
                ids=x.index.intersection(y.index)
                if subset=='both_success':ids=ids[(x.loc[ids,'joint_success']*y.loc[ids,'joint_success']).astype(bool)]
                for m in metrics:
                    d=(x.loc[ids,m]-y.loc[ids,m]).dropna()
                    result.append(dict(SMD=smd,variant=var,reference=ref,subset=subset,metric=m,n=len(d),
                        median_paired_difference=d.median(),mean_paired_difference=d.mean(),
                        p=signed_rank(d) if len(d)>=3 else np.nan))
    result=pd.DataFrame(result)
    result['p_holm']=result.groupby(['SMD','metric','subset']).p.transform(holm)
    save(result,folder,name)
def safe(n,d): return n/d if d else np.nan
def stats(g):
    d={k:g[k].mean() for k in ['start_mean','start_min','start_max','converged','pre_dedup','distinct',
        'retained','retained_converged','retained_approximate','end_mean','p1_standard_F','surrogate_evals',
        'select_seconds','gd_seconds','fit_seconds','pool_seconds','search_seconds','extra_pool_fill']}
    d.update(state_count=len(g),duplicate_rate=g.duplicate_pairs.mean()/10,
        duplicate_conv_rate=safe(g.duplicate_both_conv.sum(),g.both_conv_pairs.sum()),
        duplicate_unconverged_rate=safe(g.duplicate_both_nonconv.sum(),g.both_nonconv_pairs.sum()),
        outside_fraction=safe(g.hull_out.sum(),g.retained.sum()),
        points_per_100_evals=100*safe(g.retained.sum(),g.surrogate_evals.sum()))
    for k in range(4):d[f'count{k}_rate']=(g.retained==k).mean()
    if 'delta_best_vs_B1' in g:
        v=g.delta_best_vs_B1.dropna()
        d.update(better_vs_B1=(v>1e-8).mean(),worse_vs_B1=(v< -1e-8).mean(),best_delta=v.mean())
    for label in ['center','population_best','training_best']:
        if g.variant.iloc[0]=='B3':d[label+'_available']=(g[label]=='used').mean()
    return d
def staged(df):
    return pd.concat([df,df.assign(stage='all')],ignore_index=True)
def aggregate(rows,k,folder,name):
    save(rows,folder,name+'_run')
    cols=[x for x in rows if x not in keys+k]
    save(rows.groupby(['SMD','variant']+k)[cols].mean().reset_index(),folder,name+'_problem')
    save(rows.groupby(['variant']+k)[cols].mean().reset_index(),folder,name+'_overall')
for experiment in ['frozen','full']:
    folder=out/experiment; states=read(folder,'states')
    starts=read(folder,'starts')
    if experiment=='frozen':
        assert len(states)==6313*3 and states.replay_max_error.max()<1e-8
    assert len(starts)==len(states)*5
    records=[]
    for key,g in staged(states).groupby(keys+['stage']):
        records.append(dict(zip(keys+['stage'],key))|stats(g))
    runs=pd.DataFrame(records); aggregate(runs,['stage'],folder,'search')
    tests(runs[runs.stage=='all'],['start_mean','converged','retained','retained_converged','retained_approximate',
        'duplicate_rate','duplicate_conv_rate','outside_fraction','p1_standard_F','surrogate_evals','points_per_100_evals'],
        scales,folder,'paired_search')
    starts['retained']=(starts.retained_rank>0);starts['first']=(starts.retained_rank==1)
    for field in ['stationary','evaluation_limit','iteration_limit','step_or_line_search_stalled']:
        starts[field]=starts.reason==field
    cols=['retained','first','converged','model_gain','updates','evals','seconds','stationary',
        'evaluation_limit','iteration_limit','step_or_line_search_stalled','pool_rank','start_radius','nearest_train_end']
    for label,groups in [('termination',['stage']),('start_source',['source','stage'])]:
        v=staged(starts).groupby(keys+groups)[cols].mean().reset_index()
        aggregate(v,groups,folder,label)
folder=out/'full';rt=read(folder,'runs'); assert len(rt)==800 and rt.groupby(keys).size().max()==1
metrics=['upper_error','lower_error','UFE','LFE','runtime_seconds']
save(rt,folder,'runs');tests(rt,metrics+['joint_success'],all_names,folder,'paired_terminal',True)
terminal=[]
for (smd,var),g in rt.groupby(['SMD','variant']):
    row=dict(SMD=smd,variant=var,n=len(g),joint_success_count=g.joint_success.sum(),upper_success_count=g.upper_success.sum(),
        lower_success_count=g.lower_success.sum())
    for m in metrics:
        q=np.percentile(g[m],[25,50,75],method='hazen');row[m]=q[1];row[m+'_IQR']=q[2]-q[0]
    terminal.append(row)
save(pd.DataFrame(terminal),folder,'terminal_summary')
save(rt.groupby(['SMD','variant','termination_reason']).size().rename('count').reset_index(),folder,'termination_counts')
cand=read(folder,'individuals')
assert cand.raw_LFE.sum()+cand.refine_LFE.sum()<=rt.LFE.sum()
c=cand[cand.model_rank>0].copy()
c['parent_rate']=c.parent.where(c.applied.astype(bool))
c['absolute_error_std']=c.error_F_std.abs()
c['true_F']=-c.true_UF
cols=['true_UF','true_F','raw_LF','raw_RF','post_LF','parent_rate','generation_best','beats_P1','rescues_P1','rank',
      'dist_to_P1','angle_to_P1','error_F_std','absolute_error_std','nearest_train']
v=c.groupby(keys+['model_rank'])[cols].mean().reset_index()
aggregate(v,['model_rank'],folder,'prediction_quality')
save(c,folder,'injected_individuals')
for m in ['paired_terminal','terminal_summary','prediction_quality_overall']:
    assert (folder/(m+'.csv')).is_file()
for k in [1,2,3]:
    tests(v[v.model_rank==k],['parent_rate','generation_best','rank','rescues_P1','absolute_error_std','error_F_std'],
        scales,folder,'paired_quality_P'+str(k))
# Store the per-run underlying numerators and denominators, including late runs with few opportunities.
d=read(out/'frozen','states')
audit=dict(frozen_states=len(d)//3,origin_seeds=d[['SMD','run_no']].drop_duplicates().shape[0],
    matches_checked=(d.variant=='B1').sum(),largest_replay_endpoint_error=d.replay_max_error.max(),
    measured_full_runs=len(rt),upper_evaluations=int(rt.UFE.sum()),lower_evaluations=int(rt.LFE.sum()),
    total_raw_lower_evaluations=int(cand.raw_LFE.sum()),population_refinement_lower_evaluations=int(cand.refine_LFE.sum()),
    external_refinement_lower_evaluations=int(rt.LFE.sum()-cand.raw_LFE.sum()-cand.refine_LFE.sum()),
    frozen_true_evaluations=0)
import json
(out/'audit.json').write_text(json.dumps(audit,indent=2,default=float))
# Compare best surrogate values only on states where both policies supplied a point.
frozen=out/'frozen'
matrix=d.pivot(index=['SMD','run_no','source_generation'],columns='variant',values='p1_standard_F')
matched=[]
for ref,var in combinations(scales,2):
    diff=(matrix[var]-matrix[ref]).dropna().groupby(['SMD','run_no']).agg(['mean','count']).reset_index()
    for smd,g in diff.groupby('SMD'):
        matched.append(dict(SMD=smd,variant=var,reference=ref,runs=len(g),matched_states=g['count'].sum(),
            mean_paired_F_difference=g['mean'].mean(),p=signed_rank(g['mean'])))
matched=pd.DataFrame(matched);matched['p_holm']=matched.groupby('SMD').p.transform(holm)
save(matched,frozen,'paired_best_F_common_states')
