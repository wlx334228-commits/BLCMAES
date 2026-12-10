"""Run-level inference and observed-budget trajectory summaries for the weight study."""
import sys
from itertools import combinations
from pathlib import Path
import numpy as np
import pandas as pd

root = Path(sys.argv[1])
out = root / 'analysis'
out.mkdir(exist_ok=True)
variants = ['A0','G1','G2','G3','G4']
metrics = ['upper_error','lower_error','UFE','LFE','TFE','runtime_seconds']
ids = ['SMD','variant','run_no']
def load(name):
    return pd.concat([pd.read_csv(root/f'{name}_SMD{i}.csv') for i in range(1,9)],ignore_index=True)
def save(frame,name):
    frame.to_csv(out/(name+'.csv'),index=False,float_format='%.15g')

def signed_rank(d):
    d = d.dropna()
    v = d[d!=0]
    if not len(d):return np.nan,np.nan
    if not len(v):return 1.,0.
    ranks = (2*v.abs().rank()).round().astype(int)
    pos = ranks[v>0].sum()
    total = ranks.sum()
    counts = np.zeros(total+1,dtype=np.int64)
    counts[0]=1
    for r in ranks:counts[r:]+=counts[:-r].copy()
    p=min(1.,2*min(counts[:pos+1].sum(),counts[pos:].sum())/2**len(v))
    return p,2*pos/total-1

def holm(p):
    # Keep the original 10-hypothesis family when a subset has no available pairs.
    order=np.argsort(p.fillna(1).to_numpy(),kind='stable')
    q=np.empty(len(p))
    q[order]=np.minimum(1,np.maximum.accumulate(p.fillna(1).to_numpy()[order]*(len(p)-np.arange(len(p)))))
    q[p.isna()]=np.nan
    return q

runs=load('runs')
assert len(runs)==800 and not runs.duplicated(ids).any()
assert (runs.groupby(['SMD','variant']).size()==20).all() and (runs.seed==(runs.SMD-1)*20+runs.run_no).all()
assert (runs.TFE==runs.UFE+runs.LFE).all()
save(runs,'runs')
summary=[]; wide=[]
for (s,v),group in runs.groupby(['SMD','variant']):
    row={'问题':f'SMD{s}','版本':v}
    for m,label in zip(metrics,['上层误差','下层误差','UFE','LFE','TFE','耗时（秒）']):
        q1,med,q3=group[m].quantile([.25,.5,.75])
        summary.append([s,v,m,med,q1,q3,q3-q1])
        fmt='.3e' if 'error' in m else ('.3f' if m=='runtime_seconds' else ',.1f')
        row[label]=f'{med:{fmt}} ({q3-q1:{fmt}})'
    for k,n in [('upper_success','上层达标'),('lower_success','下层达标'),('joint_success','联合达标')]:row[n]=f'{group[k].sum()}/20'
    wide.append(row)
save(pd.DataFrame(summary,columns=['SMD','variant','metric','median','q1','q3','IQR']),'summary')
save(pd.DataFrame(wide),'逐题精度与评价次数')
tests=[]
for s,group in runs.groupby('SMD'):
    for ref,v in combinations(variants,2):
        a=group[group.variant==v].set_index('seed');b=group[group.variant==ref].set_index('seed')
        both=(a.joint_success==1)&(b.joint_success==1)
        for sample,idx in [('all',a.index),('both_success',both[both].index)]:
            for m in metrics:
                d=a.loc[idx,m]-b.loc[idx,m];p,effect=signed_rank(d)
                tests.append([s,v,ref,sample,m,len(d),sum(d!=0),d.median(),p,effect])
df=pd.DataFrame(tests,columns=['SMD','variant','reference','sample','metric','n','nonzero','median_diff','p_raw','rank_biserial'])
df['p_holm']=df.groupby(['SMD','sample','metric']).p_raw.transform(holm)
df['symbol']=np.select([df.p_holm.isna(),df.p_holm>.05,df.rank_biserial<0],['NA','=','+'],'-')
save(df,'wilcoxon_holm')
save(df.groupby(['sample','variant','reference','metric','symbol']).size().unstack(fill_value=0).reset_index(),'significance_counts')
save(runs.groupby(['SMD','variant','termination_reason']).size().rename('count').reset_index(),'stopping')
gh=load('generations')
assert len(gh)==runs.generations.sum()
ranks=load('parents')
assert len(ranks)==4*gh.updated.sum()
for h in [1,3,5]:gh['improved'+str(h)]=gh['future_gain'+str(h)].gt(0).where(gh['future_gain'+str(h)].notna()).astype(float)
gh['turn_over90']=gh.upper_angle.gt(90).where(gh.upper_angle.notna()).astype(float)
# Only observed generations, retrospectively divide each run's own UFE span in thirds.
gh['stage']=gh.groupby(ids).UFE.transform(lambda x:np.minimum(3,1+np.floor(3*(x-x.iloc[0])/(x.iloc[-1]-x.iloc[0])))).astype(int)
cols=['upper_angle','joint_angle','turn_over90','rank34_share','rank34_projection','sigma_before','upper_diversity','joint_diversity','joint_step','upper_step','cond_after','upper_cond','current_gain','future_gain1','future_gain3','future_gain5','improved1','improved3','improved5']
for suffix,keys in [('all',ids),('stage',ids+['stage'])]:
    within=gh.groupby(keys)[cols].median().reset_index()
    for col in ['turn_over90','improved1','improved3','improved5']:within[col]=gh.groupby(keys)[col].mean().values
    save(within,'diagnostics_run_'+suffix)
    save(within.groupby([k for k in keys if k!='run_no'])[cols].median().reset_index(),'diagnostics_problem_'+suffix)
    save(within.groupby([k for k in keys if k not in ('SMD','run_no')])[cols].median().reset_index(),'diagnostics_overall_'+suffix)
# Common-budget curves, no extrapolation after a run ends.
curves=[]
for (s,v),group in gh.groupby(['SMD','variant']):
    for budget in ['UFE','LFE','TFE']:
        problem=gh[gh.SMD==s][budget]
        grid=np.unique(np.geomspace(problem.min(),problem.max(),120).round().astype(int))
        vals=[]
        for _,rg in group.groupby('run_no'):
            b=rg[budget].to_numpy();ix=np.searchsorted(b,grid,side='right')-1
            valid=(ix>=0)&(grid<=b[-1])
            y=np.full((len(grid),2),np.nan);y[valid]=rg[['upper_error','lower_error']].to_numpy()[ix[valid]];vals.append(y)
        vals=np.array(vals)
        for j,c in enumerate(grid):
            x=vals[:,j,:];x=x[np.isfinite(x[:,0])]
            if len(x):curves.append([s,v,budget,c,len(x),*np.median(x,axis=0)])
save(pd.DataFrame(curves,columns=['SMD','variant','budget','checkpoint','n_observed','upper_error','lower_error']),'convergence')
state=pd.read_csv(out/'diagnostics_run_all.csv')
state_tests=[]
for s,group in state.groupby('SMD'):
    for ref,v in combinations(variants,2):
        a=group[group.variant==v].set_index('run_no')
        b=group[group.variant==ref].set_index('run_no')
        for m in ['upper_angle','turn_over90','rank34_share','rank34_projection','improved1','improved3','improved5']:
            d=(a[m]-b[m]).dropna()
            p,eff=signed_rank(d);state_tests.append([s,v,ref,m,len(d),d.median(),p,eff])
t=pd.DataFrame(state_tests,columns=['SMD','variant','reference','metric','n','median_difference','p_raw','rank_biserial'])
t['p_holm']=t.groupby(['SMD','metric']).p_raw.transform(holm)
save(t,'diagnostic_signed_rank')

# Secondary paired tests for the two binary outcomes. Each pooled contrast
# still pairs on problem and seed; the eight problems have equal weight.
from math import comb
binary=[]
counts=runs.assign(stalled=runs.termination_reason.eq('flat_progress'))
scopes=[(str(s),g) for s,g in counts.groupby('SMD')]+[('eight_problems_equal_weight',counts)]
for scope,group in scopes:
    for ref,v in combinations(variants,2):
        a=group[group.variant.eq(v)].set_index(['SMD','seed']).sort_index()
        b=group[group.variant.eq(ref)].set_index(['SMD','seed']).sort_index()
        assert a.index.equals(b.index)
        for m in ['joint_success','stalled']:
            up=((a[m]==1)&(b[m]==0)).sum()
            down=((a[m]==0)&(b[m]==1)).sum()
            n=int(up+down)
            p=min(1.,2*sum(comb(n,j) for j in range(int(min(up,down))+1))/2**n)
            binary.append([scope,v,ref,m,len(a),up,down,p])
bin_tests=pd.DataFrame(binary,columns=['scope','variant','reference','metric','pairs','left_only','right_only','p_raw'])
bin_tests['p_holm']=bin_tests.groupby(['scope','metric']).p_raw.transform(holm)
save(bin_tests,'binary_mcnemar')
