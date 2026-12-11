"""Run once per protocol after all seed exports exist. Each statistical unit is a seed."""
import argparse
from pathlib import Path
from functools import lru_cache

import numpy as np
import pandas as pd

VARIANTS = ['A0', 'G1', 'G2', 'D3', 'H1', 'H2']
PAIRS = [('H1','D3'), ('H2','D3'), ('H1','G1'), ('H2','G2'),
         ('H1','H2'), ('H1','A0'), ('H2','A0')]
METRICS = ['upper_error','lower_error','UFE','LFE','TFE','runtime_seconds']
ERRORS = METRICS[:2]
FLOOR = 1e-16
NODES = {'UFE':[250,500,1000,2500], 'LFE':[10000,20000,40000], 'TFE':[10000,20000,40000]}
KEY = ['SMD','seed','variant']


@lru_cache(maxsize=256)
def sign_counts(ranks):
    ways=np.zeros(sum(ranks)+1,dtype='int64')
    ways[0]=1
    for rank in ranks:
        ways[rank:]+=ways[:-rank].copy()
    return ways


def signed(d, right=False):
    v=d.dropna()
    if v.empty:return (0,0,np.nan,np.nan,np.nan)
    nz=v[v!=0]
    if nz.empty:return (len(v),0,0.,0.,1.)
    ranks=(nz.abs().rank()*2).round().astype(int)
    wins=ranks[nz>0].sum()
    dist=sign_counts(tuple(sorted(ranks)))
    greater=dist[wins:].sum()/2**len(nz)
    smaller=dist[:wins+1].sum()/2**len(nz)
    p=greater if right else min(1.,2*min(greater,smaller))
    return len(v),len(nz),v.median(),2*wins/ranks.sum()-1,p


def holm(p):
    x=p.fillna(1).to_numpy();order=np.argsort(x,kind='stable')
    q=np.empty(len(x));q[order]=np.minimum(1,np.maximum.accumulate(x[order]*np.arange(len(x),0,-1)))
    q[p.isna()]=np.nan
    return q


def transform(v,m,floor=FLOOR):
    return np.log10(v.clip(lower=floor)) if m in ERRORS else v


def inference(frame,keys,metrics,interactions=False):
    out=[];effects=[]
    for key,group in frame.groupby(keys):
        key=(key,) if not isinstance(key,tuple) else key
        for m in metrics:
            wide=group.pivot(index='seed',columns='variant',values=m).reindex(columns=VARIANTS)
            vals=transform(wide,m)
            for left,ref in PAIRS:
                out.append([*key,m,left,ref,*signed(vals[left]-vals[ref])])
            if interactions:
                for floor in ([FLOOR,1e-100] if m in ERRORS else [FLOOR]):
                    w=transform(wide,m,floor)
                    base=w.A0-w.D3
                    for left,ref in [('H1','G1'),('H2','G2')]:
                        gain=w[ref]-w[left]
                        effects.append([*key,m,floor,left,gain.median(),base.median(),*signed(gain-base,True)])
    stat=['pairs','nonzero','paired_median','rank_biserial','p_raw']
    t=pd.DataFrame(out,columns=[*keys,'metric','variant','reference',*stat])
    t['p_holm']=t.groupby(['SMD','metric']).p_raw.transform(holm)
    t['symbol']=np.select([t.p_holm.isna(),t.p_holm>.05,t.rank_biserial<0],['NA','=','+'],'-')
    e=pd.DataFrame(effects,columns=[*keys,'metric','floor','variant','median_injection_gain','median_I0',*stat])
    if not e.empty:
        e['p_holm']=e.groupby(['SMD','metric','floor']).p_raw.transform(holm)
    return t,e


def save(df,path):
    df.to_csv(path,index=False,float_format='%.15g')


def assemble(root,kind):
    parts=[]
    for s in range(1,9):
        for r in range(1,21):
            path=root/'tables'/f'SMD{s}_run{r:02d}'/(kind+'.csv')
            x=pd.read_csv(path)
            if 'SMD' not in x:x['SMD']=s
            if 'seed' not in x:x['seed']=20*(s-1)+r
            assert (x.SMD==s).all() and (x.seed==20*(s-1)+r).all()
            parts.append(x)
    return pd.concat(parts,ignore_index=True)


def run_stats(runs,out,mode):
    assert len(runs)==960 and not runs.duplicated(KEY).any() and (runs.groupby(['SMD','variant']).size()==20).all()
    assert (runs.TFE==runs.UFE+runs.LFE).all()
    if mode=='fixed':assert (runs.UFE==2500).all() and (runs.termination=='maximum_UFE').all()
    save(runs,out/'runs.csv')
    cols=['upper_error','lower_error','UFE','LFE','TFE','runtime_seconds']
    long=runs.melt(id_vars=['SMD','variant'],value_vars=cols,var_name='metric')
    stats=long.groupby(['SMD','variant','metric']).value.quantile([.25,.5,.75]).unstack()
    stats.columns=['q1','median','q3'];stats['IQR']=stats.q3-stats.q1
    save(stats.reset_index(),out/'median_iqr.csv')
    view=stats['median'].unstack('metric')[cols]
    for k in ['upper_success','lower_success','joint_success']:
        view[k]=runs.groupby(['SMD','variant'])[k].sum()
    view['stalls']=runs.assign(stall=runs.termination=='flat_progress').groupby(['SMD','variant']).stall.sum()
    save(view.reset_index(),out/'逐题终值.csv')
    t,e=inference(runs,['SMD'],METRICS,True)
    save(t,out/'wilcoxon.csv');save(e,out/'interaction.csv')
    raw=[]
    for s,g in runs.groupby('SMD'):
        for m in METRICS:
            w=transform(g.pivot(index='seed',columns='variant',values=m),m)
            row=pd.DataFrame({'I0':w.A0-w.D3,'I025':w.G1-w.H1,'I050':w.G2-w.H2})
            row['I025_minus_I0']=row.I025-row.I0;row['I050_minus_I0']=row.I050-row.I0
            raw.append(row.reset_index().assign(SMD=s,metric=m))
    save(pd.concat(raw),out/'injection_gains_by_seed.csv')
    save(runs.groupby(['SMD','variant','termination']).size().reset_index(name='count'),out/'termination.csv')
    save(t.groupby(['variant','reference','metric','symbol']).size().unstack(fill_value=0).reset_index(),out/'sign_counts.csv')


def contributions(root,out,early):
    x=assemble(root,'generations')
    ref=x[(x.variant.isin(['D3','H1','H2'])) & (x.generation>10) & (x.updated==1)].copy()
    masks={'all_updates_after_start':ref.index==ref.index,'two_injected':ref.injected==2,
           'both_selected':ref.selected==2,'both_without_first':ref.both_not_first==1}
    cols=['pred_weight','normal_weight','pred_projection2','normal_projection2','pred_projection5','normal_projection5',
          'pred_length2','pred_length5','move_length2','move_length5','angle_pred_pair2','angle_pred_pair5',
          'valid_move2','valid_move5','both_not_first','rank34_pair','selected_none','selected_one','selected_both']
    for n,k in [('none',0),('one',1),('both',2)]:ref['selected_'+n]=(ref.selected==k).astype(float)
    for h in [1,3,5]:
        f='future'+str(h);ref['improved'+str(h)]=(ref[f]>0).where(ref[f].notna()).astype(float)
        cols.extend([f,'improved'+str(h)])
    rows=[]
    for label,mask in masks.items():
        z=ref[mask].groupby(KEY);means=z[cols].mean();means['generation_count']=z.size()
        for c in ['pred_projection2','pred_projection5','improved1','improved3','improved5']:
            means[c+'_n']=z[c].count()
        rows.append(means.reset_index().assign(subset=label))
    a=pd.concat(rows);save(a,out/'joint_by_run.csv')
    save(a.groupby(['SMD','variant','subset'])[cols].median().reset_index(),out/'joint_by_problem.csv')
    save(a.groupby(['variant','subset'])[cols].median().reset_index(),out/'joint_overall.csv')
    pp=assemble(root,'predictions')
    pp=pp[(pp.injected==1)&(pp.updated==1)].copy()
    for rank in [1,3,4]:pp['rank'+str(rank)]=(pp.selection_rank==rank).astype(float)
    by=pp.groupby(KEY+['component'])[['is_parent','rank1','rank3','rank4','weight','raw_UF','raw_LF']].mean().reset_index()
    save(by,out/'prediction_ranks_by_run.csv')
    save(by.groupby(['SMD','variant','component']).median(numeric_only=True).drop(columns='seed').reset_index(),out/'prediction_ranks_by_problem.csv')
    if early:
        fr=assemble(root,'frozen')
        both=fr[fr.both_not_first==1]
        measures=['pred_weight','normal_weight','pred_projection2','pred_projection5','normal_projection2','normal_projection5',
            'length2','length5','distance_from_original2','distance_from_original5','angle_from_original2','angle_from_original5',
            'distance_from_H1_2','distance_from_H1_5','angle_from_H1_2','angle_from_H1_5']
        rows=[]
        for label,sub in [('all_updates',fr),('two_injected',fr[fr.injected==2]),('both_without_first',both)]:
            gr=sub.groupby(['SMD','seed','alpha'])
            d=gr[measures].mean();d['states']=gr.size()
            rows.append(d.reset_index().assign(subset=label))
        per=pd.concat(rows)
        save(per,out/'frozen_by_run.csv')
        save(per.groupby(['alpha','subset'])[measures].median().reset_index(),out/'frozen_overall.csv')
        save(per.groupby(['SMD','alpha','subset'])[measures].median().reset_index(),out/'frozen_by_problem.csv')
        for dim in [2,5]:
            good=ref['valid_move'+str(dim)]==1
            residual=abs(ref.loc[good,'pred_projection'+str(dim)]+ref.loc[good,'normal_projection'+str(dim)]-1)
            assert residual.quantile(.99)<1e-7


def budgets(root,out,fixed):
    curve=assemble(root,'convergence'); records=[]
    for (s,seed,v),g in curve.groupby(KEY):
        g=g.sort_values('generation');errors=g[ERRORS].to_numpy()
        for budget,nodes in NODES.items():
            dense=np.geomspace(10 if budget=='UFE' else 1000,2500 if budget=='UFE' else 150000,70).round().astype(int)
            grid=np.union1d(nodes,dense)
            used=g[budget].to_numpy();assert np.all(np.diff(used)>0)
            ix=used.searchsorted(grid,side='right')-1
            keep=(ix>=0)&(grid<=used[-1])
            for b,i in zip(grid[keep],ix[keep]):
                records.append([s,seed,v,budget,b,used[i],errors[i,0],errors[i,1]])
    d=pd.DataFrame(records,columns=[*KEY,'budget','checkpoint','last_observed',*ERRORS])
    keys=['SMD','budget','checkpoint']
    gr=d.groupby(keys+['variant']);n=gr.size();summary=gr[ERRORS].median();summary['observed']=n
    save(summary.reset_index(),out/'convergence.csv')
    if fixed:
        named=pd.concat([d[(d.budget==k)&d.checkpoint.isin(nodes)] for k,nodes in NODES.items()])
        # Budget inference uses only seeds observed for all six methods at that node.
        size=named.groupby(keys+['seed']).variant.transform('nunique');matched=named[size==6]
        save(matched,out/'matched_checkpoints.csv')
        t,inter=inference(matched,keys,ERRORS,True)
        save(inter,out/'checkpoint_interactions.csv')
        save(t,out/'checkpoint_tests.csv')
        g=matched.groupby(keys+['variant'])
        md=g[ERRORS].median();md['pairs']=g.size()
        for m in ERRORS:md[m+'_at_floor_fraction']=g[m].apply(lambda x:(x<=FLOOR).mean())
        save(md.reset_index(),out/'matched_budget_medians.csv')
        for s in range(1,9):
            assert len(matched[(matched.SMD==s)&(matched.budget=='UFE')&(matched.checkpoint==2500)])==120


if __name__=='__main__':
    parser=argparse.ArgumentParser();parser.add_argument('directory',type=Path)
    root=parser.parse_args().directory;mode=root.name;assert mode in ('early','fixed')
    out=root/'analysis';out.mkdir(exist_ok=True)
    run_stats(assemble(root,'runs'),out,mode)
    contributions(root,out,mode=='early')
    budgets(root,out,mode=='fixed')
