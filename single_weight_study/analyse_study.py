"""Matched-cap mechanism contrasts, using the previous study's exact signed-rank test."""
from pathlib import Path
import sys
import numpy as np
import pandas as pd
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'joint_weight_study'))
from analyse import signed, holm, assemble, transform, NODES, METRICS, ERRORS, KEY, save

FAMILIES={
 'same_weight':[('D3','D1'),('D3','D2'),('H1','H3'),('H1','H5'),('H2','H4'),('H2','H6')],
 'weight_change':[('H3','D1'),('H4','D1'),('H5','D2'),('H6','D2'),('H1','D3'),('H2','D3')],
 'injection':[('H1','G1'),('H3','G1'),('H5','G1'),('H2','G2'),('H4','G2'),('H6','G2')]}
VARIANTS=['A0','G1','G2','D1','D2','D3','H1','H2','H3','H4','H5','H6']

def tests(data,keys,metrics,out,prefix):
    direct=[];inter=[];raw=[]
    for key,g in data.groupby(keys):
        key=key if isinstance(key,tuple) else (key,)
        for m in metrics:
            w=transform(g.pivot(index='seed',columns='variant',values=m),m)
            assert w.notna().all().all() and len(w)>0
            for family,pairs in FAMILIES.items():
                for v,ref in pairs:
                    direct.append([*key,m,family,v,ref,*signed(w[v]-w[ref])])
            for sampling,base,v1,v2 in [('nearest','D1','H3','H4'),('coverage','D2','H5','H6')]:
                i0=w[base]-w.D3
                for h,other in [('H1',v1),('H2',v2)]:
                    gain=w[other]-w[h];d=gain-i0
                    inter.append([*key,m,sampling,h,gain.median(),i0.median(),*signed(d,True)])
                    raw.extend([*key,m,sampling,h,seed,i0[seed],gain[seed],x] for seed,x in d.items())
    cols=['pairs','nonzero','paired_median','rank_biserial','p_raw']
    t=pd.DataFrame(direct,columns=[*keys,'metric','family','variant','ref',*cols])
    t['p_holm']=t.groupby(['SMD','metric','family']).p_raw.transform(holm)
    t['symbol']=np.where(t.p_holm>.05,'=',np.where(t.rank_biserial<0,'+','-'))
    save(t,out/(prefix+'_tests.csv'))
    save(t.groupby(['metric','family','variant','ref','symbol']).size().unstack(fill_value=0).reset_index(),out/(prefix+'_counts.csv'))
    i=pd.DataFrame(inter,columns=[*keys,'metric','baseline','variant','median_gain','median_gain0',*cols])
    i['p_holm']=i.groupby(['SMD','metric']).p_raw.transform(holm)
    save(i,out/(prefix+'_interactions.csv'))
    save(pd.DataFrame(raw,columns=[*keys,'metric','baseline','variant','seed','gain0','gain_alpha','gain_difference']),out/(prefix+'_interaction_seeds.csv'))

def budget(curves,out,fixed):
    rows=[]
    for (s,seed,v),g in curves.groupby(KEY):
        for axis,nodes in NODES.items():
            grid=np.union1d(nodes,np.geomspace(10 if axis=='UFE' else 1000,2500 if axis=='UFE' else 150000,70).round().astype(int))
            used=g[axis].to_numpy();assert np.all(np.diff(used)>0)
            ix=used.searchsorted(grid,side='right')-1
            ok=(ix>=0)&(grid<=used[-1])
            errors=g[ERRORS].to_numpy()
            rows.extend([s,seed,v,axis,b,used[j],*errors[j]] for b,j in zip(grid[ok],ix[ok]))
    b=pd.DataFrame(rows,columns=[*KEY,'budget','checkpoint','observed_budget',*ERRORS])
    keys=['SMD','budget','checkpoint']
    gs=b.groupby(keys+['variant'])
    tab=gs[ERRORS].median();tab['observed']=gs.size();save(tab.reset_index(),out/'convergence.csv')
    if fixed:
        n=pd.concat([b[(b.budget==k)&b.checkpoint.isin(nodes)] for k,nodes in NODES.items()])
        n=n[n.groupby(keys+['seed']).variant.transform('size')==12]
        assert n.groupby(keys).ngroups==80
        save(n,out/'matched_checkpoints.csv');tests(n,keys,ERRORS,out,'budget')
        save(n.groupby(keys+['variant'])[ERRORS].median().reset_index(),out/'budget_medians.csv')

def diagnostics(root,out):
    gen=assemble(root,'generations')
    x=gen[(gen.updated==1)&(gen.generation>10)&~gen.variant.isin(['A0','G1','G2'])].copy()
    fields=['pred_weight','normal_weight','pred_projection2','pred_projection5','normal_projection2','normal_projection5','pred_length2','pred_length5','distance2','distance5','direction_angle2','direction_angle5','both_not_first']
    for k in range(3):
        for c in ['selected','injected']:
            tag=c+str(k);x[tag]=x[c].eq(k);fields.append(tag)
    for h in [1,3,5]:
        tag='future'+str(h);name='improved'+str(h);x[name]=x[tag].gt(0).where(x[tag].notna())
        x[name]=x[name].astype(float);fields.extend([tag,name])
    rows=[]
    for subset,g in [('all',x),('two_injected',x[x.injected==2]),('both_selected',x[x.selected==2])]:
        by=g.groupby(KEY);q=by[fields].mean();q['generations']=by.size()
        for col in ['pred_projection2','pred_projection5','future1','future3','future5']:q[col+'_n']=by[col].count()
        rows.append(q.reset_index().assign(subset=subset))
    q=pd.concat(rows);save(q,out/'contributions_by_seed.csv')
    save(q.groupby(['SMD','variant','subset'])[fields].median().reset_index(),out/'contributions_by_problem.csv')
    save(q.groupby(['variant','subset'])[fields].median().reset_index(),out/'contributions_overall.csv')
    p=assemble(root,'predictions')
    p['abs_error_F']=p.error_F.abs();p['parent']=p.weight.gt(0).where(p.weight.notna()).astype(float)
    fields=['raw_UF','raw_LF','error_F','abs_error_F','parent','selection_rank','weight']
    by=p.groupby(KEY+['model','model_rank'])[fields].mean()
    save(by.reset_index(),out/'candidate_quality_by_seed.csv')
    save(by.groupby(['SMD','variant','model','model_rank']).median().reset_index(),out/'candidate_quality_by_problem.csv')

def main(root):
    out=root/'analysis';out.mkdir(exist_ok=True)
    r=assemble(root,'runs');assert len(r)==1920 and set(r.variant)==set(VARIANTS) and not r.duplicated(KEY).any()
    assert (r.seed==20*(r.SMD-1)+r.run_no).all() and (r.groupby(['SMD','variant']).size()==20).all() and (r.TFE==r.UFE+r.LFE).all()
    fixed=root.name=='fixed'
    if fixed:assert r.UFE.eq(2500).all() and r.termination.eq('maximum_UFE').all()
    save(r,out/'runs.csv')
    by=r.groupby(['SMD','variant']);cols=METRICS+['fit_seconds','search_seconds','descent_seconds','surrogate_evals','descents']
    z=by[cols].median();z=z.join((by[cols].quantile(.75)-by[cols].quantile(.25)).add_suffix('_IQR'))
    z=z.join(by[['upper_success','lower_success','joint_success']].sum());z['stalls']=r.termination.eq('flat_progress').groupby([r.SMD,r.variant]).sum()
    z=z.reset_index();save(z,out/'逐题终值.csv')
    for group,vs in [('025',['H1','H3','H5','D3','G1','A0']),('050',['H2','H4','H6','D3','G2','A0'])]:
        a=z[z.variant.isin(vs)].copy();a['nearest']=a.variant.isin(['H1','H2','H3','H4','D3'])
        a['coverage']=a.variant.isin(['H1','H2','H5','H6','D3']);a['alpha']=a.variant.map(r.groupby('variant').alpha.first())
        save(a,out/('ablation_'+group+'.csv'))
    tests(r,['SMD'],METRICS,out,'terminal')
    diagnostics(root,out);budget(assemble(root,'convergence'),out,fixed)

if __name__=='__main__':main(Path(sys.argv[1]))
