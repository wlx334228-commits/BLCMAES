"""Offline analysis of runSMDI10/exportI10. Statistical unit = matched run."""
import sys
from pathlib import Path
import numpy as np
import pandas as pd
base=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(base/'joint_weight_study'))
from analyse import signed,transform,holm
out=base/'results_i10'
def save(x,name):
    x.to_csv(out/(name+'.csv'),index=False,encoding='utf-8-sig',float_format='%.15g')
r,g,m,b,p,a=[pd.read_csv(out/(f+'.csv')) for f in ('runs','generations','models','splits','points','archive')]
K=['SMD','run','seed']
G=K+['generation']
assert len(r)==640 and r.groupby(['SMD','variant']).size().eq(20).all() and (r.seed==20*(r.SMD-1)+r.run).all()
assert not r.duplicated(['seed','variant']).any() and r.TFE.eq(r.UFE+r.LFE).all()
metrics=['upper_error','lower_error','UFE','LFE','TFE']
assert np.isfinite(r[metrics]).all().all()
old=pd.read_csv(base/'results_i7/runs.csv')
check=r.merge(old,on=K+['variant'],validate='1:1')
assert len(check)==480
np.testing.assert_allclose(check[[k+'_x' for k in metrics]],check[[k+'_y' for k in metrics]],rtol=1e-10,atol=0)
by=r.groupby(['SMD','variant'])
summary=by[metrics+['seconds']].median().join((by[metrics].quantile(.75)-by[metrics].quantile(.25)).add_suffix('_IQR'))
summary=summary.join(by.termination.value_counts().unstack(fill_value=0))
save(summary.reset_index(),'summary')
tests=[]
for s,z in r.groupby('SMD'):
    for metric in metrics:
        w=z.pivot(index='seed',columns='variant',values=metric)
        for ref in ('A0','A1','I7'):
            raw=w.I10-w[ref];v=transform(w,metric)
            tests.append([s,metric,ref,(raw<0).sum(),(raw==0).sum(),(raw>0).sum(),raw.median(),*signed(v.I10-v[ref]),signed(raw)[-1]])
t=pd.DataFrame(tests,columns=['SMD','metric','ref','wins','ties','losses','median_paired_change','pairs','nonzero','median_test_change','rank_biserial','p','p_original_scale'])
for col in ['p','p_original_scale']:
    t[col+'_holm']=t.groupby(['ref','metric'])[col].transform(holm)
t['result']=np.where(t.p_holm>=.05,'=',np.where(t.rank_biserial<0,'+','-'))
save(t,'wilcoxon')
print(t[t.result!='='][['SMD','metric','ref','wins','losses','p_holm','result']].to_string(index=False))
assert (b.total==b.left+b.right).all() and b[['left','right']].min().min()>=12
np.testing.assert_allclose(b.balance,b[['left','right']].min(axis=1)/b[['left','right']].max(axis=1))
assert (g.active<=8).all() and (g.chosen_next<=4).all() and g.next_active.eq(g.active+g.splits).all()
assert g.groupby(K).chosen_next.shift().fillna(0).eq(g.injected).all()
assert (g.groupby(K).next_active.shift().fillna(1)==g.active).all()
assert len(p)==g.injected.sum() and len(b)==g.splits.sum() and len(a[a.slot<=8])==8*len(g)
assert not a.duplicated(G+['slot']).any()
assert (m.created<m.generation).all() and (m.trained<=m.available).all()
# Infer the configured warm-up from exported region records.
start=int(m.generation.min())
g=g[(g.generation>=start)&g.has_next.eq(1)].copy()
m=m[m.has_next==1].copy()
assert len(m)==g.active.sum() and len(p)==m.chosen.sum()
g['progress']=g.groupby(K).cumcount()/g.groupby(K).generation.transform('size')
g['stage']=np.select([g.progress<1/3,g.progress<2/3],['early','middle'],default='late')
g['multi']=g.chosen_next>=2
g['sustained']=g.multi & g.groupby(K).multi.shift(fill_value=False)
for j in range(5):g['count'+str(j)]=g.chosen_next.eq(j)
m=m.merge(g[G+['stage']],on=G,validate='many_to_one')
m['short']=m.available<12
m['below40']=m.trained<40
m['unstable']=m.reason.isin(['ill_conditioned_design','rank_deficient_design','ill_conditioned_hessian','degenerate_scale'])
m['outside']=m.reason.eq('outside_or_on_region')
m['invalid']=m.valid.eq(0)
m['no_new_samples']=m.groupby(K+['region']).available.diff().eq(0)
m['outside_leaf']=m.reason.eq('outside_or_on_region')
m['duplicate']=m.split_reason.eq('duplicate')
m['bad_curvature']=m.reason.eq('hessian_not_negative_definite')
m['source_generation']=m.generation
p['source_generation']=p.generation-1
p=p.merge(m.loc[m.chosen==1,K+['source_generation','region','scale','outside_leaf','no_new_samples','stage','trained','x1','x2']],on=K+['source_generation','region'],suffixes=('','_source'),validate='one_to_one')
np.testing.assert_allclose(p[['x1','x2']],p[['x1_source','x2_source']])
p['top_half']=p['rank']<=4;p['first']=p['rank']==1
p['repeated_from_last']=((p.groupby(K+['region']).generation.diff()==1)&(np.hypot(p.groupby(K+['region']).x1.diff(),p.groupby(K+['region']).x2.diff())<=.01*p.scale))
p['bias']=p.pred_UF-p.UF
save(p,'evaluated_predictions')
# Stale means the region had no new samples. Repetition compares physical
# displacement to the current common radius, not absolute coordinates.
q=p.groupby(G).agg(best_rank=('rank','min'),top_count=('top_half','sum'),first_count=('first','sum')).reset_index()
q.generation-=1
g=g.merge(q,on=G,how='left',validate='one_to_one')
g['two_top']=g.top_count.ge(2)
assert m.no_new_samples.eq(m.paused.astype(bool)).all()
assert (m.loc[m.paused==1,['trained','chosen','valid']]==0).all().all()
tr=pd.read_csv(out/'trials.csv').query('has_next==1').copy()
tr['eligible']=tr[['left','right']].min(axis=1)>=12
tr['n']=tr.left_valid+tr.right_valid
tr['best']=tr[['left_UF','right_UF']].where(tr[['left_valid','right_valid']].to_numpy()==1).max(axis=1)
tr['average']=tr[['left_UF','right_UF']].where(tr[['left_valid','right_valid']].to_numpy()==1).mean(axis=1)
assert (tr[~tr.eligible].n==0).all()
H=G+['region']
best=tr.sort_values(['n','best','average','axis'],ascending=[False,False,False,True]).drop_duplicates(H)
assert best.chosen_axis.eq(best.axis.where(best.n>0,0)).all()
assert tr.selected.sum()==g.splits.sum()
best['failed']=best.n.eq(0)
best['reason']=np.select([best.n.gt(0),best.eligible | best.set_index(H).index.isin(tr[tr.eligible].set_index(H).index)],['split','no_valid_child'],default='too_few_samples')
save(best,'split_decisions')
tr['dual']=tr.n.eq(2);tr['single']=tr.n.eq(1)
tg=tr.groupby(G).agg(directions=('axis','size'),eligible=('eligible','sum'),dual=('dual','sum'),single=('single','sum'))
g=g.merge(tg.reset_index(),on=G,how='left').fillna({k:0 for k in tg.columns})
assert (g.trial_fits==2*g.eligible).all()
kids=tr[tr.selected==1].copy()
kids['generation']+=1
kids=kids.rename(columns={'region':'source'}).melt(id_vars=G+['source','n'],value_vars=['child1','child2'],value_name='region')
kids=kids.merge(m[H+['valid','chosen','reason','created','paused']],on=H,how='left',validate='one_to_one')
assert kids.paused.dropna().eq(0).all()
save(kids,'next_children')
pairs=kids.groupby(G+['source']).valid.agg(['count','sum']).query('count==2')
print('trial',len(tr),tr.eligible.sum(),tr.n.value_counts().to_dict(),best.reason.value_counts().to_dict(),len(pairs),pairs['sum'].value_counts().to_dict())
print('formal',len(m),m.paused.sum(),g.trial_fits.sum(),g.trial_seconds.sum(),g.fit_seconds.sum())
save(g,'opportunities')
# All simultaneous valid candidates, including any that were later discarded.
x=m.loc[m.valid==1,G+['region','x1','x2','scale','chosen']]
z=x.merge(x,on=G,suffixes=('_a','_b'))
z=z[z.region_a<z.region_b].copy()
z['distance']=np.hypot(z.x1_a-z.x1_b,z.x2_a-z.x2_b)
z['normalized']=z.distance/z.scale_a.clip(lower=np.finfo(float).eps)
z['both_selected']=z.chosen_a*z.chosen_b
assert z[z.both_selected==1].normalized.gt(.01).all()
save(z,'distances')
def stats(columns):
    by=g.groupby(columns)
    q=by[['active','valid','chosen_next','multi','sustained','two_top','count0','count1','count2','count3','count4']].mean()
    q['opportunities']=by.size()
    q['split_count']=by.splits.sum()
    q['duplicate_per_valid']=by.duplicates.sum()/by.valid.sum().replace(0,np.nan)
    q['pause_count']=by.paused.sum()
    q=q.join(m[m.paused==0].groupby(columns)[['available','trained','fit','short','below40','unstable','outside','invalid','bad_curvature']].mean())
    q=q.join(p.groupby(columns)[['rank','top_half','first','parent','outside_leaf','no_new_samples','repeated_from_last']].mean())
    return q
runs=stats(K)
runs['skip']=m.groupby(K).paused.mean()
runs['trial_fits']=g.groupby(K).trial_fits.sum()
runs['formal_fits']=m[m.paused==0].groupby(K).size()
runs['both']=tr[tr.eligible].groupby(K).dual.mean()
runs['single']=tr[tr.eligible].groupby(K).single.mean()
runs['failed']=best.groupby(K).failed.mean()
runs['child_valid']=kids.groupby(K).valid.mean()
runs['both_next']=pairs['sum'].eq(2).groupby(level=[0,1,2]).mean()
save(runs.reset_index(),'diagnostic_runs')
sm=runs.groupby(level=0).mean()
save(sm.reset_index(),'diagnostic_summary')
st=stats(K+['stage'])
save(st.groupby(level=[0,3]).mean().reset_index(),'diagnostic_stages')
save(st.groupby(level=3).mean().reset_index(),'stages')
for col in ['reason','split_reason']:
    save(m.groupby(['SMD',col]).size().reset_index(name='count'),col+'_counts')
for col in ['priority','repeated_from_last']:
    q=p.groupby(K+[col])[['rank','top_half','first','parent']].mean().groupby(level=3).mean()
    q['runs']=p.groupby(col).seed.nunique();q['points']=p.groupby(col).size()
    save(q.reset_index(),'quality_by_'+col)
    print(col,q.round(4))
print('run means',runs.mean().round(5).to_dict())
print('opportunities',len(g),'models',len(m),'points',len(p),'repeat',p.repeated_from_last.sum())
print(sm[['chosen_next','multi','fit','invalid','top_half','first','outside_leaf']].round(3))
print(st.groupby(level=3)[['active','chosen_next','multi','top_half','first','outside_leaf','repeated_from_last']].mean().round(3).to_string())
print(m.reason.value_counts(),m.split_reason.value_counts())
# Follow actual siblings through the next decision and the following evaluation.
follow=kids.dropna(subset=['valid']).merge(p[['seed','source_generation','region','top_half','first']],left_on=['seed','generation','region'],right_on=['seed','source_generation','region'],how='left',validate='1:1')
assert follow.chosen.eq(follow.top_half.notna()).all()
f=follow.groupby(G+['source','n']).agg(valid=('valid','sum'),chosen=('chosen','sum'),top=('top_half','sum'),first=('first','sum'),children=('region','size')).reset_index()
assert f.children.eq(2).all()
save(f,'sibling_outcomes')
print(f.groupby('n').agg(count=('n','size'),both_valid=('valid',lambda x:sum(x==2)),both_injected=('chosen',lambda x:sum(x==2)),both_top=('top',lambda x:sum(x==2))))
