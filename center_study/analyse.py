"""Local center diagnostics. Run with the new result directory as the sole argument."""
import sys
from pathlib import Path
import numpy as np
import pandas as pd

out=Path(sys.argv[1]).resolve()
old=out.parent.parent/'results_cooperative_rbf'/'SMD1_2_3_4_5_6_7_8_20runs'
names=['A0','A1','C1','C2','D1','D3','D4','E1','E2']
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

multi=out.parent.parent/'results_cooperative_rbf_multipoint'/old.name
controls=pd.read_csv(multi/'runs.csv')
r=pd.concat([controls[controls.variant.isin(names[:-2])],read('runs')],ignore_index=True)
r['TFE']=r.UFE+r.LFE
assert len(r)==1440 and not r.duplicated(['SMD','seed','variant']).any()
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
    contrasts=[('E1','D1'),('E2','D3'),('E2','D1'),('E2','E1')]
    contrasts += [(v,b) for v in ['E1','E2'] for b in ['A0','A1','C1','C2','D4']]
    for test,name in contrasts:
        d4=g[g.variant==test].set_index('seed').sort_index()
        b=g[g.variant==name].set_index('seed').sort_index()
        assert d4.index.equals(b.index)
        for subset,ix in [('all',np.ones(20,bool)),('both_success',(d4.joint_success*b.joint_success).astype(bool))]:
            for m in metrics:
                diff=(d4[m]-b[m])[ix]
                p,e=signedrank(diff) if len(diff) else (np.nan,np.nan)
                tests.append([smd,test,name,subset,m,len(diff),sum(diff!=0),diff.median(),e,p])
save(pd.DataFrame(rows,columns=['SMD','variant','metric','median','q1','q3','IQR']),'summary')
w=pd.DataFrame(wide).rename(columns={'upper_error':'上层误差','lower_error':'下层误差','runtime_seconds':'耗时_秒','upper_success':'上层达标数','lower_success':'下层达标数','joint_success':'联合达标数'})
save(w,'逐问题终值')
t=pd.DataFrame(tests,columns=['SMD','variant','reference','subset','metric','n_pairs','nonzero','median_difference','rank_biserial','p_raw'])
t['p_holm']=t.groupby(['SMD','subset','metric']).p_raw.transform(holm)
t['result']=np.select([t.p_holm.isna(),t.p_holm.ge(.05),t.rank_biserial.lt(0)],['无配对','无显著差异','显著更优'],'显著更差')
t['timing_descriptive_only']=t.metric.eq('runtime_seconds')
save(t,'wilcoxon_holm')
save(r.groupby(['SMD','variant','termination_reason','joint_success']).size().rename('runs').reset_index(),'termination')
g=read('generations')
z=read('centers')
p=read('points')
m=read('models')
keys=rid+['variant','source_generation']
assert z.injected.sum()==len(p) and not z.duplicated(keys).any()
assert (z.query("variant=='E2'").duplicate.dropna().isin([0,1])).all()
assert np.allclose(z.distance/z.mean_radius,z.relative_distance)
save(z,'centers');save(p,'points')
for frame,group,values,label in [
    (z,[],['distance','relative_distance','mean_radius','best_radius','radius_ratio','overlap','iou','point_gap','best_in_mean','mean_in_best','duplicate','injected'],'geometry'),
    (p,['source','model_rank'],['UF','LF','RF','rank','weight','parent','winner','abs_error_F','error_F','distance_center','distance_mean'],'quality'),
    (m,['source'],['fit_valid','distinct','outputs','injected','selection_seconds','fit_seconds','search_seconds','evaluations'],'models')]:
    by=['variant','stage']+group
    groupdata=staged(frame).groupby(rid+by)
    summarize_runs(groupdata[values].mean().join(groupdata.size().rename('events')).reset_index(),by,values,label)
dual=p[p.variant=='E2']
pair=dual[dual.source=='mean'].merge(dual[dual.source=='best'],on=keys+['stage'],suffixes=('_mean','_best'),validate='one_to_one')
pair['best_wins']=pair.UF_best>pair.UF_mean
pair['best_only']=((pair.parent_best==1)&(pair.parent_mean==0)).astype(float).where(pair.parent_best.notna())
pair['mean_only']=((pair.parent_best==0)&(pair.parent_mean==1)).astype(float).where(pair.parent_best.notna())
cols=['best_wins','best_only','mean_only']
summarize_runs(staged(pair).groupby(rid+['stage'])[cols].mean().reset_index(),['stage'],cols,'paired_points')
budget=['UFE','LFE','TFE'];curvecols=['SMD','variant','seed','generation','UFE','LFE','upper_error','lower_error']
cg=pd.concat([g[curvecols],read('generations',old,curvecols),read('generations',multi,curvecols)],ignore_index=True);cg=cg[cg.variant.isin(names)].copy();cg['TFE']=cg.UFE+cg.LFE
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
# Summarize the observed generations with both models active on the same archive.
z=read('centers')
z2=z[z.variant.eq('E2')].copy()
z2['different_samples']=z2.overlap.lt(1)
z2['different_points']=z2.point_gap.gt(.01).where(z2.point_gap.notna())
z2['near_identical_regions']=z2.iou.ge(.9)
cols=['different_samples','different_points','near_identical_regions']
summarize_runs(staged(z2).groupby(rid+['stage'])[cols].mean().reset_index(),['stage'],cols,'frozen')
assert len(t)==1344 and len(g)==g.groupby(['variant','seed']).generation.max().sum()
assert (g.normal_count+g.injected==8).all()
assert z.iou.between(0,1.00000001).all()
assert (z2.loc[z2.point_gap.notna(),'injected']==2-z2.loc[z2.point_gap.notna(),'duplicate']).all()
for v in ['E1','E2']:
    assert len(z[z.variant==v])==r.loc[r.variant==v,'generations'].sum()-1600
save(t[(t.subset=='all')&(t.p_holm<.05)],'significant')
