"""Run after runSMDI2HighDim. One seed is one independent unit."""
from pathlib import Path
import sys
import numpy as np
import pandas as pd

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/'joint_weight_study'))
from analyse import signed, holm, transform, save
OUT=ROOT/'results_i2'/'high_dim'
KEY=['dimension','SMD','run','seed','variant']
GROUP=['dimension','SMD','variant']
METRICS=['upper_error','lower_error','UFE','LFE','TFE','runtime_seconds']
NAMES=['上层误差','下层误差','UFE','LFE','TFE','秒']
VERSIONS=['A0','A1','I2']


def load_results():
    paths=sorted(OUT.glob('D*_SMD*_run*_runs.csv'))
    assert len(paths)==320, f'Only {len(paths)} paired runs found'
    for path in paths:
        assert all(path.with_name(path.name.replace('runs.csv',v+'.mat')).exists() for v in VERSIONS)
    def read(kind):
        return pd.concat([pd.read_csv(p.with_name(p.name.replace('runs.csv',kind+'.csv')))
                          for p in paths],ignore_index=True)
    r=read('runs').sort_values(KEY)
    assert len(r)==960 and not r.duplicated(KEY).any()
    assert (r.seed==20*(r.SMD-1)+r.run).all()
    assert set(r.variant)==set(VERSIONS) and set(r.dimension)=={10,20}
    assert r.groupby(GROUP).ngroups==48 and r.groupby(GROUP).run.apply(lambda x:set(x)==set(range(1,21))).all()
    assert (r.TFE==r.UFE+r.LFE).all() and np.isfinite(r[METRICS]).all().all()
    assert r.termination.isin(['elite_target','population_target','maximum_UFE','flat_progress']).all()
    r['joint_ok']=r.upper_ok.astype(int)*r.lower_ok.astype(int)
    g=read('generations').sort_values(KEY+['generation'])
    g['TFE']=g.UFE+g.LFE
    grp=g.groupby(KEY)
    assert (grp.cumcount()+1==g.generation).all()
    assert (grp[['UFE','LFE']].diff().dropna() > 0).all().all()
    for col in METRICS[:-1]:
        np.testing.assert_allclose(grp[col].last(),r[col],rtol=1e-12)
    for col in ['injected','attempts','fits','valid']:
        np.testing.assert_array_equal(grp[col].sum(),r[col])
    assert (g.loc[g.generation<=10,'injected']==0).all()
    i=g[g.variant=='I2']
    assert i.leaves.between(1,4).all() and (i.groupby(KEY).splits.cumsum()+1==i.leaves).all()
    assert (i.groupby(KEY).retained.shift(fill_value=0)==i.injected).all()
    assert (i.injected<=2).all() and (i.parents<=i.injected).all()
    assert ((i.fits<=i.attempts)&(i.valid<=i.fits)).all()
    # Any run without injection must match the entire logged A0 trajectory.
    cols=['dimension','seed','generation']
    off=r.query("variant=='I2' and injected==0")[['dimension','seed']]
    if not off.empty:
        z=g.merge(off,on=['dimension','seed'])
        a=z[z.variant=='A0'].set_index(cols).sort_index()
        b=z[z.variant=='I2'].set_index(cols).sort_index()
        pd.testing.assert_frame_equal(a[METRICS[:-1]],b[METRICS[:-1]],check_exact=True)
    save(r,OUT/'runs.csv');save(g,OUT/'generations.csv')
    return r,g


def summarise(r,g):
    by=r.groupby(GROUP)
    s=by[METRICS].median().join((by[METRICS].quantile(.75)-by[METRICS].quantile(.25)).add_suffix('_IQR'))
    s=s.join(by[['upper_ok','lower_ok','joint_ok']].sum())
    s=s.join(by.termination.value_counts().unstack(fill_value=0).reindex(columns=['elite_target','population_target','flat_progress','maximum_UFE'],fill_value=0))
    s=s.reset_index()
    save(s,OUT/'summary.csv')
    i=r.query("variant=='I2'").copy()
    i['no_injection']=(i.injected==0).astype(int)
    i['unsplit']=(i.leaves==1).astype(int)
    i['rate']=i.injection_gens/i.opportunities
    i['two_rate']=i.two_gens/i.opportunities
    i['parent_rate']=i.parents/i.competed.replace(0,np.nan)
    sources=g[g.variant=='I2'].copy()
    sources['root_points']=sources.retained.where(sources.leaves.eq(1),0)
    sources['split_points']=sources.retained-sources.root_points
    i=i.merge(sources.groupby(KEY)[['root_points','split_points']].sum().reset_index(),on=KEY,validate='1:1')
    assert (i.root_points+i.split_points==i.injected).all()
    save(i,OUT/'tree_runs.csv')
    def diag(keys):
        obj=i.groupby(keys)
        counts=['no_injection','unsplit','attempts','fits','valid','injected','injection_gens','opportunities','two_gens','competed','parents','root_points','split_points']
        return obj[counts].sum().join(obj[['rate','two_rate','parent_rate','leaves']].mean()).reset_index()
    di=diag(['dimension','SMD']);dt=diag(['dimension'])
    save(di,OUT/'tree_summary.csv');save(dt,OUT/'tree_totals.csv')
    e=g[g.variant=='I2'].dropna(subset=['reasons']).copy()
    e['reason']=e.reasons.str.split('|')
    counts=e.explode('reason').groupby(['dimension','SMD','reason']).size().reset_index(name='leaf_count')
    save(counts,OUT/'reasons.csv')
    test=[]
    for (d,sm),block in r.groupby(['dimension','SMD']):
        for m in METRICS:
            w=transform(block.pivot(index='seed',columns='variant',values=m),m)
            assert len(w)==20 and not w.isna().any().any()
            for ref in ['A0','A1']:
                test.append([d,sm,m,ref,*signed(w.I2-w[ref])])
    tests=pd.DataFrame(test,columns=['dimension','SMD','metric','ref','pairs','nonzero','paired_median','rank_biserial','p_raw'])
    tests['p_holm']=tests.groupby(['dimension','ref','metric']).p_raw.transform(holm)
    tests['symbol']=np.where(tests.p_holm>.05,'=',np.where(tests.rank_biserial<0,'+','-'))
    save(tests,OUT/'wilcoxon.csv')
    save(tests.groupby(['dimension','ref','metric','symbol']).size().unstack(fill_value=0).reset_index(),OUT/'test_counts.csv')
    return s,di,dt,tests


def curves(g):
    # Last completed generation at each budget. Never extrapolate past termination.
    out=[]
    for (d,sm),chunk in g.groupby(['dimension','SMD']):
        for budget in ['UFE','LFE','TFE']:
            grid=np.unique(np.linspace(0,chunk[budget].max(),121).astype(int))[1:]
            for v,frame in chunk.groupby('variant'):
                a=[]
                for _,run in frame.groupby('seed'):
                    x=run[budget].to_numpy()
                    z=np.searchsorted(x,grid,side='right')-1
                    y=run[['upper_error','lower_error']].to_numpy()[z]
                    y[(z<0)|(grid>x[-1])]=np.nan
                    a.append(y)
                a=np.array(a)
                for j,t in enumerate(grid):
                    valid=a[:,j,:][np.isfinite(a[:,j,0])]
                    if len(valid):
                        out.append([d,sm,budget,t,v,len(valid),*np.median(valid,axis=0)])
    c=pd.DataFrame(out,columns=['dimension','SMD','axis','budget','variant','n','upper_error','lower_error'])
    save(c,OUT/'curves.csv')
    return c


def plot_curve(c,xaxis,metric):
    a=c[c.axis==xaxis]
    ymax=max(0,int(np.ceil(np.log10(max(a[metric].max(),1e-6)))))
    ymin=-7
    top=25; left=49
    tx=lambda x:left+385*x/a.budget.max()
    ty=lambda y:top+146*(ymax-np.clip(np.log10(max(y,1e-16)),ymin,ymax))/(ymax-ymin)
    svg=['<svg viewBox="0 0 454 210" xmlns="http://www.w3.org/2000/svg" role="img">',
         f'<text x="48" y="14">{xaxis} · {"上层误差" if metric=="upper_error" else "下层误差"}</text>']
    for exponent in sorted(set([ymax,-6,0,(ymax-6)//2])):
        yy=ty(10.**exponent)
        svg.append(f'<path d="M49 {yy}h385" stroke="#d5dfea"/><text x="40" y="{yy+4}" text-anchor="end">1e{exponent}</text>')
    for x in [0,a.budget.max()//2,a.budget.max()]:
        svg.append(f'<text x="{tx(x)}" y="192" text-anchor="middle">{x:,}</text>')
    for v,color in zip(VERSIONS,['#506584','#ce6618','#00857f']):
        b=a[(a.variant==v)&(a.n>=10)]
        pts=' '.join(f'{tx(x):.2f},{ty(y):.2f}' for x,y in zip(b.budget,b[metric]))
        svg.append(f'<polyline points="{pts}" fill="none" stroke="{color}" stroke-width="2"><title>{v}</title></polyline>')
    return ''.join(svg)+'</svg>'


def html(s,di,dt,t,c):
    html=['''<!doctype html><html lang="zh"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
    <title>I2 高维实验 · SMD1–SMD8</title>
    <style>body{max-width:1160px;margin:32px auto;padding:0 18px;font:15px/1.65 system-ui,sans-serif;color:#172f48}
    h1,h2{line-height:1.25} h2{margin-top:42px;border-top:3px solid #155375;padding-top:16px}
    table{width:100%;border-collapse:collapse;font-size:14px;white-space:nowrap;font-variant-numeric:tabular-nums}
    th,td{text-align:right;padding:6px 9px;border-bottom:1px solid #dae5eb}th{background:#183d5d;color:white}
    tr.i{background:#e6f6f3;font-weight:600}td:first-child{text-align:left}a{color:#0c6174}
    .panel{overflow-x:auto} .chart{display:grid;grid-template-columns:1fr 1fr}svg{width:100%;font-size:12px;fill:#29415a}
    summary{cursor:pointer;padding:9px;background:#eff4f8;margin:4px 0}
    @media(max-width:660px){.chart{grid-template-columns:1fr}} @media print{table{font-size:10px} tr{break-inside:avoid}}
    </style><h1>I2 在线分类树与局部二次预测</h1>
    <p>SMD1–SMD8　·　两个维度　·　每题 20 个配对种子　·　共 960 次完整运行</p>
    <p><a href="#d10">5+5 维</a>　<a href="#d20">10+10 维</a>　<a href="summary.csv">中位数与四分位距</a>　<a href="runs.csv">逐次结果</a>　<a href="wilcoxon.csv">配对检验</a>　<a href="generations.csv">逐代记录</a></p>
    <p>A0 为原始算法，A1 每代最多注入一个二次预测点，I2 依靠在线分类树选择区域，每代最多注入两个。均使用原始对数重组权重。表中误差、评价次数及秒数为独立运行中位数，越小越好。TFE 在每次运行内相加。双达标指最终上下层误差均小于 10⁻⁶。原算法按上层精度、停滞或预算终止，预算在整代评价后检查。并行运行的秒数仅供参考。</p>
    <p>完整二次曲面在上层 5、10 维需要 21、66 个系数。沿用项目高维配置，A1 分别使用 100、300 个近邻，I2 各叶按可用样本使用 21–100、66–300 个。第 10 代评价后开始尝试，I2 可比 A1 更早凑齐建模样本。上层预算为 3500、5000，单次下层预算为 350、500。优秀人数沿用向下取整，5+5 维根节点只有 2/10，未分裂时不能通过 25% 门槛，10+10 维的 3/12 可通过。</p>
    <p>双侧配对 Wilcoxon 符号秩检验。沿用低维口径，两项误差先取 log₁₀，数值下限 10⁻¹⁶。每个维度、对照和指标内，对 8 道题作 Holm 校正，阈值 0.05。显著方向按秩二列相关系数确定。无显著差异不能证明等效。</p>''']
    def table(head,rows):
        html.append('<div class="panel"><table><thead><tr>'+''.join(f'<th>{h}</th>' for h in head)+'</tr></thead><tbody>')
        for style,row in rows:
            html.append(f'<tr class="{style}">'+''.join(f'<td>{v}</td>' for v in row)+'</tr>')
        html.append('</tbody></table></div>')
    for d in [10,20]:
        q=s[s.dimension==d];z=dt[dt.dimension==d].iloc[0]
        html.append(f'<h2 id="d{d}">上层 {d//2} 维 ＋ 下层 {d//2} 维</h2>')
        html.append(f'<p>I2 的 160 次运行中有 {int(z.unsplit)} 次未分裂，{int(z.no_injection)} 次未注入。各运行从第 11 代起的平均注入代比例为 {z.rate:.1%}，同时注入两个点的代数为 {int(z.two_gens)}。未注入运行已逐代核对 A0 的评价计数与两层误差。</p>')
        html.append(f'<p>按实际生成预测点时的树结构划分，共注入 {int(z.injected):,} 个点，其中未分裂的根节点提供 {int(z.root_points):,} 个，分裂后的区域提供 {int(z.split_points):,} 个。两种状态的出现与搜索过程有关，无法单独据此判断分裂是否带来收益。</p>')
        rows=[]
        for a in q.itertuples():
            rows.append(('i' if a.variant=='I2' else '',[f'SMD{a.SMD}',a.variant,f'{a.upper_error:.3e}',f'{a.lower_error:.3e}',f'{a.UFE:,.1f}',f'{a.LFE:,.1f}',f'{a.TFE:,.1f}',f'{a.runtime_seconds:.2f}',f'{a.joint_ok}/20',a.flat_progress,a.maximum_UFE]))
        table(['问题','版本',*NAMES,'双达标','停滞','到预算'],rows)
        html.append('<h3>I2 显著差异</h3>')
        rows=[]
        for a in t[(t.dimension==d)&(t.symbol!='=')].itertuples():
            rows.append(('',[f'SMD{a.SMD}',a.ref,NAMES[METRICS.index(a.metric)],'更优' if a.symbol=='+' else '更差',f'{a.p_raw:.4g}',f'{a.p_holm:.4g}',f'{a.rank_biserial:.3f}']))
        if rows:table(['问题','对照','指标','I2','原始 p','Holm p','秩二列相关'],rows)
        else:html.append('<p>所有比较校正后均未达显著。</p>')
        html.append('<h3>树的使用情况</h3>')
        rows=[]
        for a in di[di.dimension==d].itertuples():
            rows.append(('',[f'SMD{a.SMD}',a.unsplit,a.no_injection,f'{a.leaves:.2f}',a.attempts,a.fits,a.injected,f'{a.rate:.1%}',a.two_gens,f'{a.parent_rate:.1%}' if pd.notna(a.parent_rate) else '—']))
        table(['问题','未分裂运行','未注入运行','平均叶数','尝试建模','拟合成功','注入点','注入代占比','双点代数','父代入选率'],rows)
        html.append('<p>模型计数排除终止代未使用的预测。比例在每次运行内计算后取平均，父代入选率仅含实际参与更新的预测点，无分母则跳过。</p>')
        html.append('<h3>收敛曲线</h3><p><b style="color:#506584">A0</b>　<b style="color:#ce6618">A1</b>　<b style="color:#00857f">I2</b>　每个预算位置取已完成代的最近记录，排除已经终止的运行，仅绘制至少 10 次仍有记录时的中位数。纵轴为对数，显示下限 10⁻⁷。后段样本构成不同，曲线仅供描述。</p>')
        for sm in range(1,9):
            a=c[(c.dimension==d)&(c.SMD==sm)]
            html.append(f'<details><summary>SMD{sm} · 展开上下层曲线</summary><div class="chart">')
            for b in ['UFE','LFE','TFE']:
                for m in METRICS[:2]:html.append(plot_curve(a,b,m))
            html.append('</div></details>')
    (OUT/'结果对比.html').write_text(''.join(html)+'</html>',encoding='utf-8')


if __name__=='__main__':
    r,g=load_results()
    s,di,dt,t=summarise(r,g)
    html(s,di,dt,t,curves(g))
    print(dt.to_string(index=False))
    print(t[t.symbol!='='][['dimension','SMD','metric','ref','p_holm','symbol']].to_string(index=False))
