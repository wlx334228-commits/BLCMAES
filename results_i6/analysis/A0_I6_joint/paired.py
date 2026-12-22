from pathlib import Path
import sys,numpy as np,pandas as pd
sys.path.insert(0,str(Path.cwd().parents[2]/'joint_weight_study'))
from analyse import signed,holm,transform
D={5:'2+3',10:'5+5',20:'10+10'}
M=['upper_error','lower_error','UFE','LFE']
L=['上层误差','下层误差','UFE','LFE']
K=['dimension','SMD','run','seed']
def save(x,f):x.to_csv(f+'.csv',index=False,encoding='utf-8-sig',float_format='%.15g')
r=pd.read_csv('../runs.csv').query("variant in ['A0','I6']").copy()
assert len(r)==960 and not r.duplicated(K+['variant']).any() and r.seed.eq((r.SMD-1)*20+r.run).all()
r['u']=r.upper_error<1e-6;r['l']=r.lower_error<1e-6;r['ok']=r.u&r.l
assert r.ok.eq(r.joint).all()
w=r.pivot(index=K,columns='variant',values=M+['ok'])
assert len(w)==480 and not w.isna().any().any()
w.columns=['_'.join(i) for i in w.columns]
w=w.reset_index()
x=w[w.ok_A0&w.ok_I6].copy()
for m in M:x[m+'_delta']=x[m+'_I6']-x[m+'_A0']
save(x,'pairs')
a=[];b=[]
for (d,sm),q in w.groupby(K[:2]):
 assert len(q)==20
 z=q[q.ok_A0&q.ok_I6];n=len(z)
 for v in ['A0','I6']:
  row=dict(dimension=d,SMD=sm,variant=v,n=n,success=int(q['ok_'+v].sum()))
  for m in M:
   h=z[m+'_'+v].astype(float);row[m]=h.median();row[m+'_IQR']=h.quantile(.75)-h.quantile(.25)
  a.append(row)
 for m in M:
  u=z[m+'_I6'].astype(float);v=z[m+'_A0'].astype(float)
  b.append([d,sm,m,*signed(transform(u,m)-transform(v,m)),*signed(u-v)[2:]])
s=pd.DataFrame(a);t=pd.DataFrame(b,columns=['dimension','SMD','metric','n','nonzero','delta','r','p','raw_delta','raw_r','raw_p'])
for prefix in ['','raw_']:
 t[prefix+'holm']=t.groupby(['dimension','metric'])[prefix+'p'].transform(holm)
 t[prefix+'result']=np.select([t.n==0,t[prefix+'holm']>.05,t[prefix+'r']<0],['NA','=','+'],'-')
save(s,'summary');save(t,'wilcoxon')
print(s.pivot(index=['dimension','SMD','n'],columns='variant',values='success'))
print(t.query("result in ['+','-'] or raw_result in ['+','-']").to_string(index=False))
print(r[~r.l].groupby(['variant','dimension','termination']).size().unstack(fill_value=0).to_string())
print(r.groupby(['variant','dimension'])[['u','l','ok']].sum())
print(s[s.n>=6][['dimension','SMD','n','variant']+M].to_string(index=False))
from math import comb
au=pd.read_csv('audit.csv')
au['variant']=au.id.map({0:'A0',6:'I6'})
r=r.merge(au,on=K[:3]+['variant'],validate='1:1')
assert len(r)==960
np.testing.assert_allclose(r[M],r[['u_mat','l_mat','ufe_mat','lfe_mat']],rtol=1e-10,atol=1e-15)
r['target']=r.termination.isin(['population_target','elite_target'])
assert (r.target==r.u).all()
r['lower_miss']=~r.l
r['upper_only']=r.target&~r.l
r['flat_miss']=(r.termination=='flat_progress')&~r.l
r['budget_miss']=(r.termination=='maximum_UFE')&~r.l
r['gap_miss']=r.lower_gap>=1e-6
r['upper_only_gap']=r.upper_only&r.gap_miss
r['upper_only_base']=r.upper_only&(r.lower_min_given_x.abs()>=1e-6)
r['upper_only_early']=r.upper_only&(r.UFE<r.budget)
save(r,'runs_diagnostic')
C=['u','l','ok','lower_miss','upper_only','upper_only_early','flat_miss','budget_miss','gap_miss','upper_only_gap','upper_only_base']
diag=r.groupby(['dimension','variant','SMD'])[C].sum().reset_index()
save(diag,'diagnosis')
print(diag.groupby(['variant','dimension'])[C].sum().to_string())
print(r.groupby(['variant','SMD'])[C].sum().to_string())
print(r[r.upper_only].groupby('variant').lower_gap.median())
rows=[]
for d,z in w.groupby('dimension'):
 a=int((z.ok_A0&~z.ok_I6).sum());b=int((z.ok_I6&~z.ok_A0).sum())
 rows.append([d,int(z.ok_A0.sum()),int(z.ok_I6.sum()),a,b,int((z.ok_A0&z.ok_I6).sum()),min(1,2*sum(comb(a+b,k) for k in range(min(a,b)+1))/2**(a+b))])
mc=pd.DataFrame(rows,columns=['dimension','A0_success','I6_success','A0_only','I6_only','both','p'])
mc['holm']=holm(mc.p);save(mc,'success');print(mc)
from zipfile import ZipFile,ZIP_DEFLATED
h=['''<!doctype html><html lang="zh"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1"><title>A0 与 I6 双层达标对照</title>
<style>body{max-width:1140px;margin:28px auto;padding:0 15px;color:#183450;font:15px/1.65 system-ui}table{width:100%;font-variant-numeric:tabular-nums;font-size:14px;border-collapse:collapse;white-space:nowrap}th,td{text-align:right;padding:5px 9px;border-bottom:1px solid #dee6ee}th{background:#173a55;color:#fff}div{overflow:auto}tr.i{background:#edf6f9}b{color:#007060}h2{border-top:3px solid #377989;padding-top:12px}summary{cursor:pointer;color:#135f80;margin:12px 0}a{color:#12648c} @media print{table{font-size:10px} h2{break-before:page}}</style>
<h1>A0 与 I6 共同达标运行比较</h1>
<p>每个维度、每道题有 20 个配对种子。只有同一种子两种算法的最终上、下层误差全部小于 10⁻⁶，才进入四指标比较。列出中位数（四分位距），<b>＋</b> 表示 I6 显著更优，未标记为差异未达显著，空缺表示无配对。样本少时不能据此推断等效。</p>
<p>三个维度均只有 SMD1 的两层评价次数显著减少。以下达标率使用全部运行，双侧精确 McNemar 检验按维度合并 8 题，Holm 校正 3 个维度。</p>''']
def table(cols,rows):
 h.append('<div><table><tr>'+''.join('<th>'+c+'</th>' for c in cols)+'</tr>')
 for row in rows:h.append(('<tr class="i">' if 'I6' in row else '<tr>')+''.join('<td>'+str(v)+'</td>' for v in row)+'</tr>')
 h.append('</table></div>')
table(['维度','A0 达标 /160','I6 达标 /160','仅 A0','仅 I6','共同达标','校正 p'],[[D[o.dimension],o.A0_success,o.I6_success,o.A0_only,o.I6_only,o.both,f'{o.holm:.4g}'] for o in mc.itertuples()])
h.append('<p>四指标分别采用双侧精确配对 Wilcoxon 符号秩检验，去掉差值为 0 的配对，误差按原实验取 log₁₀（下限 10⁻¹⁶），评价次数用原值。每维度、每指标保留 8 道题为 Holm 校正范围，缺失题仅在校正中占位，显著性水平 0.05。使用原始误差的敏感性检验见 CSV。</p>')
for d in D:
 h.append(f'<h2>{D[d]} 维</h2>')
 rr=[]
 for o in s[s.dimension==d].itertuples():
  row=['SMD'+str(o.SMD),o.variant,str(o.success)+'/20',o.n]
  for m in M:
   z=t[(t.dimension==d)&(t.SMD==o.SMD)&(t.metric==m)].iloc[0]
   fmt='.3e' if m.endswith('error') else ',.1f'
   a1=format(getattr(o,m),fmt);a2=format(getattr(o,m+'_IQR'),fmt)
   v=f'{a1} ({a2})'
   if o.variant=='I6' and z.result=='+':v='<b>'+v+' ＋</b>'
   row.append(v if o.n else '—')
  rr.append(row)
 table(['问题','版本','各自达标','配对数',*L],rr)
 h.append('<details><summary>展开逐指标检验结果</summary>')
 table(['问题','指标','配对数','非零差','原始 p','校正 p','秩二列相关（负值利于 I6）'],[[f'SMD{o.SMD}',L[M.index(o.metric)],o.n,o.nonzero,*[f'{x:.5g}' if o.n else '—' for x in (o.p,o.holm,o.r)]] for o in t[t.dimension==d].itertuples()])
 h.append('</details><details><summary>展开下层未达标原因（全部种子）</summary>')
 table(['问题','版本','下层未达标','上层达标停机','停滞','耗尽预算','上层达标停机中下层最优性差距仍超限'],[[f'SMD{o.SMD}',o.variant,o.lower_miss,o.upper_only,o.flat_miss,o.budget_miss,o.upper_only_gap] for o in diag[diag.dimension==d].sort_values(['SMD','variant']).itertuples()])
 h.append('</details>')
h.append('<h2>下层误差与停机</h2><p>原算法允许当代最优或精英的上层误差达标时停止，未要求下层同步达标。I6 的 298 次下层未达标中有 215 次发生在上层达标停机时，A0 为 254 次中的 169 次。单凭这些记录无法证明继续运行就能同时达标。</p><p>原下层误差比较最终目标与双层已知最优点的下层目标。另按项目 SMD 公式，对固定最终上层解 x 计算下层最优性差距，即 −LF 减去该 x 下的下层最小值。SMD1–6 的条件最小值为上层前一组分量的平方和，SMD7 为立方和，SMD8 为绝对值之和。I6 上述 215 次中有 201 次该差距仍不小于 10⁻⁶。该补充诊断不影响配对筛选。</p></html>')
Path('A0_I6.html').write_text(''.join(h),encoding='utf-8')
with ZipFile('A0_I6.zip','w',ZIP_DEFLATED) as z:
 for f in [*Path('.').glob('*.csv'),Path('A0_I6.html'),Path('paired.py'),Path('checkFinal.m')]:z.write(f)
