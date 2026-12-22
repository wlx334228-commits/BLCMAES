import pandas as pd
from zipfile import ZipFile, ZIP_DEFLATED
s=pd.read_csv('summary.csv');r=pd.read_csv('runs.csv');t=pd.read_csv('wilcoxon.csv')
h=['''<!doctype html><meta charset=utf-8><title>I6 · SMD1–8</title><style>body{max-width:1090px;margin:32px auto;font:15px/1.65 system-ui;color:#16364e}table{width:100%;border-collapse:collapse;text-align:right;font-variant-numeric:tabular-nums}th,td{padding:5px 10px;border-bottom:1px solid #dae5ee}th{background:#184361;color:white;position:sticky;top:0}tr.i{background:#def3ef;font-weight:600}b{color:#007667}em{color:#bc3f20;font-style:normal}summary{cursor:pointer}</style><h1>I6 与 A0、A1、I2 的配对比较</h1>
<p>每题每版本 20 次，中位数。双达标要求上下层误差均小于 10⁻⁶。A0 为原始算法，A1 为单二次曲面，I2 为原分类树，I6 使用父代标签、随维度提高的建模门槛和跨叶预测。时间来自不同批次，仅供参考。</p>
<p>相同种子双侧配对 Wilcoxon 检验，误差先取 log₁₀（下限 10⁻¹⁶），同一维度、对照、指标内对 8 题作 Holm 校正。表格中的标记表示 I6 相对所列对照的差异，<b>+ 更优</b>，<em>− 更差</em>，未标记为未达显著。阈值 0.05。</p>
<p>5+5 维 I6 在 6 题上比 I2 显著节省两层评价，但 SMD2、SMD3 下层误差显著增大。三个维度均未发现 I6 在评价次数上显著优于 A1。三项修改同时实施，无法分别归因。</p>''']
L=[]
for d,ss in s.groupby('dimension'):
 h.append('<h2>'+{5:'2+3',10:'5+5',20:'10+10'}[d]+' 维</h2><table><tr>'+''.join('<th>'+x+'</th>' for x in ['问题','版本','上层误差','下层误差','UFE','LFE','TFE','秒','双达标','停滞','预算终止'])+'</tr>')
 for a in ss.itertuples():
  tr='<tr class="'+('i' if a.variant=='I6' else '')+'"><td>SMD%d</td><td>%s</td>'%(a.SMD,a.variant)
  for m in ['upper_error','lower_error','UFE','LFE','TFE','runtime_seconds']:
   val=getattr(a,m); txt=('%0.3e'%val if 'error' in m else ('%.3f'%val if m=='runtime_seconds' else f'{val:,.1f}'))
   if a.variant=='I6' and m!='runtime_seconds':
    z=t[(t.dimension==d)&(t.SMD==a.SMD)&(t.metric==m)&(t.result!='=')]
    for x in z.itertuples():
     txt+=(' <b>+'+x.ref+'</b>' if x.result=='+' else ' <em>−'+x.ref+'</em>')
   tr+='<td>'+txt+'</td>'
  h.append(tr+f'<td>{a.joint}/20</td><td>{a.flat_progress}</td><td>{a.maximum_UFE}</td></tr>')
 h.append('</table>')
 for ref in ['A0','A1','I2']:
  x=r[r.dimension==d];a=x[x.variant=='I6'].set_index('seed');b=x[x.variant==ref].set_index('seed')
  y=a.joint & b.joint
  z=(100*(1-a.loc[y,['UFE','LFE']]/b.loc[y,['UFE','LFE']])).median()
  L.append([d,ref,y.sum(),*z])
 h.append('<p>双方均双达标的种子子集，按种子计算节省率后取中位数，仅作描述。'+ '；'.join(f'对 {ref}（{n} 对）UFE {u:+.1f}%，LFE {l:+.1f}%' for _,ref,n,u,l in L[-3:])+'</p>')
open('I6.html','w').write(''.join(h))
pd.DataFrame(L,columns=['dimension','ref','both_success','UFE_saved_pct','LFE_saved_pct']).to_csv('matched.csv',index=False)
with ZipFile('I6_comparison.zip','w',ZIP_DEFLATED) as z:
 for f in ['I6.html','runs.csv','summary.csv','tree.csv','tree_runs.csv','points_summary.csv','wilcoxon.csv','matched.csv']:z.write(f)
