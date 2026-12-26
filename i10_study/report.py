from pathlib import Path
from zipfile import ZipFile,ZIP_DEFLATED
import pandas as pd
out=Path(__file__).resolve().parents[1]/'results_i10'
def read(name):return pd.read_csv(out/(name+'.csv'))
s,t,d,g,m,tr,b,f=[read(k) for k in ('summary','wilcoxon','diagnostic_runs','opportunities','models','trials','split_decisions','sibling_outcomes')]
m=m.query('has_next==1');tr=tr.query('has_next==1')
old=pd.read_csv(out.parent/'results_i7/diagnostic_runs.csv')
h=['''<!doctype html><html lang="zh"><meta charset="utf-8"><title>I10 递归区域预测实验</title>
<style>body{font:16px/1.7 system-ui,sans-serif;color:#143452;max-width:1180px;margin:36px auto;padding:0 20px 50px}h2{margin-top:2em}table{width:100%;border-collapse:collapse;text-align:right;font:14px/1.55 system-ui;font-variant-numeric:tabular-nums}th,td{padding:8px;border-bottom:1px solid #d8e4eb}th{background:#1e4260;color:white}tr:nth-child(even){background:#f0f6fa}td:first-child,th:first-child{text-align:left}summary{padding:12px 0;cursor:pointer}strong{color:#056655}b{color:#ab3432}tr{break-inside:avoid}</style>
<h1>I10 递归区域预测实验</h1>
<p>SMD1–8，2+3 维。I10 新运行 160 次，复用 A0、A1、I7 共 480 次。每题按相同种子配对，保留全部 20 次。</p>
<p>与 I7 相比，I10 在 SMD1、2、3 上显著减少总评价次数。与原始 A0 相比，仅 SMD2 显著减少，SMD3 显著增加。与单二次曲面 A1 相比，6 题显著增加，2 题差异不显著。上下层误差均未检出显著差异，不能据此认定精度等效。</p>
<h2>总评价次数中位数</h2><p>每次先计算 TFE＝UFE＋LFE，再统计中位数。右侧为 I10 相对各基准的结果和 Holm 校正 p 值。绿色 + 表示显著减少，红色 − 表示显著增加，＝ 表示未检出差异。</p>''']
def tbl(head,rows):
    h.append('<table><thead><tr>'+''.join('<th>'+v+'</th>' for v in head.split())+'</tr></thead><tbody>')
    for row in rows:h.append('<tr>'+''.join('<td>'+str(v)+'</td>' for v in row)+'</tr>')
    h.append('</tbody></table>')
def sig(x):return {'+':'<strong>+</strong>','-':'<b>−</b>','=':'＝'}[x.result]+' '+format(x.p_holm,'.4g')
def pct(v):return f'{v:.1%}'
def fmt(v):return f'{v:,.2f}'.rstrip('0').rstrip('.')
refs=['A0','A1','I7']
rows=[]
for i,z in s.groupby('SMD'):
    w=t[(t.SMD==i)&(t.metric=='TFE')].set_index('ref')
    rows.append(['SMD'+str(i),*[fmt(z.set_index('variant').loc[k,'TFE']) for k in refs+['I10']],*[sig(w.loc[k]) for k in refs]])
tbl('问题 A0 A1 I7 I10 对A0 对A1 对I7',rows)
h.append('<h2>多点生成与真实质量</h2><p>以下各比例先在每次运行内计算，再对有观测的运行等权平均。每轮最多注入四个，未产生候选的轮次也计入分母。排名以实际评价所在代的全部八个个体为准。跨代近重复按同一来源连续两代位移不超过当前公共半径的 1% 判断。</p>')
def quality(name,x):
    return [name,fmt(x.active),fmt(x.chosen_next),*[pct(x[k]) for k in ('multi','top_half','first','two_top','repeated_from_last')]]
tbl('版本或问题 活跃区域 注入数 多点轮次 单点进前四 单点第一 两点以上进前四 跨代近重复',[quality('I7',old.mean()),quality('I10',d.mean())]+[quality('SMD'+str(i),z.mean()) for i,z in d.groupby('SMD')])
tbl('版本 0点 1点 2点 3点 4点',[[name,*[pct(z['count'+str(i)].mean()) for i in range(5)]] for name,z in [('I7',old),('I10',d)]])
h.append('<h2>划分时两侧有效，下一轮能否重现？</h2>')
tt=tr.query('left>=12 and right>=12')
v=tt.left_valid+tt.right_valid
h.append(f'<p>以下为实际次数汇总。{len(g):,} 轮预测中，对 {len(b):,} 个入选且有划分空间的父区域检查 {len(tr):,} 个方向，其中 {len(tr)-len(tt):,} 个因单侧样本不足 12 条跳过。其余 {len(tt):,} 个方向共拟合 {g.trial_fits.sum():,.0f} 个临时模型。候选点不进入真实档案或本轮注入队列。</p>')
tbl('子模型有效数 方向数 占样本充足方向比例',[[i,(v==i).sum(),pct((v==i).mean())] for i in [2,1,0]])
h.append(f'<p>{b.failed.sum():,} 次父区域尝试未成功划分，占 {pct(b.failed.mean())}。其中 {(b.reason=="too_few_samples").sum()} 次两个方向均样本不足，{(b.reason=="no_valid_child").sum()} 次有足够样本但没有合格驻点。成功划分 {sum(~b.failed)} 次，其中 {sum(~b.failed)-len(f)} 次下一轮已到终止代，无法跟踪实际注入，未计入下表。</p>')
def count(z,k):
    m=z[k].eq(2)
    return f'{m.sum()}（{pct(m.mean())}）'
tbl('临时预测 可追踪划分 两点均有效 两点均注入 两点均进前四',[[str(i)+' 侧有效',len(z),*[count(z,k) for k in ('valid','chosen','top')]] for i,z in f.groupby('n')])
h.append(f'''<p>全部可追踪子区域中，下一轮正式预测有效率为 {pct(f.valid.sum()/(2*len(f)))}。临时双有效时，两点均进前四的比例更高。该比较来自不同搜索状态，无法单独证明优先级的因果作用。</p>
<h2>建模与额外开销</h2><p>每次运行平均跳过 {pct(d.skip.mean())} 的区域轮次，原因是没有新增真实样本。实际拟合中有 {pct(d.outside.mean())} 的预测因不严格位于来源区域内部而被拒绝。平均每次运行正式拟合 {d.formal_fits.mean():.1f} 次，额外拟合 {d.trial_fits.mean():.1f} 次。下表只统计有下一代的预测轮次。达到 8 个活跃区域后停止尝试划分，休眠区域保留名额，新样本触发恢复。</p>''')
tbl('问题 跳过率 区域外或边界 正式拟合数 额外拟合数 双有效方向 单有效方向 划分全失败 子区域下一轮有效',[[int(i),pct(x.skip),pct(x.outside),fmt(x.formal_fits),fmt(x.trial_fits),pct(x.both),pct(x.single),pct(x.failed),pct(x.child_valid)] for i,x in d.groupby('SMD').mean().iterrows()])
h.append('<h2>最终误差与评价次数</h2><p>中位数（四分位距）。运行时间为秒，历史版本并行环境与记录开销可能不同，仅作描述。停滞列为停滞终止次数。</p>')
rows=[]
for _,z in s.sort_values(['SMD','variant'],key=lambda c:c.map(dict(A0=0,A1=1,I7=2,I10=3)) if c.name=='variant' else c).iterrows():
    row=['SMD'+str(z.SMD),z.variant]
    for k in ['upper_error','lower_error','UFE','LFE','TFE']:
        fn=(lambda v:f'{v:.3e}') if 'error' in k else fmt
        row.append(fn(z[k])+' ('+fn(z[k+'_IQR'])+')')
    rows.append(row+[format(z.seconds,'.3f'),int(z.flat_progress)])
tbl('问题 版本 上层误差 下层误差 UFE LFE TFE 耗时 停滞',rows)
h.append('<h2>全部配对检验</h2><p>双侧 Wilcoxon 符号秩检验，零差值剔除，并列取平均秩。误差按 log10 变换，下限 1e−16，评价次数按原值。每个对照、每项指标分别对 8 题执行 Holm 校正，显著性水平 0.05。负效应量表示 I10 倾向更小。CSV 还保留原尺度复核。</p>')
for ref in refs:
    h.append('<details><summary>I10 对 '+ref+'</summary>')
    tbl('问题 指标 胜/平/负 秩二列相关 原始p 结果与校正p',[['SMD'+str(z.SMD),z.metric,f'{z.wins}/{z.ties}/{z.losses}',format(z.rank_biserial,'.3f'),format(z.p,'.4g'),sig(z)] for z in t[t.ref==ref].itertuples()])
    h.append('</details>')
h.append('<p>本轮同时改变划分评分、区域边界限制和新增样本门槛。I10 的单点排名有所改善，但同时进入前四的多点轮次减少。尚无证据支持以 I10 取代 A1。若继续研究，建议先固定两项机制，再逐项消融。</p></html>')
(out/'report.html').write_text('\n'.join(h),encoding='utf8')
with ZipFile(out/'I10_tables.zip','w',ZIP_DEFLATED) as z:
    for path in sorted(out.glob('*.csv'))+[out/'report.html']:z.write(path,path.name)
