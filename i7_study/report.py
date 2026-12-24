"""Present the first I7 study in Chinese. Run after analyze.py."""
from pathlib import Path
import pandas as pd
from zipfile import ZipFile,ZIP_DEFLATED
out=Path(__file__).resolve().parents[1]/'results_i7'
def read(name):return pd.read_csv(out/(name+'.csv'))
s=read('summary');t=read('wilcoxon');g=read('opportunities')
d=read('diagnostic_runs').mean(numeric_only=True);q=read('diagnostic_summary')
st=read('stages').set_index('stage').loc[['early','middle','late']]
m=read('models').query('has_next==1')
p=read('evaluated_predictions')
def table(header,rows):
    return '<table><thead><tr>'+''.join('<th>'+k+'</th>' for k in header)+'</tr></thead><tbody>'+''.join('<tr>'+''.join('<td>'+str(v)+'</td>' for v in row)+'</tr>' for row in rows)+'</tbody></table>'
def fmt(x):return f'{x:,.2f}'.rstrip('0').rstrip('.')
def pct(x):return f'{x:.1%}'
def sig(x):
    if x.result=='=':return '无显著差异'
    return '<b style="color:#007051">显著更优</b>' if x.result=='+' else '<b style="color:#a8302a">显著更差</b>'
def groupstats(x):
    return [f'{x.active:.2f}',f'{x.chosen_next:.2f}',pct(x.multi),pct(x.two_top),pct(x.top_half),pct(x['first']),pct(x.repeated_from_last)]
h=['''<!doctype html><html lang="zh"><meta charset="utf-8"><title>I7 递归划分实验</title>
<style>body{max-width:1100px;margin:38px auto;padding:0 20px 55px;font:16px/1.7 system-ui,sans-serif;color:#18354d}h1,h2{line-height:1.32}h2{margin-top:2em}table{border-collapse:collapse;width:100%;font-size:14px;text-align:right;font-variant-numeric:tabular-nums}th,td{padding:7px;border-bottom:1px solid #d2dce6}th{background:#203d59;color:white}tr:nth-child(even){background:#eef4f8}td:first-child,th:first-child{text-align:left}summary{cursor:pointer;font-weight:bold;padding:12px}p{max-width:66em}details{margin-top:1em}@media print{tr{break-inside:avoid}h2{break-after:avoid}}</style>
<h1>递归空间划分能否持续提供优质预测点？</h1>
<p>BL-CMA-ES · SMD1–8 · 上层 2 维、下层 3 维 · 每题每版 20 次。A0 为原始算法，A1 注入一个二次模型预测点，I7 依据预测驻点和样本均衡度递归划分。</p>''']
w=t[t.metric=='TFE']
h.append(f'''<p><b>多点生成可以持续，但本轮没有带来加速。</b> I7 的总评价次数在 {sum((w.ref=='A1')&(w.result=='-'))} 个问题上显著多于 A1，在 {sum((w.ref=='A0')&(w.result=='-'))} 个问题上显著多于 A0。与两个基准分别比较，上层和下层误差均未检出显著差异。该结果无法证明精度等效。</p>
<h2>总评价次数</h2><p>按每次运行先计算 TFE＝UFE＋LFE，再取 20 次运行的中位数。表中 p 值已经 Holm 校正，比较方向均为 I7 相对基准。</p>''')
rows=[]
for i,z in s.groupby('SMD'):
    b=w[w.SMD==i].set_index('ref')
    rows.append(['SMD'+str(i),*[fmt(v) for v in z.TFE],*[sig(b.loc[k])+f'（{b.loc[k].p_holm:.4g}）' for k in ['A0','A1']]])
h.append(table(['问题','A0','A1','I7','对 A0','对 A1'],rows))
h.append(f'''<h2>同代能分散，跨代常重复</h2>
<p>共 {len(g):,} 个有下一代的预测轮次，实际注入 {len(p):,} 个点。以下比例和均值先在单次运行内统计，再对运行等权平均。每轮平均注入 {d.chosen_next:.2f} 个点，{pct(d.multi)} 的轮次注入至少两个。连续两轮都注入多个点的轮次占 {pct(d.sustained)}，但仅 {pct(d.two_top)} 的轮次有至少两个预测点同时进入前四名。</p>''')
h.append(table(['注入数量','0','1','2','3','4'],[['轮次占比',*[pct(d['count'+str(j)]) for j in range(5)]]]))
header=['范围','活跃区域','注入数','多点轮次','至少两点进前四','单点进前四','当代第一','跨代近重复']
h.append(table(header,[[name,*groupstats(z)] for name,(_,z) in zip(['前期','中期','后期'],st.iterrows())]))
h.append('<p>前中后期按各运行实际可用预测轮次等分，仅用于事后描述。跨代近重复指相同来源区域在连续两代均注入预测点，且两点距离不超过当轮公共尺度的 1%。单点比例以实际注入点为分母。</p>')
h.append(table(header,[['SMD'+str(int(z.SMD)),*groupstats(z)] for _,z in q.iterrows()]))
h.append(f'''<h2>区域能否支撑建模</h2><p>共 {len(m):,} 次区域建模机会，{int(g.splits.sum()):,} 次成功划分。每区域平均使用 {d.trained:.2f} 条样本，少于 40 条的比例为 {pct(d.below40)}，不足 12 条的比例为 {pct(d.short)}。拟合成功率 {pct(d.fit)}，无效预测率 {pct(d.invalid)}。其中 Hessian 不满足极大值条件占全部建模机会的 {pct(d.bad_curvature)}，越出问题边界占 {pct(d.outside)}。有效点的同代去重淘汰率为 {pct(d.duplicate_per_valid)}。</p>''')
reason={'invalid_prediction':'未产生有效预测','split':'成功划分','outside_or_on_region':'驻点在来源区域外或边界上','child_too_small':'各维切分后均有一侧不足 12 条','too_few_to_split':'总样本少于 24 条','active_capacity':'已达活跃区域容量','prediction_capacity':'超过注入容量','duplicate':'同代近重复'}
h.append(table(['划分结果','区域次数'],[[reason.get(k,k),fmt(v)] for k,v in m.split_reason.value_counts().items()]))
h.append('<h2>预测点的真实排名</h2><p>每个分组只对有对应点的运行求平均。区域无新增样本指相同区域的档案数量与上一轮相同。以下为观察性比较，搜索阶段、区域位置和有效点数量均可能影响排名。</p>')
rows=[]
for col,labels in [('outside_leaf',['严格位于来源区域内','位于来源区域外或边界']),('no_new_samples',['新区域或有新样本','区域无新增样本']),('repeated_from_last',['未跨代近重复','跨代近重复']),('priority',['预测顺序第 '+str(i)+' 位' for i in range(1,5)])]:
    for label,v in zip(labels,read('quality_by_'+col).itertuples()):
        rows.append([label,v.runs,v.points,f'{v.rank:.2f}',pct(v.top_half),pct(v.first)])
h.append(table(['分组','运行数','点数','真实平均名次','进前四','当代第一'],rows))
h.append('''<p>后期产生的点更多，但跨代近重复增加，进入前四的比例下降。后续可优先单独验证同一区域没有新样本时是否仍需重复注入。当前实验没有加入这一限制，也无法单独确定它对评价次数的因果影响。</p>
<h2>三版本最终结果</h2><p>中位数（四分位距）。停滞列为 20 次中因停滞终止的次数，所有运行均保留。上下层误差分别取最终目标值与已知最优目标值的绝对差。</p>''')
rows=[]
for _,z in s.iterrows():
    row=['SMD'+str(z.SMD),z.variant]
    for j in ['upper_error','lower_error','UFE','LFE','TFE']:
        f=(lambda v:f'{v:.3e}') if 'error' in j else fmt
        row.append(f(z[j])+' ('+f(z[j+'_IQR'])+')')
    rows.append(row+[int(z.flat_progress)])
h.append(table(['问题','版本','上层误差','下层误差','UFE','LFE','TFE','停滞'],rows))
h.append('''<h2>显著性与实现约定</h2><p>同一问题按种子配对，双侧 Wilcoxon 符号秩检验，忽略零差值，绝对值相同时取平均秩。每个对照、每项指标分别对 8 个问题作 Holm 校正，显著性水平 0.05。误差取以 10 为底的对数，下限 1e−16，评价次数用原值。另附原尺度敏感性复核。负秩二列相关系数表示 I7 倾向更小。复用的运行耗时仅供参考。</p>''')
for ref in ['A0','A1']:
    h.append('<details><summary>I7 对 '+ref+' 的配对检验</summary>')
    h.append(table(['问题','指标','胜/平/负','效应量','原始 p','校正 p','结论'],[['SMD'+str(z.SMD),z.metric,f'{z.wins}/{z.ties}/{z.losses}',f'{z.rank_biserial:.3f}',f'{z.p:.5g}',f'{z.p_holm:.5g}',sig(z)] for z in t[t.ref==ref].itertuples()]))
    h.append('</details>')
h.append('''<p>第 10 代结束后开始建模。全局档案保留每代精化后的种群记录及另行真实评价的外部精英。每区域取距离采样均值最近的至多 40 条数据，采用 A1 的最小二乘、设计矩阵与 Hessian 检查。每个子区域至少 12 条。划分时统计区域全部样本，均衡度相同时优先选相对原变量跨度最长的维度，然后按维号。</p>
<p>预测值按原始 UF 降序排列，按距当前均值第 40 近样本距离的 1% 在同代去重。预测点必须在问题边界内，只有严格落在来源区域内部才可划分。每轮最多选 4 点、保留 8 个活跃区域。有效点超限时未入选的有效区域暂停预测但仍接收样本，第一版未设自动恢复规则。无法预测的区域继续占用活跃名额。终止代未使用的模型不计入诊断。</p></html>''')
(out/'report.html').write_text('\n'.join(h),encoding='utf-8')
with ZipFile(out/'I7_tables.zip','w',ZIP_DEFLATED) as z:
    for path in sorted(out.glob('*.csv'))+[out/'report.html']:z.write(path,path.name)
