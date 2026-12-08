"""Report for the completed SMD1–8 center study."""
from pathlib import Path
import pandas as pd
out=Path('results_rbf_centers/full')
def read(key):return pd.read_csv(out/(key+'.csv'))
def table(x):
    return x.to_html(index=False,border=0,float_format=lambda v:f'{v:.4g}',na_rep='—')
def image(key):
    assert (out/'figures'/(key+'.png')).is_file()
    return f'<img src="figures/{key}.png">'
p=read('points').query('variant=="E2"')
k=['SMD','run_no','source_generation']
dual=p[p.groupby(k).slot.transform('size')==2]
assert len(dual)==7044
quality=dual.groupby(['SMD','run_no','source'])[['parent','winner','rank','weight']].mean().reset_index()
quality.to_csv(out/'dual_quality_run.csv',index=False)
w=read('逐问题终值')
t=read('wilcoxon_holm').query('subset=="all"')
comparisons=[]
for (v,b),s in t.groupby(['variant','reference']):
    row={'比较':v+' 对 '+b}
    for m,key in zip(['upper_error','lower_error','UFE','LFE','TFE','runtime_seconds'],['上层误差','下层误差','UFE','LFE','TFE','耗时']):
        x=s[(s.metric==m)&(s.p_holm<.05)]
        row[key]='、'.join(('+' if a.rank_biserial<0 else '−')+str(a.SMD) for a in x.itertuples()) or '—'
    comparisons.append(row)
summary=pd.DataFrame(comparisons)
summary.to_csv(out/'显著性速查.csv',index=False,encoding='utf-8-sig')
g=read('geometry_overall').query("variant=='E2'").set_index('stage').loc[['early','middle','late','all']].reset_index()
cols={'stage':'阶段','SMD':'问题','distance':'中心距离','relative_distance':'相对中心距离','radius_ratio':'半径比','overlap':'样本重合率','iou':'区域交并比','point_gap':'相对点距','duplicate':'重复率','injected':'平均注入数'}
def geometry(x):
    return table(x[[c for c in cols if c in x]].rename(columns=cols).replace({'early':'前期','middle':'中期','late':'后期','all':'全程'}))
html=['''<!doctype html><html lang="zh"><meta charset="utf-8"><title>RBF 建模中心实验</title><style>body{max-width:1180px;margin:32px auto;font:16px/1.7 system-ui;color:#19334a;padding:0 16px}table{border-collapse:collapse;font-size:14px;font-variant-numeric:tabular-nums}th,td{border:1px solid #cedbe4;padding:5px 9px;text-align:right}th{background:#e5eef4}h2{margin-top:32px}img{width:100%;max-width:1030px}a{color:#156080}</style>
<h1>RBF 建模中心与最终求解表现</h1>
<p>在（2+3）维 SMD1–SMD8 上，E1 改用当代最优个体建模，相对 D1 的上下层误差和三项评价次数均未发现显著改善。E2 使用两个中心，两个预测点有时能互补，但在 SMD1–SMD3 比 D3 消耗更多总评价。现有结果支持继续把均值模型作为基线。</p>
<h2>最终结果</h2><p>每题每版 20 次独立运行，中位数（四分位距）。上下层误差各自小于 10⁻⁶ 计为达标。原算法精度早停只检查上层。每次运行先相加得到 TFE 后再汇总。</p>''',
table(w[w['版本'].isin(['E1','E2'])]),
'''<p><a href="逐问题终值.csv">九版本终值及达标数</a>　<a href="runs.csv">1,440 次运行</a>　<a href="termination.csv">终止原因</a></p>
<h2>14 组配对比较</h2><p>数字为 SMD 编号，+ 表示前者显著更低，− 表示显著更高，横线表示没有显著差异。每题每指标按相同种子的 20 对运行做双侧 Wilcoxon 符号秩检验，对 14 个指定对比统一做 Holm 校正，α = 0.05。零差值剔除，并列用平均秩，按符号的精确分布计算。秩二列效应量为负时前者更低。另列双方均达标子集，单独校正，仅作敏感性分析。历史对照的运行环境和负载不能完全核实，跨批次时间仅供描述。</p>''',
table(summary),
'''<p>相对 A0，E1、E2 在 SMD1、SMD2 的 UFE、LFE、TFE 均显著减少，SMD1 所有运行均联合达标。相对 A1，两个版本在 SMD1–SMD3 三类评价次数均显著增加。E2 相对 E1 的真实评价次数在八题均无显著改善，同批次耗时在 SMD1、2、3、5、6、7 显著增加。E2 每代最多执行十次梯度下降，E1 和 D1 各五次。</p>
<p><a href="wilcoxon_holm.csv">配对差、效应量、原始与校正 p 值</a></p>
<h2>两个中心是否探索了不同区域</h2><p>E2 每次同时拟合时，使用完全相同的已评价档案。只统计实际进入下一代的建模机会。先在每次运行内汇总，再等权平均。距离除以均值模型半径，半径比为最优个体半径除以均值半径。样本按代数和槽位识别，区域交并比通过 2,049 个切片位置对边界内圆域进行数值积分。前、中、后期按第 10 代结束至实际终止间的 UFE 进度等分。</p>''',
geometry(g),geometry(read('geometry_problem').query("variant=='E2' and stage=='all'").drop(columns='stage')),
'''<p>85.75% 的状态中两个样本集合至少有一条记录不同，但平均只更换约 2.6 条。约 89% 的首选点仍位于对方区域。虽然中心绝对距离从 0.310 降到 0.0074，相对距离从 0.232 变为 0.244，区域交并比从 76.0% 变为 74.5%。没有观察到后期两个区域进一步趋同。相同状态下的两模型输出直接用于几何诊断，未补做真实评价。</p>
<h2>两点同时注入后的真实表现</h2><p>6,959 个 E2 建模状态中，3,522 次实际同时注入两点。各运行等权的双点比例为 43.16%，与汇总代数直接相除的比例不同。去重优先保留均值模型，因此下表限定在两点共同出现的 158 次运行中。父代和权重仅统计实际更新代。</p>''',
table(quality.groupby('source')[['parent','winner','rank','weight']].mean().reset_index().replace({'mean':'均值','best':'当代最优'}).rename(columns={'source':'模型中心','parent':'入选率','winner':'当代最优率','rank':'平均排名','weight':'重组权重'})),
'''<p>最优个体模型的精化前 UF 胜率为 50.74%。它独自入选而均值点落选占 17.69%，反向为 16.48%。两者有补位机会，未证明改变中心能稳定提高搜索效率。重复被删的点没有单独真实质量。RF 是原求解器标志，不能据此确认条件下层最优误差。</p>
<h2>SMD7 与 SMD8</h2>''',
table(w[w.SMD.isin([7,8])&w['版本'].isin(['D1','D3','E1','E2'])]),
'''<p>SMD7 的 D1、D3、E1、E2 各有 8 次停滞。相对 D3，E2 联合达标由 5 次降至 3 次，TFE 中位数从 19,676 增至 20,664。相对 D1，E1 联合达标从 4 次增至 6 次，但未观察到评价次数优势。</p>
<p>SMD8 的两个区域差异最大。E2 相对 D3 下层误差显著降低（校正 p = 0.0133），上层误差中位数从 6.688×10⁻⁶ 增至 1.379×10⁻⁵，联合达标从 7 次变为 6 次，停滞从 13 次变为 14 次。E1 有 17 次停滞，仅 3 次联合达标。E2 的 TFE 虽低于 D3，校正后未达显著。当前结果不足以支持 SMD8 稳定加速。</p>
<h2>代表性局部曲面</h2><p>固定每题第 1 次运行，取最接近三个阶段中点的状态。左图为均值，右图为当代最优。每对共用原始物理坐标和 F = −UF 色标。圆点为训练样本，叉为中心，红星为模型首选点，虚线为圆域，彩色区域受变量边界限制。红星包含去重前的预测位置。</p>''']
for i in [1,7,8]:html.append(image('regions_SMD'+str(i)))
html.append('<h2>收敛曲线</h2><p>预算内取最近已完成代的误差，截止该运行真实终止点。图中每个检查点至少仍有 10 次运行可观察，后段样本组成可能变化。</p>')
for b in ['UFE','LFE','TFE']:
    html+= [image(b+'_'+m+'_error') for m in ['upper','lower']]
html.append('''<h2>复现说明</h2><p>使用第 t 代采样前均值和精化后实际适应度第一名。两模型使用同一私有随机序列，越界时按各自边界独立剔除。以原始坐标距离不超过均值半径的 0.01 为重复。E1 的均值区域仅事后恢复用于几何比较。SMD1 先验证两版的最近邻、半径、反归一化、去重与实际替换，首次均值建模复现 D1 起点和首选点。正式运行核对全部 1,120 个历史对照配置与种子，逐次核对种群规模和评价次数。</p><p>逐题模型文件含 40 条训练样本、去重前首选点和预测值。路径文件保存接受步，运行 MAT 还保存所有试探步。模型代 t 对应注入代 t+1。<a href="points.csv">真实个体记录</a>　<a href="centers.csv">中心与区域</a>　<a href="convergence.csv">收敛数据</a></p></html>''')
(out/'建模中心实验报告.html').write_text('\n'.join(html),encoding='utf8')
