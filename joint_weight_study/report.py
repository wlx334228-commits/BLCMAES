"""Create a standalone Chinese HTML report from verified early and fixed-budget tables."""
from pathlib import Path
from html import escape
import sys
import pandas as pd
import numpy as np

root=Path(sys.argv[1])
def read(mode,filename):
    return pd.read_csv(root/mode/'analysis'/(filename+'.csv'))
def table(data):
    return data.to_html(index=False,border=0,na_rep='—',float_format=lambda x:f'{x:,.5g}')
def link(path,label):
    return '<a href="'+path+'">'+escape(label)+'</a>'
def save(name,frame):
    frame.to_csv(root/name,index=False,float_format='%.15g')
names={'SMD':'问题','variant':'版本','upper_error':'上层误差','lower_error':'下层误差','UFE':'UFE','LFE':'LFE','TFE':'TFE','runtime_seconds':'秒',
       'joint_success':'联合达标','stalls':'停滞','p_holm':'Holm p','reference':'参照','metric':'指标','symbol':'方向',
       'rank_biserial':'秩效应量','paired_median':'配对差中位数'}
def show(frame):
    return table(frame.rename(columns=names))
def siglist(z,columns):
    if z.empty:return '<p>没有达到校正后的显著性阈值。</p>'
    return show(z[columns])
runs=read('early','runs');fixed=read('fixed','runs')
E=read('early','wilcoxon');T=read('fixed','wilcoxon')
fr=read('early','frozen_overall').query("subset=='both_without_first'")
observ=read('early','joint_by_run').query("subset=='both_without_first'").copy()
b=read('fixed','matched_budget_medians')
budgettests=read('fixed','checkpoint_tests')
early_int=read('early','interaction');fixed_int=read('fixed','interaction')
methods=['A0','G1','G2','D3','H1','H2']
results=[]
for v in methods:
    d=runs[runs.variant==v]
    row={'variant':v,**d[['upper_error','lower_error','UFE','LFE','TFE','runtime_seconds']].median().to_dict(),
        'joint_success':int(d.joint_success.sum()),'stalls':int(d.termination.eq('flat_progress').sum())}
    results.append(row)
overall=pd.DataFrame(results);save('早停总体描述.csv',overall)
primary=['SMD','variant','reference','metric','symbol','p_holm','rank_biserial']
parts=['''<!doctype html><html lang="zh-CN"><meta charset="utf-8"><meta name="viewport" content="width=device-width">
<title>双 RBF 注入与父代权重分散实验</title>
<style>body{font:16px/1.65 system-ui,sans-serif;color:#182b38;max-width:1180px;margin:36px auto;padding:0 22px}h1,h2{color:#173f59}h2{border-bottom:1px solid #cad7df;padding-top:12px}table{border-collapse:collapse;font-size:14px;margin:10px 0 20px}td,th{padding:4px 10px;text-align:right;white-space:nowrap}th{background:#234861;color:white}tr:nth-child(even){background:#eef3f6}a{color:#12638b}img{width:100%;max-width:1120px}details{margin:.8em 0}summary{cursor:pointer;font-weight:600}</style>
<h1>双 RBF 预测点注入与父代重组权重</h1><p>SMD1–SMD8，上层 2 维、下层 3 维。每题每种配置使用相同的 20 个种子。H1 和 H2 分别在 D3 上采用 α=0.25 和 0.50。D3 每个 RBF 最多注入一个点，每代最多注入两个。对应的无注入对照为 A0、G1、G2。</p>
<h2>原早停下的精度和评价次数</h2>''',show(overall),'''<p>表中误差、次数和耗时为每个版本 160 次运行的描述性中位数。联合达标和停滞为次数，分母均为 160。TFE 先逐次计算再汇总。下层误差为最终返回解相对 SMD 已知下层目标的绝对误差。六个版本合计 960 条早停记录，包括 640 条历史对照和 320 条新运行。</p>''']
early_med=read('early','逐题终值')
parts+=['<details><summary>逐题精度、次数及达标情况（各 20 次）</summary>',show(early_med),'</details>']
parts+=['<p>对 D3，H1、H2 的最终上下层误差及三个评价次数指标在八题上均未检出显著差异。对各自无注入对照，H1 相对 G1 在 5 题显著减少 TFE，H2 相对 G2 在 6 题显著减少 TFE。SMD7 的 H1 下层误差显著高于 G1；SMD8 的 H2 上层误差显著高于 G2。SMD8 上 H2 的早停 TFE 中位数为 50,010.5，20 次中 13 次因停滞终止，仅 7 次上下层均达标。G2 为 61,877 次、3 次停滞和 17 次联合达标。仅凭此题的评价次数无法认定 H2 加速。</p>']
parts+=['<details><summary>原早停七项对比的显著结果（精度、评价次数）</summary>',
    siglist(E[(E.symbol!='=')&(E.metric!='runtime_seconds')],primary),'</details>']
parts+=['<h2>两个预测个体进入父代且均非第一名</h2><p>固定 D3 原有父代、排名及实际截断步，重算一次均值更新。以下为先对每次有符合条件状态的运行取均值，再跨运行取中位数。投影比例可因向量抵消而小于 0 或大于 1。</p>',
    table(fr[['alpha','pred_weight','pred_projection2','pred_projection5','angle_from_original2','angle_from_original5']].rename(columns={
    'pred_weight':'预测总权重','pred_projection2':'上层方向投影比例','pred_projection5':'联合方向投影比例',
    'angle_from_original2':'上层方向偏转（度）','angle_from_original5':'联合方向偏转（度）'})),
    '<p>同一组真实父代上，即使第一名属于正常个体，提高 α 仍能明显提高两个预测个体对均值方向的实际投影。冻结后的新均值没有单独真实评价。</p>']
obs=[]
for v in ['D3','H1','H2']:
    a=observ[observ.variant==v]
    obs.append({'版本':v,'有该情形的运行':len(a),'代数合计':a.generation_count.sum(),
        '上层投影中位数':a.pred_projection2.median(),'联合投影中位数':a.pred_projection5.median(),
        **{f'后{h}代改善率':a['improved'+str(h)].mean() for h in [1,3,5]}})
parts+=['<h3>实际运行中的后续改善</h3>',table(pd.DataFrame(obs)),
    '<p>改善率为各运行内部符合该情形且具备足够后续代数的比例，再对有观测的运行等权平均。改善以已真实评价个体的历史最大 UF 衡量。后续 1、3、5 代改善率没有随 α 一致上升。不同版本此处经过不同搜索状态，不能将这些条件比率作为因果估计。</p>']
parts+=['<h2>相同真实评价预算</h2><p>另行完成六版本各 160 次运行，均实际消耗 2,500 UFE。保留下层终止条件。末代预算不足以执行完整种群及精化时，按原顺序真实评价剩余槽位，保留已评价候选与精英比较的结果，不进行末批分布更新。误差取实际返回的成对上下层结果。每个预算节点只使用截至该预算已记录的精英，不外推或插值。</p>']
z=b[(b.budget=='UFE')&(b.checkpoint==2500)&b.variant.isin(['D3','H1','H2'])]
parts+=['<details open><summary>2,500 UFE 时的逐题精度中位数</summary>',show(z[['SMD','variant','upper_error','lower_error','pairs']]),'</details>']
fx=T[(T.symbol!='=')&T.metric.isin(['upper_error','lower_error'])&T.reference.isin(['D3','G1','G2','H2'])]
parts+=['<h3>固定终点的显著精度差异</h3>',siglist(fx,primary)]
nodesig=budgettests[(budgettests.symbol!='=') & (budgettests.reference=='D3')]
parts+=['<details open><summary>预定共同预算节点，H1/H2 相对 D3 的显著精度差异</summary>',
    siglist(nodesig,['SMD','budget','checkpoint','variant','metric','symbol','pairs','p_holm']),'</details>']
parts+=['<p>固定终点六个性能指标的对比与多节点检验的校正范围不同。下限 1e-16 用于检验与图示，精度表保留原始误差。达到下限后，原始数值虽可继续下降，主要检验对其不再区分。每个节点的下限命中率、实际观察到的预算和配对种子分别见固定预算表。</p>']
parts+=['<h2>注入收益的交互检验</h2><p>逐问题逐种子计算无注入方法的指标减去相同权重有注入方法的指标，再减去 α=0 的注入收益。正值表示分散权重提高注入收益。误差使用 log10 尺度，其他指标保持原单位。下表列出排除运行时间后达到阈值的正交互。</p>']
for label,inter in [('原早停',early_int),('固定终点',fixed_int)]:
    sub=inter[(inter.p_holm<=.05)&np.isclose(inter.floor,1e-16,atol=0)&(inter.metric!='runtime_seconds')]
    parts+=['<h3>'+label+'</h3>',siglist(sub,['SMD','variant','metric','paired_median','rank_biserial','p_holm'])]
ci=read('fixed','checkpoint_interactions')
node_inter=ci[(ci.p_holm<=.05)&np.isclose(ci.floor,1e-16,atol=0)]
parts+=['<h3>共同预算节点的精度正交互</h3>',siglist(node_inter,['SMD','budget','checkpoint','variant','metric','paired_median','rank_biserial','p_holm']),
    '<p>该检验在每个问题和每层误差内合并校正 10 个节点 × 2 个交互对比。SMD5 在 40,000 LFE 时 H2 相对 G2 的双模型注入收益，显著大于 D3 相对 A0 的注入收益，两层均成立。SMD2 的 H1 在 500 UFE 节点也观察到下层精度的正交互。其他问题及节点各有不同表现。</p>']
parts+=['<h2>实验判断</h2><p>H2 对非首位预测父代的方向贡献最大，可作为研究多个候选共同更新的实验版本。原早停终值中，H1、H2 都没有表现出跨问题的额外注入收益。SMD5 的等预算上下层精度支持局部协同；SMD6 在 1,000 UFE 时 H2 上层误差反而显著高于 D3。H2 暂不能作为全部问题的默认权重。</p>',
    '<p>SMD8 在 2,500 UFE 终点，D3、H1、H2 上层误差中位数分别为 1.04e-8、1.78e-9、3.40e-9。按预定终点的七项对比校正，H1、H2 分别优于 D3。该问题的误差正交互检验未达阈值。固定 UFE 下 LFE 与 TFE 反映相同的额外开销差，两项显著结果只代表一次费用差异。更低的误差截断值 1e-100 检出 SMD1、SMD2 的个别微小误差正交互，详见敏感性表。</p>',
    '<p>校验覆盖 960 对早停和固定预算轨迹，原终止前 50,255 条共同代末精英误差及评价计数全部一致。条件性分析中，部分运行没有两个预测父代同时非首位的代数；各运行及每个未来窗口的实际分母保存在 joint_by_run.csv 中。</p>']
parts+=['<h2>方法与文件</h2><p>直接对比为每题每指标七个双侧配对 Wilcoxon 符号秩检验。正交互为同题同指标两个单侧检验。固定预算多节点对同题同层的十个节点与七组对比一起校正。均使用 Holm、阈值 0.05。并列绝对差取平均秩、排除零差、精确符号分布求值。表中加号表示左侧指标显著较低。运行时间对照跨批次及并行负载，尤其历史实测墙钟时间只作描述。两类精度分别检验。每条完整 MAT 的位置记在各协议运行级 CSV。</p>']
for mode,label in [('early','原早停'),('fixed','固定预算')]:
    parts+=['<h3>'+label+'</h3><p>']
    links=[('逐题终值.csv','逐题中位数与达标数'),('median_iqr.csv','中位数及四分位距'),('runs.csv','逐次原始结果'),
        ('wilcoxon.csv','直接比较 p 值与效应量'),('interaction.csv','交互效应与下限敏感性'),('joint_by_run.csv','逐次联合贡献'),('prediction_ranks_by_run.csv','各模型入选和排名')]
    if mode=='early':links+=[('frozen_by_run.csv','同一状态重算的结果')]
    else:links+=[('checkpoint_interactions.csv','共同预算的交互检验'),('matched_checkpoints.csv','同预算逐次原始精度'),('checkpoint_tests.csv','多节点检验')]
    parts+=[' · '.join(link(mode+'/analysis/'+f,l) for f,l in links),'</p>']
    for budget in ['UFE','LFE','TFE']:
        parts+=[f'<details><summary>{label}按 {budget} 的上下层收敛曲线</summary><img loading="lazy" src="{mode}/analysis/convergence_{budget}.png" alt="SMD1–8 收敛曲线"></details>']
parts+=['</html>']
(root/'双RBF注入与父代权重联合实验报告.html').write_text(''.join(parts),encoding='utf-8')
