"""Write the Chinese report and link its supporting tables and figures."""
import sys
from pathlib import Path
from html import escape
import pandas as pd

out=Path(sys.argv[1])
def data(name):return pd.read_csv(out/(name+'.csv'))
def table(df,labels):
    return df[list(labels)].rename(columns=labels).to_html(index=False,border=0,na_rep='—',float_format=lambda v:f'{v:.4g}')
def link(name,title):return f'<a href="{name}">{escape(title)}</a>'
def paragraph(s):return '<p>'+s+'</p>'
def heading(s):return '<h2>'+s+'</h2>'
def filtered(name):
    frame=data(name);return frame[frame.stage=='all'].copy()
def pct(frame,cols):
    a=frame.copy()
    for c in cols:a[c]=a[c].map(lambda n:f'{100*n:.1f}%')
    return a
def sig_list(t,reference,metric,result):
    x=t[(t.reference==reference)&(t.metric==metric)&(t.result==result)]
    return '、'.join('SMD'+str(i) for i in x.SMD) or '—'
w=data('逐问题终值');r=data('runs');t=data('wilcoxon_holm').query('subset=="all"')
events=data('injection_events');d=filtered('injection_distribution_overall').iloc[0]
f=filtered('model_funnel_overall');com=filtered('cross_model_overall').iloc[0]
doc=['<!DOCTYPE html><html lang="zh-CN"><meta charset="utf-8"><title>D4 双 RBF 多点注入实验</title><style>body{max-width:1240px;margin:36px auto;padding:0 22px;color:#1f2937;font:16px/1.65 system-ui,sans-serif}h1,h2{color:#183953}h2{margin:36px 0 10px}table{font-variant-numeric:tabular-nums;border-collapse:collapse;font-size:14px;margin:12px 0 22px}td,th{padding:4px 10px;border:1px solid #d0dae1;text-align:right}th{background:#e9f0f5}a{color:#155ca0}img{width:100%}details{margin:10px 0}</style><h1>双 RBF 多预测点注入实验（D4）</h1>']
doc += [paragraph('SMD1–SMD8，上下层维度 2+3，每题 20 组配对种子。新运行 D4 共 160 次。逐份核对上一轮七个对照的配置、随机种子与计时记录，复用 1,120 条终值。'),
        paragraph('<b>主要发现</b>　两个模型的第二、第三预测点在真实评价和父代选择中都有独立贡献。D4 相对 D3 在八题上的 UFE、LFE、TFE 均未达到校正后的显著差异。SMD8 的下层误差显著降低，联合达标却从 7/20 降到 3/20。当前结果支持继续研究注入数量的取舍，尚不足以用 D4 全面替换 D3。'),
        heading('最终精度与评价次数'),paragraph('表中为 20 次独立运行的中位数（IQR）。每次先计算 TFE = UFE + LFE，再汇总。上下层分别以最终绝对误差小于 10⁻⁶ 判为达标。原算法的精度早停检查使用上层误差，所以目标触发终止的运行仍可能出现下层未达标。'),
        table(w[w['版本']=='D4'],{a:a for a in ['SMD','上层误差','下层误差','UFE','LFE','TFE','耗时_秒','联合达标数']}),
        paragraph(link('逐问题终值.csv','八版本完整终值表（含达标数）')+'　'+link('runs.csv','1,280 条逐次运行原始数据')+'　'+link('wilcoxon_holm.csv','全部显著性检验及效应量')),
        heading('与七个已有版本的配对比较'),paragraph('每题、每个指标使用相同种子的双侧 Wilcoxon 符号秩检验，剔除零差值并对并列绝对差取平均秩，使用精确符号分布。Holm 校正的检验族为该题、该指标、同一分析子集内的七个对照。秩二列效应量按 D4 减对照计算，负值有利于 D4。表中列出校正后 p < 0.05 的问题。运行时间采用同样的计时边界，历史机器负载和计时代价未能逐次核实，秒数和时间检验仅作描述性参考。')]
brief=[]
for ref in ['D3','C1','C2','D1','D2','A0','A1']:
    for direction in ['显著更优','显著更差']:
        brief.append([ref,direction]+[sig_list(t,ref,m,direction) for m in ['upper_error','lower_error','UFE','LFE','TFE']])
rows=pd.DataFrame(brief,columns=['参照','D4 方向','上层误差','下层误差','UFE','LFE','TFE'])
doc.append(table(rows,{a:a for a in rows}))
doc.append(paragraph('SMD1 是评价次数收益最清楚的问题。D4 相对 A0、C1、D1 的三种次数均显著更少，四个版本全部 20 次联合达标。SMD2 相对 A0 的评价次数更少，但联合达标为 5/20，A0 为 7/20；相对 A1 反而显著消耗更多评价。SMD3 相对 C1 次数更少，但联合达标从 15/20 降至 9/20。SMD8 相对 C1 的上层误差显著更大、下层误差显著更小。没有观察到相对空间覆盖单模型 C2 的显著评价次数优势。'))
doc += [heading('每代实际注入了多少个点'),
        paragraph(f'共有 {len(events):,} 个可执行注入的代和 {len(r[r.variant=="D4"]):,} 次独立运行。从使用第 10 代模型的第 11 代开始计入机会，终止后尚未使用的模型不会进入注入分母。以下比例先在每次运行内计算，再对运行等权平均。每代平均注入 {d.injected:.3f} 个，实际最大为 6；注入至少 4 个占 {d.four_or_more:.2%}。'),
        table(pd.DataFrame([{'实际注入数':k,'观测代数':int((events.injected==k).sum()),'运行等权占比':f'{d[f"k{k}"]:.2%}'} for k in range(7)]),{a:a for a in ['实际注入数','观测代数','运行等权占比']}),
        paragraph('两模型平均分别有 4.389、4.807 个端点通过质量筛选，模型内部去重后为 1.673、1.484 个，按每模型至多三个输出后为 1.639、1.389 个。跨模型去重每代仅移除 0.007 个。预测数量主要取决于每个模型自身能产生多少个不同端点。'),
        table(pct(pd.DataFrame([{'来源':['C1','C2'][c-1],**{f'输出{k}个':d[f'c{c}_n{k}'] for k in range(4)}} for c in [1,2]]),[f'输出{k}个' for k in range(4)]),{a:a for a in ['来源','输出0个','输出1个','输出2个','输出3个']}),
        paragraph(link('model_funnel_problem.csv','逐题、逐阶段模型数量与代价')+'　'+link('all_generation_distribution_problem.csv','含启动前正常采样代的注入比例')),
        heading('第二、第三预测点的真实贡献')]
q=filtered('point_quality_overall').merge(filtered('extra_vs_first_overall')[['point','win','rescue']],on='point',how='left')
for c in ['parent','generation_best','win','rescue']:q[c]=q[c].map(lambda v:'—' if pd.isna(v) else f'{v:.2%}')
doc += [table(q,{'point':'来源与模型内排名','represented_runs':'出现的运行数','fitness_rank':'平均种群排名','parent':'父代入选率','generation_best':'当代最优率','win':'真实 UF 高于同模型首选','rescue':'入选而首选落选'}),
        paragraph('P 表示最近邻模型，Q 表示空间覆盖模型。胜率只在同一代同一模型的首选和额外点均实际注入时计算，使用精化前的真实 UF。父代及补位比例只统计实际执行均值更新的代。真实选择使用原算法精化后的适应度。未出现某个排名的运行没有该排名的条件比例。'),
        paragraph(f'两模型在同代均有实际注入时，C2 的最佳真实 UF 胜过 C1 的比例为 {com.c2_better:.1%}。在均执行父代更新的这些机会中，仅 C1 来源入选占 {com.only_c1_parent:.1%}，仅 C2 来源入选占 {com.only_c2_parent:.1%}，两者同时入选占 {com.both_parent:.1%}。'),
        heading('注入数量、正常个体权重与后续收益')]
k=filtered('return_by_count_overall');k=k[k.injected>=2]
pc=['parent_rate','pred_parent_weight','normal_weight','gain_0_positive','gain_1_positive','gain_3_positive','gain_5_positive']
doc += [table(pct(k,pc),dict(zip(['injected','represented_runs']+pc,['注入数','有该数量的运行','预测点入选','预测总权重','正常总权重','当代改善','后1代改善','后3代改善','后5代改善']))),
        paragraph('当代改善比较本代结束与上代结束的历史最好真实 UF。后 h 代改善比较本代结束与第 t+h 代结束的历史最好真实 UF，只使用实际走完该窗口的运行片段。按前、中、后期分别比较两点代与六点代，两者后 5 代改善率依次为 46.7% 对 45.5%、44.3% 对 41.6%、46.2% 对 43.9%。各阶段覆盖六点代的运行较少，且同一阶段内仍有状态差异。原始改善量、正改善比例及可观察代数均已导出。六点代只剩两个正常个体，正常个体合计重组权重为 7.9%。同期 σ 较小，六点代的平均值约 0.110，两点代为 0.362。搜索进度和状态均有差异，无法据此估计多注入一个点的因果效果。'),
        '<img src="figures/injection_quality.png" alt="逐问题注入数、来源和重组权重">',
        heading('SMD7 与 SMD8')]
dist=filtered('injection_distribution_problem')
doc.append(table(pct(dist,['four_or_more','pred_parent_weight']),{'SMD':'问题','injected':'每代平均注入','four_or_more':'至少4个','pred_parent_weight':'预测总重组权重'}))
doc += [paragraph('SMD7 平均注入 3.05 个，至少四个占 32.4%，接近总体的 29.9%。D4 与 D3 的 TFE 中位数分别为 19,357 和 19,676，但配对差的中位数反而为 +643，Holm p = 1。两者上层均 12/20 达标，联合达标由 5/20 降至 2/20，各有 8 次停滞终止。双方同时联合达标仅 1 对。'),
        paragraph('SMD8 最容易产生多个点，每代 3.65 个，至少四个占 55.6%。D4 的 Q3 有 55.6% 的机会真实 UF 胜过 Q1，在 25.1% 的可更新共同机会中入选而 Q1 落选。D4 的 TFE 中位数从 D3 的 69,819 降至 48,398，但配对检验 Holm p = 0.291。上层误差中位数从 6.688×10⁻⁶ 增至 7.415×10⁻⁵（Holm p = 0.461），下层从 1.575×10⁻⁷ 降至 1.646×10⁻⁹（Holm p = 0.00226）。20 次中停滞终止由 13 次增至 17 次，联合达标由 7 次降至 3 次，双方同时达标仅 1 对。'),
        paragraph('SMD7、SMD8 当至少两个预测点同时进入父代时，实际均值上层位移与仅保留正常父代的加权位移方向平均相差约 55°、61°。少于两个预测父代时分别约 16°、19°。只计算两向量均非零的代。该角度衡量已发生更新的方向差异，无法单独判断是否更接近最优。'),
        paragraph('在 D3、D4 各 20 次运行都实际达到的最大共同 UFE 检查点，SMD7 在 163 UFE 时的上层误差中位数为 0.00416、0.00928。SMD8 在 740 UFE 时分别为 2.90×10⁻⁴、1.60×10⁻⁴。SMD8 的早段优势没有延续为更高的终止达标率。各曲线取预算内最近一个已经结束的代。'),
        heading('进化阶段与研究判断')]
stage=data('injection_distribution_overall');stage=stage.set_index('stage').loc[['early','middle','late']].reset_index();stage.stage=['前期','中期','后期']
doc += [table(pct(stage,['four_or_more','pred_parent_weight']),{'stage':'阶段','injected':'平均注入','four_or_more':'至少4个','pred_parent_weight':'预测总权重'}),
        paragraph('阶段按模型生成时相对 UFE 进度事后等分，第 10 代结束为起点、实际终止为终点。四点及以上更常出现在中后期。额外点有独立父代价值，但现有数据不支持始终注入全部点能普遍提高最终效率。动态数量控制值得作为后续假设，尤其可在相同 SMD8 状态和预算下对比保留全部点与保留更多正常个体；本轮数据无法确定最佳上限。'),
        heading('收敛曲线与原始记录'),paragraph('每条曲线按真实预算对齐。各检查点取当时仍有观测的运行中位数，图中仅展示至少 10 次运行有观测的区间。所有实际检查点及样本量见 CSV。')]
for b in ['UFE','LFE','TFE']:
    doc.append(f'<details><summary>按 {b} 比较上下层误差</summary>')
    for m,label in [('upper_error','上层'),('lower_error','下层')]:
        doc.append(f'<img src="figures/{b}_{m}.png" alt="{b}{label}误差曲线">')
    doc.append('</details>')
doc.append(paragraph('每题的 runs、generations、individuals、models、descent、distances CSV 分别保存终值、实际更新、八个个体、训练样本及输出、梯度下降接受轨迹、点对距离与夹角。每个 SMD*_D4_run*.mat 保留完整配置、每代两套模型及所有试探步。RF 为下层求解器自身的终止标志；未额外计算每个候选下层解与条件最优解的距离。'))
doc.append(paragraph('正确性检查使用 SMD1 的一次运行。双方首个共同状态的 200 个候选、两模型各 5 个起点、终点和代理调用数可复现。逐代用原 C1、C2 单模型接口重建出相同训练样本和三点输出，重建不消耗真实评价且不改变全局随机数状态。试运行实际出现六点注入。正式运行逐代核验总种群为 8、注入位置、模型内排名、跨模型去重以及 UFE/LFE 对账。'))
for name,label in [('injection_events.csv','逐代注入、权重及后续收益'),('prediction_points.csv','所有实际预测点的真实 UF/LF/RF 和父代权重'),('extra_vs_first_problem.csv','同模型额外点的逐题逐阶段补位率'),('direction_problem.csv','上层均值更新方向'),('matched_budget_medians.csv','共同预算精度'),('followup_counts.csv','未来窗口的样本数量'),('convergence.csv','所有收敛检查点'),('D4_comparison.mat','MATLAB 汇总')]:
    doc.append(paragraph(link(name,label)))
(out/'D4双模型多点注入实验报告.html').write_text('\n'.join(doc)+'</html>',encoding='utf-8')
