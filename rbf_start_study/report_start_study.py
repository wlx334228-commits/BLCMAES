from pathlib import Path
import html,sys,json
import pandas as pd
import numpy as np
out=Path(sys.argv[1]); off=out/'frozen'; full=out/'full'
def read(d,n):return pd.read_csv(d/(n+'.csv'))
def write(title,label,d,sections):
    body=''.join('<h2>'+h+'</h2>'+b for h,b in sections)
    content=f"""<!doctype html><html lang="zh"><meta charset="utf-8"><title>{title}</title><style>
    body{{max-width:1280px;margin:40px auto;padding:0 24px;font:16px/1.65 system-ui;color:#182b34}}
    table{{border-collapse:collapse;font-size:14px}}th,td{{border:1px solid #ccd6dc;padding:4px 9px;text-align:right}}
    th{{background:#e8f1f3}}img{{max-width:100%;height:auto}}h2{{margin-top:2em}}</style>
    <h1>{title}</h1><p>{label}</p>{body}</html>"""
    (d/'中文分析报告.html').write_text(content)
def table(df,cols):
    return df[list(cols)].rename(columns=cols).to_html(index=False,border=0,float_format=lambda x:f'{x:.4g}',na_rep='—')
def pics(names):
    return ''.join(f'<img src="figures/{n}.png" alt="{n}">' for n in names)
def link(name,title):return f'<a href="{name}.csv">{title}</a>'
audit=json.loads((out/'audit.json').read_text())
F=read(off,'search_overall');F=F[F.stage=='all']; fs=read(off,'search_problem'); fs=fs[(fs.stage=='all') & fs.SMD.isin([7,8])]
S=read(off,'start_source_overall');S=S[(S.variant=='B3') & (S.stage=='all')]
C=read(full,'prediction_quality_overall');C=C[C.variant.isin(['B1','B2','B3'])]
T=read(full,'terminal_summary')
term=read(full,'paired_terminal');sig=term[(term.p_holm<.05)&(term.subset=='all') & term.reference.isin(['B1','B2']) & term.metric.isin(['UFE','LFE','runtime_seconds','upper_error','lower_error','joint_success'])]
P=read(off,'paired_search');focus=P[(P.p_holm<.05) & (P.metric.isin(['start_mean','retained','duplicate_conv_rate']))].copy()
focus['方向']=np.where(focus.median_paired_difference>0,'增加',np.where(focus.median_paired_difference<0,'减少','中位差为零'))
F1=F.set_index('variant')
def field(v,k):return F1.loc[v,k]
desc=f"""160 条原 A4 轨迹共有 {audit['frozen_states']} 个实际用于下一代的源状态。每个状态恢复同一组 40 条历史记录、同一 RBF 和同一批 200 个候选。B1 的端点与原记录最大坐标差为 {audit['largest_replay_endpoint_error']:.3g}。冻结比较额外真实 UFE、LFE 均为 0。"""
funnel={'variant':'策略','start_mean':'起点间距','converged':'一阶收敛数','pre_dedup':'筛选通过','distinct':'去重后','retained':'保留','retained_converged':'保留且收敛','retained_approximate':'保留且近似','duplicate_rate':'全部端点对重复率','duplicate_conv_rate':'均收敛时重复率','duplicate_unconverged_rate':'均未收敛时重复率'}
eff={'variant':'策略','surrogate_evals':'每状态代理评价','points_per_100_evals':'每百次代理评价保留点','better_vs_B1':'优于 B1 比例','worse_vs_B1':'差于 B1 比例','outside_fraction':'训练凸包外比例','select_seconds':'选择起点（秒）','gd_seconds':'梯度下降（秒）'}
diag=[('同一冻结模型的配对结果',table(F,funnel)+pics(['funnel_and_termination','start_distance_distribution'])),
      ('代理寻优效率与覆盖',table(F,eff)+"""<p>最优值只比较两边都至少有一个可用端点的状态，差异超过 10⁻⁸ 个标准化 F 单位才记为优或劣；F 越小越好。百次评价保留数包含 200 点粗筛成本。端点满足一阶条件仍不足以证明严格局部极小。</p>"""),
      ('B3 知识起点',table(F[F.variant=='B3'],{'center_available':'中心可用率','population_best_available':'种群最优可用率','training_best_available':'训练最优可用率','extra_pool_fill':'额外补位均数'})+
       table(S,{'source':'实际起点来源','converged':'收敛率','retained':'最终保留率','first':'成为 P1 比例','evals':'单起点评价次数'})+
       '<p>表中来源表现以该类起点被接受为分母。重复检查按中心、种群最优、训练集最优的先后次序执行，后两者重合时记在种群最优名下。</p>'),
      ('SMD7、SMD8 与阶段差异',table(fs,{'SMD':'问题',**funnel})+table(read(off,'search_overall').query("stage!='all'"),{'stage':'阶段','variant':'策略','start_mean':'起点间距','retained':'保留数','retained_converged':'其中已收敛','duplicate_conv_rate':'已收敛对重复率'})+
       '<p>从第 10 代末至本次实际终止 UFE 的区间按三等分划阶段。先在运行内按阶段统计，再对独立运行平均。'+link('search_problem','八个问题分阶段完整表')+'</p>'),
      ('配对检验',table(focus,{'SMD':'问题','variant':'版本','reference':'比较版本','metric':'指标','方向':'方向','p_holm':'校正 p'})+
       '<p>每题 20 个种子配对。每个问题、每项指标对三组比较做 Holm 校正。上表列出三个重点指标达到 0.05 的比较。'+link('paired_search','完整检验')+'</p>'),
      ('冻结 RBF 上的实际寻优路径',"<p>每题选第一个种子中最接近中段预算中点的状态，同一行三图共用同一曲面。空圈为起点，实线为实际接受的移动，叉号为端点；全部回溯试探保存在各状态 MAT 中。</p>"+pics(['paths_SMD1','paths_SMD7','paths_SMD8']))]
diag.insert(0,('同一模型上，B2 分散起点最有效',f"""<p>B2 将平均起点间距从 {field('B1','start_mean'):.3f} 提高到 {field('B2','start_mean'):.3f}，8 题的运行级配对检验均显著。两个起点均收敛时，端点重合率由 {field('B1','duplicate_conv_rate'):.2%} 降至 {field('B2','duplicate_conv_rate'):.2%}，其中 SMD2–8 通过校正。每代平均保留数只从 {field('B1','retained'):.3f} 增至 {field('B2','retained'):.3f}；满足一阶条件的保留点由 {field('B1','retained_converged'):.3f} 增至 {field('B2','retained_converged'):.3f}，近似点反而略少。新增的不同端点主要来自已收敛点。B3 在间距、总体重复率及保留数量上居于两者之间。</p>
<p>B2 在相同上限下平均使用 {field('B2','surrogate_evals'):.1f} 次代理评价，每百次得到 {field('B2','points_per_100_evals'):.3f} 个保留点，三种策略中最高。但其最佳标准化模型目标相对 B1 改善的状态约 {field('B2','better_vs_B1'):.1%}，变差的约 {field('B2','worse_vs_B1'):.1%}；模型值平均差很小。B2 只保留一个预测质量最好的原起点，其他四个分散起点有机会错过 B1 找到的更低模型值。B2 凸包外保留点比例升至 {field('B2','outside_fraction'):.1%}，B1 为 {field('B1','outside_fraction'):.1%}。凸包外是样本覆盖指标，单凭这一项不能断定预测错误。</p>
<p>B3 的训练集最优起点在能够使用时约 40% 被最终保留，约 27% 产生 P1。B3 最佳模型值改善的状态约 {field('B3','better_vs_B1'):.1%}，变差约 {field('B3','worse_vs_B1'):.1%}。SMD8 有一个有意义的例外：B2 降低了端点重合率，但同一冻结状态的平均保留数从 2.085 降到 2.046。重复率降低并不保证能通过原有质量筛选。</p>"""))
write('冻结 RBF 上的起点选择比较',desc,off,diag)
metrics={'SMD':'问题','variant':'版本','upper_error':'上层误差','lower_error':'下层误差','UFE':'UFE','LFE':'LFE','runtime_seconds':'时间（秒）','joint_success_count':'双层达标 /20'}
controls=T[T.SMD.isin([7,8])]
detail=term[(term.SMD.isin([7,8])) & term.variant.isin(['B2','B3']) & (term.reference=='B1') & term.metric.isin(['UFE','LFE'])]
rt=read(full,'runs'); group=rt.groupby('variant')
pooled=group[['upper_error','lower_error','UFE','LFE','runtime_seconds']].median().reset_index()
pooled['joint_success_count']=pooled.variant.map(group.joint_success.sum())
fullparts=[('五个版本的最终结果',table(pooled,{k:v.replace('/20','/160') for k,v in metrics.items() if k!='SMD'})+
           '<p>上表是全部 160 次运行的描述性中位数，各问题难度差异较大，显著性按问题分别判断。下表给出每题 20 次的中位数和共同达标次数。'+link('terminal_summary','逐题中位数与 IQR')+'　'+link('runs','800 次原始运行')+'</p>'+table(T,metrics)),
           ('P1、P2、P3 的真实评价',table(C,{'variant':'版本','model_rank':'预测排名','rank':'真实选择排名','parent_rate':'父代入选率','generation_best':'当代最优率','beats_P1':'真实 UF 优于 P1','rescues_P1':'入选且 P1 落选','dist_to_P1':'与 P1 距离','angle_to_P1':'与 P1 方向夹角','absolute_error_std':'标准化绝对误差','error_F_std':'预测 F 减真实 F'})+pics(['candidate_quality'])+
            '<p>父代以实际更新且对应候选存在为分母；终止代没有父代更新。P2/P3 的胜率只与同代 P1 比较。更负的模型误差表示对最小化目标 F 更乐观。入选率和误差先在每个运行内汇总。实际 RF 来自下层求解器停止判断，每个 UX 的真实下层最优差值未由求解器返回，候选表对应列留空。</p>'),
           ('策略间显著差异', table(sig,{'SMD':'问题','variant':'版本','reference':'对照','metric':'指标','median_paired_difference':'配对差中位数','p_holm':'校正 p'}) if len(sig) else '<p>B1、B2、B3 相互比较的终值指标均未通过校正。</p>'),
           ('SMD7 与 SMD8',table(controls,metrics)+table(detail,{'SMD':'问题','variant':'版本','reference':'对照','subset':'配对子集','metric':'指标','n':'有效对数','median_paired_difference':'配对差中位数','p_holm':'校正 p'})+
            '<p>both_success 只含同一种子下双方上下层最终误差都小于 10⁻⁶ 的运行。成功率的变化和停止原因应与评价次数一起阅读。'+link('termination_counts','各停止原因的次数')+'</p>'),
           ('收敛过程与耗时',pics(['convergence_UFE','convergence_LFE','terminal_upper_error','terminal_lower_error','terminal_UFE','terminal_LFE','terminal_runtime_seconds'])),
           ('配对与计时口径','每题各版本同种子配对。双侧 Wilcoxon 符号秩检验，剔除零差、并列绝对差取平均秩；每题、每指标、每个子集对全部 10 个版本对做 Holm 校正。差值为列出的版本减对照。只给至少三对样本的检验。耗时来自本轮同机串行重跑，每个种子轮换版本顺序，包含模型拟合和轨迹记录，排除文件保存和画图。收敛图只覆盖所有种子和版本均实际到达的预算。'+link('paired_terminal','全部配对检验'))]
fullparts.insert(0,('真实优化结果与候选贡献',"""<p>三种 RBF 策略逐题比较，最终上下层误差、UFE、LFE、耗时和双层达标率，没有一项在 B1、B2、B3 之间通过本轮 Holm 校正。数据支持改变起点能影响注入个体的组成，目前没有足够证据把 B2 或 B3 作为更快的完整算法。A1 的跨题 UFE、LFE 和耗时中位数均最低；比较最终精度时还需看逐题结果和成功率。</p>
<p>完整运行中，B1、B2、B3 平均实际注入 1.581、1.686、1.666 个点。B2 的 P3 入选率约 50.5%，低于 B1 的 64.8%；B3 则达到 74.0%。在存在 P3 且执行父代更新的代中，B3 的 P3 入选且 P1 落选的比例为 35.6%，支持第 3 个点具有互补价值。在 SMD4，B3 相对 B1 的 P3 入选率通过配对检验（校正 p≈0.035）；其他题应按配对表解读。不同运行产生 P3 的状态和次数不同，这个条件性比较不能量化去掉 P3 后的算法效果。</p>
<p><b>SMD7</b> 上 B2 的 UFE 中位数仅比 B1 少 2.5 次，双层达标从 4/20 降至 1/20。B3 与 B1 均 4/20，B3 的 UFE 中位数为 301.5，B1 为 292。<b>SMD8</b> 上 B1、B2、B3 的双层达标依次为 9/20、4/20、9/20；B2 上层误差中位数达到 1.71×10⁻⁵。B2 和 B3 在本题均消耗更多 UFE 和 LFE。共同达标种子仅有 B2/B1 四对、B3/B1 六对，均未显示替代策略的评价次数优势。</p>
<p>若目标是扩大同一代理模型上寻优的覆盖范围，B2 有直接证据。若目标是获得与 P1 互补的真实候选，B3 的 P3 更值得关注。若目标是减少完整优化的真实评价次数及耗时，当前结果支持继续保留原对照。</p>"""))
write('实际注入后的完整算法比较','SMD1–SMD8，2+3 维，每题每版本 20 次，共 800 次独立优化。A0、A1、B1 已逐次核对旧实验的逐代种群 UF 和最终误差、UFE、LFE。',full,fullparts)
