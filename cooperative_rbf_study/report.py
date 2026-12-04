"""Render the seven-version results with run-level inference and explicit denominators."""
import sys
from pathlib import Path
import pandas as pd

out=Path(sys.argv[1])
def read(name):return pd.read_csv(out/(name+'.csv'))
def table(df):return '<div class="scroll">'+df.to_html(index=False,border=0,na_rep='—',float_format=lambda v:f'{v:.4g}')+'</div>'
def link(file,label):return f'<a href="{file}">{label}</a>'
r=read('runs');w=read('逐题终值');t=read('wilcoxon_holm');c=read('complementarity_run')
q=read('point_quality_run');a=read('complementarity_overall').set_index('metric').mean_over_runs
main=t[t.subset.eq('all')];d=main[main.variant.eq('D3')]
names=dict(upper_error='上层误差',lower_error='下层误差',UFE='UFE',LFE='LFE',TFE='TFE',runtime_seconds='耗时')
parts=[];put=parts.append
put('<h1>两个 RBF 模型各提供一个候选，能否提高双层求解效率？</h1>')
put('<p>无约束 SMD1–SMD8，维度（2+3），每题 20 个配对种子。七个版本在同一串行流程中轮换顺序重新运行。A0、A1、C1、C2 与上轮完整轨迹及终止评价计数已核对。</p>')
put('<p><strong>两个模型生成的预测点确实能在真实选择中互补；相对单个空间覆盖模型，双模型尚未表现出稳定的整轮效率优势。</strong> 在这一批运行中，D3 对 D1 在 SMD1–SMD3 显著节省 TFE；对 D2 没有一道题显著节省 TFE，且在七道题上显著耗时更长。D3、D1、D2 的上下层联合达标次数分别为 70、73、72，分母均为 160。</p>')
wins=d[d.reference.isin(['D1','D2']) & d.metric.eq('TFE') & d.result.eq('显著更优')]
loss=d[d.reference.isin(['D1','D2']) & d.metric.eq('TFE') & d.result.eq('显著更差')]
def which(df):return '、'.join(f'SMD{int(x.SMD)} 对 {x.reference}' for x in df.itertuples()) or '无'
put(f'<p>在同样的两个注入名额下，D3 相对 D1、D2 的 16 项逐题 TFE 比较中，显著减少 {len(wins)} 项（{which(wins)}），显著增加 {len(loss)} 项（{which(loss)}）。各问题的精度、终止原因和耗时见下表。</p>')
put('<h2>真实预测点的互补性</h2>')
put(f'<p>D3 共到达 {int(c.opportunities.sum()):,} 个可注入代，其中 {int(c.dual_injected.sum()):,} 代实际注入两点，{int(c.dual_updated.sum()):,} 代同时注入且发生父代选择。所有频率先在单次独立运行内计算，再对运行等权平均。生成率 C1 为 {a.c1_valid_all:.2%}，C2 为 {a.c2_valid_all:.2%}。两模型均产生有效首选点时，重复率为 {a.duplicates_conditional:.2%}；两点平均相距 {a.distance:.3f} 个当代预测半径，方向夹角平均 {a.angle:.1f}°。</p>')
for key,label in [('inject0_all','实际注入 0 点'),('inject1_all','实际注入 1 点'),('inject2_all','实际注入 2 点')]:
    put(f'<span>{label} {a[key]:.2%}　</span>')
rr=[]
for k,label in [('10','只有 C1'),('01','只有 C2'),('11','两者同时'),('00','两者均未')]:
    rr.append([label,f"{a['parent_'+k+'_conditional']:.2%}",f"{a['parent_'+k+'_all']:.2%}"])
put(table(pd.DataFrame(rr,columns=['进入父代的来源','以双点同代注入且执行更新为分母','以全部可注入代为分母'])))
put('<figure><img style="max-width:100%" src="figures/actual_complementarity.png" alt="分问题双点入选和真实胜率"></figure>')
ww=[]
for k in ['C1','C2','tie']:
    ww.append([k,f"{a['wins_'+k+'_conditional']:.2%}",f"{a['wins_'+k+'_all']:.2%}"])
put(table(pd.DataFrame(ww,columns=['精化前真实 UF 更优（tie 为相等）','以双点实际注入代为分母','以全部可注入代为分母'])))
qs=q.groupby('source')[['raw_rank','parent','weight','raw_best','signed_error_F','abs_error_F']].mean().reset_index()
put(table(qs.set_axis(['预测来源','平均真实排名','实际父代入选率','平均实际重组权重','当代真实最优率','平均有符号 F 误差','平均绝对 F 误差'],axis=1)))
put('<p>排名、预测误差及成为当代真实最优的条件是实际注入该来源；父代入选和重组权重还要求实际更新。F = −UF，有符号误差小于零表示预测偏乐观。精化前 UF 和实际选择使用的精化后排序均保存在逐点表中。原始 LF、RF 和下层评价次数可追溯，条件下层最优性误差未直接观测。</p>')
put('<h2>同注入上限与代理计算开销</h2>')
for v in ['D1','D2','D3']:
    rows=r[r.variant.eq(v)];put(f'<p>{v} 每次运行代理评价次数中位数 {rows.surrogate_evaluations.median():,.0f}，拟合与代理寻优耗时中位数分别为 {rows.fit_seconds.median():.4f} 秒、{rows.search_seconds.median():.4f} 秒（合并八题的描述量）。</p>')
put('<p>D1 与 D2 每代训练一个模型、设置五个起点，D3 每代训练两个模型、共十个起点。各版本的真实种群规模和最大上下层预算相同。因总代理预算不同，性能差异同时包含模型来源和计算投入的作用。</p>')
put('<h2>逐题最终精度、评价次数和时间</h2><p>每项为 20 次运行中位数（IQR）。TFE 按每个种子的 UFE + LFE 计算。上下层达标阈值均为误差严格小于 10⁻⁶。</p>')
for i in range(1,9):put('<h3>SMD'+str(i)+'</h3>'+table(w[w['问题']==f'SMD{i}'].drop(columns='问题')))
put('<h2>SMD7、SMD8 的双模型结果</h2>')
for i in [7,8]:
    x=r[r.SMD.eq(i)]
    for ref in ['C2','D1','D2']:
        test=d[(d.SMD==i)&d.reference.eq(ref)].set_index('metric')
        def val(v,k):return x.loc[x.variant.eq(v),k].median()
        suc=lambda v:int(x.loc[x.variant.eq(v),'joint_success'].sum())
        put(f'<p>SMD{i}，D3 与 {ref} 的联合达标分别为 {suc("D3")}/20、{suc(ref)}/20。上层误差中位数 {val("D3","upper_error"):.3g}、{val(ref,"upper_error"):.3g}（校正 p={test.loc["upper_error","p_holm"]:.4g}）；TFE 中位数 {val("D3","TFE"):,.1f}、{val(ref,"TFE"):,.1f}（校正 p={test.loc["TFE","p_holm"]:.4g}）。</p>')
term=read('termination');put(table(term[term.SMD.isin([7,8])].pivot_table(index=['SMD','variant'],columns='termination_reason',values='n',fill_value=0).reset_index()))
put('<p>SMD7 上 D3 对 D2 的上层误差、对 D1 的下层误差有显著改善，但相对两者的 TFE 均无显著差异。SMD8 上 D3 相对旧 C2 的上层误差中位数下降，但经 Holm 校正未达显著；与同上限的 D2 相比，D3 耗时显著更长，联合达标为 7/20 和 10/20。本批结果尚不足以确认 D3 能稳定缓解 SMD8 精度问题。</p>')
put('<h2>独立运行级配对检验</h2><p>双侧 Wilcoxon 符号秩检验，去除零差、并列绝对差赋平均秩、精确符号分布。对每个问题、每个指标的八个预设对比实施 Holm 校正，显著性水平 0.05。主分析使用全部 20 对；另附双方均联合达标的条件性分析及其有效对数。配对差和秩二列相关均按测试版本减对照版本计算。</p>')
sg=main[main.p_holm.lt(.05)][['SMD','variant','reference','metric','paired_median','rank_biserial','p_raw','p_holm','result']].copy()
sg.metric=sg.metric.map(names);put(table(sg))
put('<h2>原始结果与图</h2>')
for f,title in [('runs.csv','1,120 次运行原始结果'),('逐题终值.csv','逐题终值表'),('prediction_points.csv','实际注入的全部预测点'),('complementarity_run.csv','按独立运行的计数与分母'),('source_denominators.csv','两个来源相对于总机会及双点条件的入选与最优率'),('wilcoxon_holm.csv','全部检验及效应量'),('termination.csv','逐题终止原因'),('figures','UFE、LFE 收敛曲线和 MATLAB FIG'),('cooperative_rbf_summary.mat','MAT 汇总')]:
    put('<p>'+link(f,title)+'</p>')
put('<p>图中中位数只使用当时预算仍可观察的运行；各点至少有 10 次运行。模型训练记录、5 个起点与端点按问题保存在 models_SMD*.csv，完整试探路径、共享代理候选和原始更新状态保存在对应 MAT 文件中。</p>')
style='body{font:16px/1.6 -apple-system,BlinkMacSystemFont,sans-serif;max-width:1160px;margin:35px auto;padding:0 20px;color:#183242}table{border-collapse:collapse;width:100%;font-size:13px}td,th{padding:4px 7px;text-align:right;border-bottom:1px solid #ccd7db;white-space:nowrap}th{background:#eaf2f5}.scroll{overflow:auto;margin:14px 0}a{color:#145b79}h2{border-bottom:1px solid #ccc}'
(out/'双RBF协同注入实验报告.html').write_text('<!DOCTYPE html><html lang="zh-CN"><meta charset="utf-8"><title>双 RBF 协同注入实验</title><style>'+style+'</style><main>'+''.join(parts)+'</main></html>')
