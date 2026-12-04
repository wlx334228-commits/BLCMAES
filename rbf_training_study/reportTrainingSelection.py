"""Build the Chinese report for the SMD1–8, 20-seed study from its verified exports."""
from pathlib import Path
from html import escape
import sys
import pandas as pd

d=Path(sys.argv[1])/'analysis'
def read(stem):return pd.read_csv(d/(stem+'.csv'))
def tab(df):return '<div class="scroll">'+df.to_html(index=False,border=0,na_rep='—',float_format=lambda x:f'{x:.4g}')+'</div>'
def link(file,txt):return f'<a href="{file}">{escape(txt)}</a>'
def img(name,cap):return f'<figure><a href="figures/{name}.png"><img alt="{escape(cap)}" src="figures/{name}.png"></a><figcaption>{escape(cap)}</figcaption></figure>'
def roundcols(df):return df.round(4)
text=[]; put=text.append
fv=read('frozen_models_overall'); ft=read('frozen_paired_tests'); runs=read('runs'); tests=read('paired_wilcoxon_holm')
v=read('verification'); m=read('frozen_pair_overall'); d1=read('run_diagnostics'); rp=read('injected_rank_overall')
w=read('各问题最终精度与评价次数')
main=tests[tests['sample'].eq('all')]; c1=main[main.reference.eq('C1') & main.p_holm.lt(.05)]
metrics={'upper_error':'上层误差','lower_error':'下层误差','UFE':'UFE','LFE':'LFE','TFE':'TFE','runtime_seconds':'耗时（秒）'}
put('<h1>历史训练样本如何影响 RBF 预测与 BL-CMA-ES 求解</h1>')
put('<p>无约束 SMD1–SMD8，上层 2 维、下层 3 维。6 个版本，每题每版本 20 个配对种子。</p>')
put('<p><strong>C2 的空间覆盖筛选提高了局部预测能力，完整求解的收益随问题而变。</strong> SMD1 上，C2 在相同的联合达标次数下显著节省评价。SMD2 上，评价数减少伴随下层精度变差。SMD8 上，C2、C3 的最终上层误差均显著高于 C1。本轮证据支持把 C2 作为预测质量对照，尚不足以用它统一取代最近邻策略。</p>')
put('<h2>实验对照与数据核验</h2>')
put(f'<p>回放 {v.frozen_states.sum():,} 个实际用于下一代的 B1 源状态，核验 {v.verified_model_searches.sum():,} 次模型搜索。C1 的 40 条训练记录、5 个起点、梯度下降端点、最终预测值及保留位置均逐状态与 B1 对齐。六版本共核验 {v.complete_runs.sum()} 次完整运行、{v.true_population_records.sum():,} 条种群个体记录。A0、A1、C1 共 {v.verified_old_controls.sum()} 次运行与上一轮对应版本逐代种群 UF、轨迹记录及最终 UFE、LFE 一致。</p>')
put('<p>A0 每代使用 8 个正常个体。A1 最多注入 1 个二次曲面预测点。C1–C4 每代最多注入 3 个来自同一三次核 RBF 的不同预测点。C1 选最近 40 条，C2 从最近 1 条开始按最大最小距离补 39 条，C3 先选最近 20 条再补 20 条，C4 选最近 16 条、剩余中真实 UF 最高的 12 条，再按距离补 12 条。每一条都有唯一的代数和槽位编号；相同坐标的不同评价记录按原规则保留。C4 的优质样本已逐状态回查真实 UF。</p>')
put('<p>原档案保留最近 10 代。候选池上限为 120，冻结回放中实际为 80–86 条。各版本共享以最近 40 条中最远一条定义的物理预测半径、同一 200 个候选位置、0.05 起点间距、每起点 30 次梯度更新与 90 次代理评价上限、0.01 端点去重半径。选出的 5 个起点随拟合结果变化。每次完整运行在自身轨迹上生成和评价个体。</p>')
put('<h2>冻结状态下的模型可靠性</h2>')
x=fv[['variant','MAE_common_scale','spearman','retained','convergence_rate','duplicate_rate','outside_rate','condition']].copy()
x.columns=['版本','标准化 MAE','Spearman','平均保留点数','起点收敛率','端点对重复率','凸包外比例','拟合条件数'];put(tab(x))
put('<p>验证集取下一代已真实评价的正常个体，排除与四种训练集任一上层坐标相同的样本。同一状态使用完全相同的验证槽位和真实 F。先还原到 F = −UF，再计算 MAE、RMSE；标准化 MAE 统一除以该状态最近 40 条样本的 UF 标准差。每个状态先聚合，再在每次主运行内聚合，最后对 160 次运行等权。凸包外比例按有保留点的状态计算；端点对重复率以 5 个起点的 10 对端点为分母。原始尺度、训练误差和各阶段结果另附。</p>')
put('<p>C2 在 8/8 个问题上显著降低标准化 MAE，在 SMD1–SMD5、SMD7 上显著提高排序相关。C2 的前、中、后期标准化 MAE 分别约为 0.253、0.242、0.257，C1 为 0.370、0.402、0.447。C2 提升了覆盖范围，但同一模型的端点更常重复，平均可保留点数随之减少。</p>')
put(img('frozen_validation','四种策略在同批冻结状态上的留出预测质量与端点指标'))
put('<h3>不同训练集是否会产生不同预测位置</h3>')
m=m.copy();m['组合']=m.strategy1.map(lambda x:f'C{x}')+' / '+m.strategy2.map(lambda x:f'C{x}')
put(tab(m[['组合','overlap_fraction','p1_distance','closest','duplicate_pair_rate']].set_axis(['策略','训练样本重合率','两首选点距离','最近端点距离','跨模型端点对重复率'],axis=1)))
put('<p>距离以同一代的预测半径为单位。C1 与 C2 仅约四分之一的训练记录重合，两模型首选点平均相距约 0.465 个半径。位置差异说明改变样本能产生不同候选。冻结状态下新端点的真实上下层评价未知，因此无法据此判断两个模型联合注入的收益。</p>')
put(img('surface_SMD8','SMD8 第一次运行中最接近搜索进度中点的真实状态。四幅图共用原始 F 色标，黑点为可见训练样本，白色方块与折线为保存的起点与路径，红星为保留点。单位圆是原预测半径。'))
for n in [1,7]:put(link(f'figures/surface_SMD{n}.png',f'SMD{n} 同条件曲面')+'　')
put(img('frozen_point_locations','所有冻结状态下实际保留的预测点分布，每个版本按自身保留点总数归一化。该图按点计数。'))
put('<h2>实际注入后的六版本结果</h2><p>每个单元格为 20 次运行的中位数（四分位距）。TFE 先按每次运行计算 UFE + LFE，再统计分位数。上下层目标误差分别严格小于 10⁻⁶ 计为达标。实际耗时包含该版本的建模、寻优和在线记录，同一串行实验入口按种子轮换版本顺序；另行读取 MAT、导表和绘图的时间在外。计时结果适用于本次执行环境。</p>')
for s in range(1,9):put('<h3>SMD'+str(s)+'</h3>'+tab(w[w['问题'].eq(f'SMD{s}')].drop(columns='问题')))
put('<h3>跨问题的相对开销</h3><p>每个种子与相同问题、相同种子的 A0 配对相除，再取题内中位数，最后对八题等权平均。1 对应 A0。成功率以每个版本的 160 次真实运行统计。</p>')
put(tab(read('relative_cost_overall').set_axis(['版本','相对 UFE','相对 LFE','相对 TFE','相对耗时','上层成功率','下层成功率','联合成功率'],axis=1)))
put('<p>'+link('significance_across_problems.csv','各版本在八题上的显著更优／无显著差异／显著更差计数')+'　'+link('figures/convergence_UFE_upper_error.png','按 UFE 查看上层收敛')+'　'+link('figures/convergence_LFE_lower_error.png','按 LFE 查看下层收敛')+'</p>')
put('<h2>配对显著性与终止原因</h2><p>对每个问题、每个指标，以相同种子配对，做双侧 Wilcoxon 符号秩检验。去除零差，平局赋平均秩，枚举符号和的精确分布。每个问题每个指标对预设的 14 组比较执行 Holm 校正，阈值 0.05。冻结诊断按同样规则对 6 组模型比较校正。不同指标分别检验。差值方向为表中版本减参照，效应量为配对秩二列相关；终值越小越好。配对差中位数与两个版本中位数之差可能不同。</p>')
ts=c1[['SMD','variant','metric','median_paired_difference','rank_biserial','p_raw','p_holm','result']].copy();ts['metric']=ts.metric.map(metrics)
put(tab(ts.set_axis(['问题','相对 C1','指标','配对差中位数','效应量','原始 p','Holm p','方向'],axis=1)))
put('<p>完整检验表含所有显著和无显著差异的比较，以及双方联合达标种子子集；后者属于条件性描述，很多问题配对数很小。对照 A1，本轮 C1–C4 没有在任何问题上显著减少 TFE。显著节省评价、同时两层都达到同等要求的证据最明确的是 SMD1 的 C2 对 C1，UFE 中位数 299.5 降至 276.5，LFE 中位数 19,754 降至 18,833.5，两组均 20/20 联合达标。SMD2 的 C2 虽显著减少 LFE、TFE，但下层误差显著变大，联合达标从 8/20 降为 0/20。</p>')
put('<h3>SMD7 与 SMD8</h3><p>SMD7 的 C1、C2、C3、C4 的 TFE 中位数依次为 20,278、20,328、20,756、19,873.5。各改进版本相对 C1 的 TFE 校正 p 均为 1，联合达标依次为 4、6、5、4 次。C4 的中位数较低，但现有运行不足以认定有稳定优势。</p>')
put('<p>SMD8 的 C2、C3 相对 C1 上层误差显著增大，校正 p 分别为 0.00553、0.01451。C1、C2、C3、C4 的停滞终止分别为 9、16、14、13 次，联合达标分别为 9、4、6、7 次。C3 的 TFE 中位数最低，但相对 C1 未显著，且上层精度下降。只有 2–3 对种子在 C1 和相应替代策略下均联合达标，精度达标后的效率比较仍缺少样本。</p>')
put('<h2>注入个体的真实质量</h2>')
put(tab(rp[['variant','model_rank','standard_abs_error','selected_when_updated','beats_P1','rescues_P1']].set_axis(['版本','模型排序','标准化绝对误差','父代入选率','真实 UF 胜过 P1','入选而 P1 落选'],axis=1)))
put('<p>P1 至 P3 按真实评价前的代理预测 F 排序，各排名仅在实际注入该点的代数上统计，父代指标只用发生更新的代数。先在各运行内统计，只有产生相应排名的运行参与其平均。C2 的首选点父代入选率更高，次选点也有时补偿首选点，但这些局部改善没有转化为跨问题一致的求解收益。有符号误差定义为预测 F 减真实 F，负值表示模型偏乐观。个体的真实条件下层最优性差距缺少直接记录，记为缺失。保留的 LF、RF 和精化记录可用于检查求解状态。</p>')
put('<h2>结果文件</h2><ul>')
for path, title in [('各问题最终精度与评价次数.csv','逐问题中位数、IQR 及达标数'),('runs.csv','960 次独立运行原始终值'),('paired_wilcoxon_holm.csv','全部配对检验、效应量与成功子集'),('termination.csv','终止原因'),('frozen_paired_tests.csv','冻结模型独立运行级检验'),('training_record_checks.csv','训练记录编号、外部精化记录与 C4 质量优先项核验'),('frozen_selected_lower_status.csv.gz','冻结状态训练记录的真实 UF、LF、RF'),('full_selected_lower_status.csv.gz','完整算法训练记录的真实 UF、LF、RF'),('frozen_retained_points.csv','所有冻结模型保留点坐标及代理 F'),('convergence.csv','按实际观察预算汇总的精度、风险集大小'),('figures/','可查看的 PNG 和可编辑 MATLAB FIG'),('training_selection_summary.mat','MATLAB 汇总'),('../frozen/','冻结状态、四组训练样本、模型参数和寻优轨迹'),('../full/','完整逐运行 MAT、逐代 CSV 和真实注入记录')]:put('<li>'+link(path,title)+'</li>')
put('</ul><p>曲线只在实际观察到的预算范围内使用最近一次已评价种群精英的误差。每个绘图点至少有 10 次运行在该预算下仍可观察，越靠后曲线所覆盖的种子可能越少。</p>')
style='body{font:16px/1.65 -apple-system,BlinkMacSystemFont,sans-serif;color:#172e40;max-width:1180px;margin:36px auto;padding:0 22px}h1{font-size:30px}h2{margin:2em 0 .5em;border-bottom:1px solid #bdccd3}h3{margin:1.45em 0 .4em}table{border-collapse:collapse;white-space:nowrap;font-size:13px;font-variant-numeric:tabular-nums;width:100%}td,th{padding:5px 8px;text-align:right;border-bottom:1px solid #dce4e7}th{background:#e9f1f4}td:first-child,th:first-child{text-align:left}.scroll{overflow-x:auto;margin-bottom:12px}img{max-width:100%;height:auto}figure{margin:1.4em 0}figcaption{font-size:14px;color:#476372}a{color:#17547b}'
(d/'RBF历史训练样本筛选实验报告.html').write_text('<!doctype html><html lang="zh-CN"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1"><title>RBF 历史训练样本筛选实验</title><style>'+style+'</style><main>'+''.join(text)+'</main></html>',encoding='utf-8')
