from pathlib import Path
import pandas as pd,sys
a=Path(sys.argv[1])/'analysis'
def read(x):return pd.read_csv(a/(x+'.csv'))
def table(df):
    return df.to_html(index=False,border=0,float_format=lambda n:f'{n:.4g}',na_rep='—')
def show(name,fields,labels):
    df=read(name)[fields.split()]
    df.columns=labels.split()
    return table(df)
html="""<!doctype html><html lang="zh"><meta charset="utf-8"><title>代际选样与 RBF 预测质量</title>
<style>body{font:16px/1.7 system-ui;max-width:1150px;margin:4% auto;padding:0 2%;color:#142e44}table{width:100%;border-collapse:collapse;font-size:14px}th,td{padding:6px;text-align:right;border-bottom:1px solid #ccd8df}th{background:#eaf2f8}h2{margin-top:36px;color:#075566}img{width:100%}a{color:#176389}p{max-width:960px}</style>
<h1>代际分布与质量分层怎样影响 RBF 预测</h1>
<p>BL-CMA-ES · SMD1–SMD8 · 2+3 维 · 每题 20 次 · 6,313 个共同冻结状态</p>"""
html+=Path(__file__).with_name('结论.txt').read_text()
html+='<h2>共同冻结状态下的预测能力</h2><p>C1 选最近 40 条，C2 重视空间覆盖。F1 保留近 5 代全部个体，F2、F3、F4 每代分别取随机 4 人、前 4 名、排名 1、3、5、8 的个体。每个模型在相同均值和 C1 半径内使用相同 200 个候选位置，按原规则独立选起点。训练标记为精化后的 F = −UF。</p>'
html+=show('frozen_models_overall','variant fit_ok MAE RMSE spearman top25_MAE top25_scaled best_hit retained train_outside','版本 拟合率 MAE RMSE 排序相关 前25%误差 前25%标准化误差 最优命中率 保留点数 域外训练比例')
html+='<p>按代排除与任一训练点坐标相同的下一代正常个体。对剩余个体按首次真实 F 升序取前 25%，人数向上取整。标准化误差除以同状态 C1 训练 F 的标准差，原尺度误差同时保留。最优命中指预测最优者的真实值达到验证集最小值。先在运行内平均，再对运行等权平均。冻结预测点未经新增真实评价。</p>'
html+='<h2>较早样本与后期验证</h2><p>旧样本指距建模代 5–9 代的记录。距离单位为该状态 C1 半径。每次运行按第 10 代至实际终止的 UFE 进度三等分，仅用于事后描述。阶段 1、2、3 分别为前、中、后期。</p>'
z=read('frozen_stage_overall');z=z[z.variant.isin(['F2','F3','F4'])][['variant','stage','old_dist','old_outside','top25_scaled','best_hit','spearman']]
z.columns='版本 阶段 旧样本距离 旧样本域外比例 前25%标准化误差 最优命中率 排序相关'.split()
html+=table(z)
html+='<h2>真实注入与求解结果</h2><p>每次运行先计算 TFE = UFE + LFE。下表的评价次数列为与同种子 A0 的比值，先按题取中位数再对 8 题取均值。上下层分别要求绝对误差小于 10⁻⁶。A0、A1、C1、C2 复用旧记录。跨批次运行时间与代理开销仅作描述，导出和绘图期间存在并发负载。</p>'
html+=show('relative_cost_overall','variant UFE_ratio_to_A0 LFE_ratio_to_A0 TFE_ratio_to_A0 upper_success lower_success joint_success','版本 UFE比 LFE比 TFE比 上层达标率 下层达标率 联合达标率')
html+=show('injected_all_overall','variant fitness_rank selected_when_updated generation_best weight standard_abs_error','版本 真实排名 父代入选率 当代最优率 平均重组权重 标准化绝对误差')
html+='<p>按真实评价前的模型顺序定义 P1–P3。入选率和权重只统计发生更新的代。各版本独立进化，实测个体的比较包含轨迹差异。</p><h2>配对统计</h2><p>同一问题、同一随机种子配对。双侧 Wilcoxon 符号秩检验剔除零差，平秩取平均，按符号置换精确计算 p 值。每题每个指标在完整实验的 20 组比较内做 Holm 校正，双方联合达标子集另算。冻结与注入质量各校正 12 组。阈值 0.05。秩二列相关系数为正表示左侧数值更大。分母为 0 时留空。</p>'
for file,title in [('paired_wilcoxon_holm','终值与联合达标子集'),('frozen_paired_tests','冻结预测'),('injected_paired','实际注入'),('termination','终止原因'),('runs','全部运行原始数据')]:
    html+=f'<a href="{file}.csv">{title}</a>　'
html+='<h2>逐题中位数（四分位距）</h2>'+table(read('各问题最终精度与评价次数'))
html+='<h2>相同状态下的训练点和模型曲面</h2><p>每题选第 1 次运行最接近中期中点的状态。上图按真实 F 着色，下图是区域内代理 F 和下降轨迹。每组图的六个版本共用坐标范围和色标，红星表示保留点。完整训练图包含域外样本，等高线图放大预测区域。</p>'
for i in [1,7,8]:
    for kind in ['training','surface']:html+=f'<img src="figures/{kind}_SMD{i}.png">'
html+='<h2>可观察预算下的收敛曲线</h2><p>在每一预算取最近一次已完成代的记录，超出实际终止预算的运行不补值。每个绘图点至少有 10 次运行覆盖。</p>'
for b in ['UFE','LFE','TFE']:
    for m in ['upper_error','lower_error']:html+=f'<img src="figures/convergence_{b}_{m}.png">'
(a/'代际与质量分层实验报告.html').write_text(html+'</html>')
