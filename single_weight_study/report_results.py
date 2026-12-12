"""Build a self-contained Chinese report from the paired study tables."""
from pathlib import Path
import pandas as pd

root = Path('results_single_weights')
parts = ['''<!doctype html><html lang="zh-CN"><meta charset="utf-8"><title>单、双 RBF 与父代权重实验</title>
<style>body{font:16px/1.65 system-ui;max-width:1180px;margin:40px auto;padding:0 20px;color:#192b38}h1,h2{color:#173e58}table{border-collapse:collapse;font-size:14px}td,th{padding:4px 10px;border-bottom:1px solid #dde5eb;text-align:right}th{background:#eef3f6}summary{cursor:pointer}a{color:#006580}</style>
<h1>单、双 RBF 与父代重组权重对照实验</h1>
<p>SMD1–SMD8，维度（2+3），每题 20 个配对种子。双模型能稳定增加两个预测个体共同参与更新的机会，但这些机会只在部分问题上转化为真实评价次数优势。现有结果不足以支持双模型在分散权重下普遍优于单模型。</p>
<h2>同一权重下的性能</h2>
<ul><li>原始权重下，早停 D3 比最近邻 D1 在 SMD1、SMD3 同时减少 UFE 和 LFE，在 SMD2 减少 LFE。对空间覆盖 D2，早停 D3 在 SMD7 的上层误差更小。固定 2500 UFE 后，SMD6 的 D3 比 D2 消耗更多 LFE，SMD8 的 D3 上层误差更大。</li>
<li>α=0.25 时，早停 H1 在 SMD1 比最近邻 H3 少用 UFE（272 对 289.5）。在 SMD5，H1 上层误差为 5.21×10⁻⁷，空间覆盖 H5 为 2.58×10⁻⁷，H1 显著较差（校正 p=0.0292）。固定 UFE 后 H1 在 SMD1、SMD2 比两种单模型均少用 LFE。</li>
<li>α=0.50 时，早停 H2 在 SMD1 比 H4 少用 UFE 和 LFE，两者均有 20/20 次上下层联合达标。固定 2500 UFE 后，SMD8 的 H2 上层误差为 3.40×10⁻⁹，H4 为 4.02×10⁻¹⁰，H6 为 7.14×10⁻¹⁰。H2 分别显著较差（校正 p=0.0119、0.0483）。三者均有 20/20 次达标。</li>
<li>SMD7 对比较对象十分敏感。早停 H2、H4、H6 的 UFE 中位数为 267、284.5、263，联合达标分别为 8、3、3 次。H2 相对两个单模型的早停终值精度和评价次数均未检出显著差异。SMD8 的早停 H2 有 13/20 次停滞，评价次数应结合固定预算结果解读。</li></ul>
<h2>权重分散与协同收益</h2>
<p>早停时，各预测机制相对自身原始权重，显著差异集中于 H4 对 D1：SMD3 的 LFE、TFE 降低，SMD1 的上层误差增加。固定预算时，SMD8 的 H1 对 D3 上层误差下降，H4 对 D1 上下层误差均下降。单模型本身也可受益于权重变化。</p>
<p>按同种子计算“单模型减双模型”的收益，再扣除原始权重下的同一收益。固定预算终点，SMD1 的 H2 相对空间覆盖单模型额外节省的 LFE 配对差中位数为 847，校正 p=0.0132。固定 UFE 下 TFE 给出同一个计数差。固定预算中间节点，SMD2 的 UFE=500，H1 相对空间覆盖单模型在上层误差上的交互增益为 0.840 个 log10 单位（配对差中位数，校正 p=0.00790）。早停终点另有 SMD1 的 H2 相对最近邻单模型上层误差交互显著（p=0.0112）。这些结果支持局部收益，未形成跨问题稳定的精度优势。</p>
<h2>两个预测点的实际作用与开销</h2>
<p>各运行先统计第 11 代起实际执行分布更新的代数，再取运行间中位数。早停 H2 有两个预测点同时进入父代的比例为 52.4%，H4 为 18.8%，H6 为 8.3%。仅看确实注入两点的代，该比例分别为 52.7%、50.0%、60.0%。双模型能更经常提供两个有效预测点；条件子集中的入选率没有显示双模型一致领先。</p>
<p>在两点均注入的条件下，SMD1 中 H2、H4、H6 随后五代出现历史最佳真实 UF 改善的比例中位数均为 100%；SMD6 则分别为 88.1%、89.4%、96.4%。此指标使用所有已评价 UF 的历史最大值，包含下层精化前的评价，不能代替最终返回解的精度。不同版本的条件子集来自各自轨迹，无法将后续变化归因于某个预测点。</p>
<p>早停条件下，每次运行的代理评价次数中位数分别为 H2 22,543.5、H4 15,523.5、H6 8,588。双模型每代最多使用 10 个下降起点，单模型最多 5 个，注入上限均为 2。在 SMD1 等问题上可以观察到真实评价节省；现有证据不足以支持在所有问题上承担额外的代理成本。历史对照与新增运行来自不同执行批次，计时检验仅作描述性参考。</p>
<h2>统计口径与复核</h2>
<p>按问题和种子配对。终值按每个问题、每个指标、每组研究问题的 6 项双侧符号秩检验作 Holm 校正，4 项交互增益作单侧检验并单独校正。固定预算节点的同一族同时纳入 10 个节点，直接对照校正 60 项，交互校正 40 项。上下层误差分别检验，使用 log10(max(误差,10⁻¹⁶))；原始误差保留在终值表。小于下限的差异在检验中并列。未检出差异不能证明等效。TFE 先按次计算。预算节点使用该预算之前最近的实测记录，仅使用全部 12 个版本均覆盖的种子。</p>
<p>原始权重、轻度与中度权重分别对应无代理 A0/G1/G2、最近邻 D1/H3/H4、空间覆盖 D2/H5/H6 和双模型 D3/H1/H2。新增 640 次早停运行和 960 次固定预算运行，其余复用存档。SMD1 的四次零权重复现校验通过。两组协议的 1,920 对运行在共同终止代之前，共 97,832 个代末的误差与计数逐项一致。</p>''']
for mode,title in [('early','原有早停'),('fixed','固定 2500 UFE')]:
    base=Path(mode)/'analysis'
    parts.append(f'<h2>{title} · 逐题终值</h2><p>每格为 20 次独立运行的中位数（四分位距）。联合达标为种子数，分母为 20。</p>')
    a=pd.read_csv(root/base/'逐题终值.csv')
    for s,g in a.groupby('SMD'):
        tab=pd.DataFrame({'版本':g.variant})
        for key,label in [('upper_error','上层误差'),('lower_error','下层误差'),('UFE','UFE'),('LFE','LFE'),('TFE','TFE'),('runtime_seconds','秒')]:
            fmt='.3g' if key in ['upper_error','lower_error','runtime_seconds'] else ',.2f'
            tab[label]=[f'{v:{fmt}} ({w:{fmt}})' for v,w in zip(g[key],g[key+'_IQR'])]
        tab['联合达标']=g.joint_success
        parts.append(f'<details><summary>SMD{s}</summary>{tab.to_html(index=False)}</details>')
    for fn,label in [('runs','逐种子终值与 MAT 路径'),('terminal_tests','终值配对检验'),('terminal_interactions','交互检验'),('ablation_025','轻度分散消融'),('ablation_050','中度分散消融'),('contributions_by_problem','按题父代贡献与后续改善'),('candidate_quality_by_problem','按来源及排名的真实评价与预测误差')]+([('budget_tests','共同预算节点检验'),('budget_interactions','共同预算节点交互')] if mode=='fixed' else []):
        parts.append(f'<a href="{base}/{fn}.csv">{label}</a>　')
    parts.append('<p>收敛曲线（上下层误差，按权重分面）</p>')
    for tag in ['000','025','050']:
        for axis in ['UFE','LFE','TFE']:
            parts.append(f'<a href="{base}/convergence_{axis}_a{tag}.png">α={int(tag)/100:g} · {axis}</a>　')
        parts.append('<br>')
(root/'单模型与双模型对照报告.html').write_text('\n'.join(parts)+'</html>',encoding='utf8')
