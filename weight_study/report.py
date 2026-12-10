from pathlib import Path
import sys
import pandas as pd

root=Path(sys.argv[1])
out=root/'analysis'
def read(name):return pd.read_csv(out/(name+'.csv'))
def table(df):return df.to_html(index=False,border=0,na_rep='—',float_format=lambda v:f'{v:.4g}')
runs=read('runs');stats=read('wilcoxon_holm')
status=runs.assign(stalled=runs.termination_reason.eq('flat_progress')).groupby('variant').agg({'upper_success':'sum','lower_success':'sum','joint_success':'sum','stalled':'sum'}).reset_index()
status.columns=['版本','上层达标次数','下层达标次数','联合达标次数','停滞次数']
mech=read('diagnostics_overall_all')[['variant','upper_angle','turn_over90','rank34_share','rank34_projection','improved3']]
mech.columns=['版本','上层转角（度）','超过90°比例','后两名步长占比','后两名方向投影占比','后3代改善概率']
def refs(scope):
    tests=stats[(stats['sample']==scope)&(stats.reference=='A0')&(stats.metric!='runtime_seconds')]
    rows=[]
    for (v,m),g in tests.groupby(['variant','metric']):
        groups=['、'.join('SMD'+str(i) for i in g.loc[g.symbol==sym,'SMD']) or '—' for sym in ['+','-']]
        rows.append([v,m,*groups])
    return table(pd.DataFrame(rows,columns=['版本','指标','显著更优','显著更差']))
html='''<!doctype html><html lang="zh"><meta charset="utf-8"><title>BL-CMA-ES 父代重组权重实验</title><style>
body{font:16px/1.65 system-ui;max-width:1120px;margin:4% auto;padding:0 20px;color:#18354b}table{border-collapse:collapse;width:100%;font-size:14px}td,th{padding:5px 9px;text-align:right;border-bottom:1px solid #d7e0e5}th{background:#ebf1f4}img{width:100%}h2{margin-top:38px}a{color:#146382}</style>
<h1>父代重组权重对 BL-CMA-ES 求解性能的影响</h1>
<p>SMD1–SMD8，2+3 维，每题 20 个配对种子。五个版本各 160 次，共 800 次完整运行。</p>'''
html+=Path(__file__).with_name('findings.html').read_text()
html+='<h2>实际权重和相关参数</h2><p>上层采样和更新在 5 维联合空间执行，父代数为 4。原始对数权重归一化后按 α 与均匀权重混合。步长和协方差学习率及两条进化路径使用混合后的有效选择质量。下层按 3 维原公式运行。比较包含权重及其依赖参数的共同影响。</p>'
html+=table(pd.read_csv(root/'weights.csv')[['variant','alpha','w1','w2','w3','w4','mueff','cc','cs','c1','cmu','damps']])
html+='<p>正式实验前通过 SMD1 的 α=0 复现及五组权重检查。正式实验中逐一核对全部 160 个 A0 种子的个体坐标和适应度、排序、权重、均值、步长、协方差、路径、终止原因和评价计数，均与原始记录一致。五版本轮换运行顺序，各自实测耗时。</p>'
html+='<h2>最终精度与评价次数</h2><p>逐题单元格为 20 次运行中位数（四分位距）。精度列为绝对误差，联合达标要求两层误差均小于 10⁻⁶。每次运行先计算 TFE，再做分位数汇总。</p>'+table(read('逐题精度与评价次数'))+table(status)
html+='<h2>双侧配对 Wilcoxon 检验</h2><p>以独立种子为配对单位，每题、每个终值指标对五版本间的 10 个比较做 Holm 校正，显著性水平 0.05。双方联合达标子集单独校正，小样本和成功条件筛选限制其解释。完整检验表包含六指标、原始及校正后 p 值、配对差方向和秩二列相关。</p><a href="wilcoxon_holm.csv">全部检验</a> · <a href="significance_counts.csv">+/=/− 汇总</a><h3>相对 A0，全部运行</h3>'+refs('all')+'<h3>相对 A0，双方联合达标</h3>'+refs('both_success')
html+='<h2>父代贡献与稳定性</h2><p>下面各量先在运行内汇总，再在 160 次运行间取中位数。移动长度占比取各加权上层向量的长度；投影占比允许负值，表示与最终移动方向相反。后续改善是观察性关联。终止代无父代更新，未观察到的后续代按缺失处理。</p>'+table(mech)
stage=read('diagnostics_overall_stage')[['variant','stage','upper_angle','rank34_share','improved3','upper_diversity','sigma_before']]
stage.columns=['版本','阶段','转角（度）','后两名步长占比','后3代改善概率','上层种群间距','步长']
html+='<p>阶段按每次运行实际 UFE 跨度事后三等分。种群间距为上层 8 个个体的 28 个两两欧氏距离的均值。</p>'+table(stage)
html+='<h2>均值、步长、多样性与收敛曲线</h2><p>二维均值轨迹使用每题编号 1 的配对运行。其他曲线为至少 10 次实际覆盖的运行中位数，已停运行只贡献到实际终止预算。</p>'
for name in ['means','sigma_before','upper_diversity']+[m+'_by_'+b for b in ['UFE','LFE','TFE'] for m in ['upper_error','lower_error']]:
    html+=f'<img src="figures/{name}.png">'
(out/'父代重组权重实验报告.html').write_text(html+'</html>')
