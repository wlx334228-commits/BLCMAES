"""Generate the Chinese results page and audit the full per-run exports."""
from pathlib import Path
import pandas as pd
import numpy as np
root=Path('results_i2')
def read(name):
    return pd.read_csv(root/(name+'.csv'))
r=read('runs')
g=read('generations')
s=read('summary')
p=read('points')
tests=read('wilcoxon')
tree=read('tree_runs')
a=read('archive')
nodes=read('nodes')
sp=read('splits')
for file in r.mat_file:
    assert Path(file).is_file()
# Check row identity, parent labels, region membership, immutable cuts and child cooldown.
assert not a.duplicated(['seed','generation','slot']).any()
assert a.label.eq(a['rank']<=2).all()
assert nodes.query('axis>0').groupby(['seed','id'])['cut'].nunique().le(1).all()
children=nodes.query('parent!=0 and generation==created')
delay=sp.merge(children[['seed','id','count','created']],on=['seed','id'])
assert (delay.total-delay['count']>=8).all()
assert (delay.generation>delay.created).all()
assert p.loc[p.parent.notna(),'parent'].eq(p.loc[p.parent.notna(),'rank']<=4).all()
src=g.query('has_next==1 and generation>=10')
details=read('models').merge(src[['seed','generation','attempted']],on=['seed','generation'],suffixes=('','_total'))
duals=details.query('attempted_total>=2 and attempted==1')
duals.to_csv(root/'multi_region_audit.csv',index=False)
assert len(duals)==46 and duals.valid.sum()==7 and p.priority.max()==1
assert p.shape[0]==4068 and len(src)==6445
def table(df):
    return df.to_html(index=False,border=0,justify='right',float_format=lambda x:f'{x:.4g}')
body=['''<!doctype html><html lang="zh-CN"><meta charset="utf-8"><meta name="viewport" content="width=device-width"><title>I2 在线空间划分与局部二次预测</title>
<style>body{font:16px/1.7 system-ui;max-width:1180px;margin:32px auto;padding:0 22px;color:#203545}
h1,h2{color:#143853}table{border-collapse:collapse;width:100%;font-size:14px;display:block;overflow-x:auto}
td,th{padding:5px 11px;white-space:nowrap;text-align:right}th{background:#214361;color:white}tr:nth-child(even){background:#eff5f7}
img{width:100%;height:auto}a{color:#00677d}summary{cursor:pointer}p{max-width:92ch}</style>
<h1>在线空间划分产生了有用的单点，尚未形成双区域共同注入</h1>
<p>在 SMD1–SMD8 的（2+3）维实验中，I2 相对 A0 在五题同时显著减少 UFE 和 LFE，另在 SMD4 显著减少 LFE。相对 A1，八题均未检出评价次数优势，SMD1 两项计数显著增加。现有证据支持局部二次预测的可行性，尚不足以支持用 I2 替换 A1。</p>
<h2>空间树在哪里起作用</h2>
<p>160 次运行中，126 次发生分裂，34 次一直使用根节点。最终有 1、2、3、4 个叶节点的运行分别为 34、4、121、1 次。全部 249 次分裂集中于第 10–16 代。结构能够保留和追加，实际分裂主要发生在搜索早期。最大深度 2 和子节点至少 20 条记录共同限制了细分。</p>
<p>从第 10 代结束到倒数第二代共有 6,445 次生成下一代的机会。按机会合计，3 次没有区域满足建模要求，6,419 次仅一个，23 次有两个。双区域建模仅发生于 8 次独立运行。46 次双区域内的拟合中，30 个曲面没有严格的 UF 极大值，9 个驻点越出所属叶节点。其余 7 个有效点分布在 7 个不同的代，因此没有可计算的双点间距。合成测试验证了同代两个有效点能实际替换种群中两个槽位。</p>
<p>最近十代优秀比例整体固定为 25%，正好等于区域启用阈值。若只有两个叶节点且都有近期样本，两个节点要同时达到 25%，各自比例必须恰好为 25%。更多叶节点也可能因近期样本集中而只有一个区域满足要求。分裂收益反映历史标签差异，无法保证形成多个近期优质区域。</p>
<p>全部机会中，2,377 次注入 0 个，4,068 次注入 1 个，0 次注入 2 个。910 个点来自根节点，3,158 个来自分裂后的叶节点。按运行等权平均，0、1、2 点占比分别为 28.73%、71.27%、0%。根节点单点占全部机会的运行均值为 13.46%。在能够执行父代选择的代，预测个体入选率的运行均值为 85.21%，预测个体成为当代第一的比例均值为 58.57%。</p>
<p>在各自有观测的运行内先计算比例，叶节点预测点的父代入选率均值为 87.59%，根节点为 79.20%。两组搜索状态、运行及触发代不同，这一观察不能单独说明分裂提高了单点质量。按运行平均，树维护耗时约 11.1 毫秒，局部拟合约 9.9 毫秒。不同批次的总耗时仅作参考。</p>
<h2>最终精度和真实评价次数</h2>
<p>每题 20 次配对种子。每格为中位数（四分位距），上下层误差分别取绝对值，TFE 在每次运行内计算。联合达标要求两项误差均小于 10⁻⁶。A0、A1 与 I2 的联合达标总次数依次为 81、76、76，分母各为 160。SMD1 三者均 20/20 达标，I2 相对 A0 减少评价，但比 A1 消耗更多。SMD7 的 I2 有 8 次停滞且仅 5 次联合达标。SMD8 的 I2 有 11 次停滞、9 次联合达标，A0 与 A1 各有 13 次联合达标。SMD8 评价次数中位数较低，不能据此判定加速。</p>''']
out=s[['SMD','variant']].rename(columns={'variant':'版本'}).copy()
for k,label in [('upper_error','上层误差'),('lower_error','下层误差'),('UFE','UFE'),('LFE','LFE'),('TFE','TFE'),('seconds','秒')]:
    fmt='.3g' if k in ['upper_error','lower_error','seconds'] else 'g'
    out[label]=[f'{v:{fmt}} ({w:{fmt}})' for v,w in zip(s[k],s[k+'_IQR'])]
out['联合达标']=s.joint_success
out['停滞']=s.flat_progress
body.append(table(out))
body.append('''<h2>配对统计</h2><p>同题同种子双侧 Wilcoxon 符号秩检验。每个对照和指标单独对八题做 Holm 校正，显著性水平 0.05。检验用误差 log10(max(误差,10⁻¹⁶))，次数和计时用原单位。效应量为配对秩二列相关，负值倾向 I2。+、=、− 表示 I2 显著更好、未检出显著差异、显著更差。未检出差异不能证明等效。时间含日志开销，历史对照为独立批次。</p>''')
body.append(table(read('test_counts').rename(columns={'ref':'对照','metric':'指标'})))
body.append('<h2>各题的树与预测表现</h2><p>以下是运行级比例的均值。建模与注入以有下一代的机会为分母，入选率排除未执行分布更新的终止代，拟合成功指系数可估计；曲率和驻点约束单独统计。</p>')
body.append(table(read('tree_summary')[['SMD','leaves','multiple_models','fit_rate','valid_per_attempt','root_prediction','inject0','inject1','inject2','parent','best']].rename(columns=dict(leaves='最终叶数',multiple_models='多区域建模率',fit_rate='拟合成功率',valid_per_attempt='有效点率',root_prediction='根节点预测率',inject0='0点',inject1='1点',inject2='2点',parent='入选率',best='当代第一率'))))
body.append('''<h2>复现与数据口径</h2><p>复用经参数与种子核对的 A0、A1 存档。I2 取父代选择用的真实适应度排名，前两名标 1。每代 8 条记录，精化后每个槽位保留一次。第 10 代结束首次检查分裂并准备第 11 代。建模使用 A1 同一时点的采样均值，叶内取最近 20–40 条，坐标按选中样本最大欧氏距离归一化，拟合 UF 极大值。A1 的可信距离默认无额外有限上限。I2 加入叶节点和原始边界检查，右子树严格大于分裂阈值。跨叶去重使用全档案最近 40 条相对均值的最大距离作为共同尺度，阈值 0.01。原 CMA-ES 对父代更新步的截断发生在真实评价之后，评价坐标以实际送入下层的点为准。最后一代的模型记录仅供审计，不计作下一代机会。</p>''')
for fn in ['summary','runs','wilcoxon','tree_runs','tree_summary','nodes','splits','models','multi_region_audit','leaf_outcomes','archive','generations','points','convergence']:
    body.append(f'<a href="{fn}.csv">{fn}.csv</a>　')
for fn in ['tree_SMD1_seed1','tree_SMD3_seed41','tree_SMD6_seed108','tree_SMD8_seed148','curve_UFE','curve_LFE','curve_TFE']:
    assert (root/(fn+'.png')).is_file()
    body.append(f'<img loading="lazy" alt="{fn}" src="{fn}.png">')
audit=read('audit')
assert len(audit)==160 and audit.coordinate_mismatches.eq(0).all()
assert audit.generations.sum()==len(g) and audit.models.sum()==read('models').attempted.sum()
assert audit.injected.sum()==len(p) and audit.splits.sum()==len(sp)
selections=[]
membership=[]
for row in audit.itertuples():
    folder=root/'tables'/f'SMD{row.SMD}_run{row.run:02d}'
    selections.append(pd.read_csv(folder/'training_ids.csv'))
    membership.append(pd.read_csv(folder/'region_membership.csv').assign(seed=row.seed))
training=pd.concat(selections,ignore_index=True)
assert (training.sample_generation<=training.generation).all()
assert not training.duplicated(['seed','generation','leaf','sample_generation','slot']).any()
training.to_csv(root/'training_ids.csv',index=False)
archive=a.merge(pd.concat(membership),on=['seed','generation','slot'],validate='one_to_one')
assert len(archive)==len(a)
archive.to_csv(root/'archive_with_regions.csv',index=False)
focus=s[['SMD','variant','upper_error','lower_error','UFE','LFE','TFE','joint_success','flat_progress']].copy()
for ref in ['A0','A1']:
    mask=tests.ref.eq(ref)
    indicators=tests[mask].pivot(index='SMD',columns='metric',values='symbol')
    for metric in ['upper_error','lower_error','UFE','LFE','TFE']:
        focus[metric+'_vs_'+ref]=focus.SMD.map(indicators[metric]).where(focus.variant=='I2','')
focus.to_csv(root/'A0_A1_I2.csv',index=False,encoding='utf-8-sig')
body.append('<h2>逐代复核</h2><p>使用保存的真实样本逐代重建分区，独立核对全部分裂的最大基尼收益、每次建模的最近邻样本和实际评价坐标。'
            f'共 {len(g):,} 代、{int(audit.models.sum()):,} 次拟合（含终止代）、{len(sp)} 次分裂、{len(p):,} 个实际注入点，坐标不一致数为 0。</p>')
for name in ['audit','training_ids','archive_with_regions','A0_A1_I2']:
    body.append(f'<a href="{name}.csv">{name}.csv</a>　')
(root/'I2中文实验报告.html').write_text('\n'.join(body)+'</html>',encoding='utf-8')

print('Verified archived MAT references, labels, split boundaries, cooldowns and parent ranks.')
