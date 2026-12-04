双 RBF 协同注入实验

MATLAB 在项目根目录运行。需要现有 BLCMAES 和 SMD 依赖；归档的上轮结果若存在，用于逐种子轨迹复核。正式计时包含模型训练、寻优、算法和在线日志，不包含离线导出和文件写入。七个版本按种子轮换运行顺序，使用相同的 20 个种子以及原有早停条件。

    pilot=runSMDCooperativeRbf(1,1);
    testCooperativeRbfSources(pilot);
    out=runSMDCooperativeRbf();
    exportCooperativeRbf(out);

然后从项目根目录运行 Python（需要 NumPy、pandas）：

    python3 cooperative_rbf_study/analyse.py results_cooperative_rbf/SMD1_2_3_4_5_6_7_8_20runs
    python3 cooperative_rbf_study/report.py results_cooperative_rbf/SMD1_2_3_4_5_6_7_8_20runs

最后在 MATLAB 运行：

    addpath('cooperative_rbf_study');plotCooperativeResults(out);

每次运行独立保存 MAT，可以从完整的单次运行检查点继续。models_SMD*.csv 中的训练记录依次为代数、槽位、两个上层变量、真实 UF。模型日志从源代 t 出发，注入和真实评价发生在 t+1；reached_next 标记是否到达下一代。MAT 中保留真实评价前选定的点以及每个起点的全部梯度路径。每个模型单独记录历史选择、拟合和寻优耗时；D3 的共同候选池只生成一次，单次公共生成耗时存于 sharedPoolSeconds，计入合计寻优时间。两个模型输出的原始 F 按各自模型还原，F=-UF，signed_error_F=预测 F+真实 UF。方向夹角在任一方向为零时记为缺失。raw_rank 按精化前 UF 降序、并列最优可同时排名第一。selection_rank、parent 和 weight 对应算法精化后的实际排序、入选与重组权重。没有更新的代数以缺失表示父代信息。个体条件下层最优性误差未被真实评价流程观测，保留缺失。

D3 使用同一档案和搜索参考点，按 C1、C2 的优先顺序保留两模型的首选点，两点归一化距离须大于 0.01；重复时只保留 C1。D1 和 D2 各有五个起点；D3 有两组五个起点。单模型最多 200+5×90 次代理评价，D3 的对应上限为两倍。所有版本均维持每代八个真实种群候选，保留精化支出。结果目录包含真实观测的收敛预算和每个点的可观察运行数；图只展示至少十次运行仍有数据的预算。
