历史均值起点的 RBF 单点注入实验（HM1）
入口：在项目根目录的 MATLAB 命令窗口运行 runSMDHistoricalMeanInjection。
默认 SMD1–SMD8，维度 2+3，每题 20 对匹配种子。快速验证用 runSMDHistoricalMeanInjection(1,1)。
两组均使用原 A2 的单 RBF、最多一个直接注入点和原有预算、早停规则。A2 采用原五起点策略，HM1 采用本次运行内第 1 代到当前代所有可行的、物理坐标不同的上层采样均值。均值轨迹独立于最近 10 代的训练档案；训练样本仍为 40 个真实评价样本。原有 200 个位置用于近似端点质量门槛，HM1 从不把这些位置补作起点。重复均值取最早代号。
每代沿用单起点 30 次更新、90 次代理评价上限，总代理预算随起点个数变化。按模型 F 从小到大选择一个合格端点，下代替换一个个体；无合格点则保持 8 个正常个体。
数据目录：results_historical_mean_injection/<问题与运行数>/。每次完整运行单独存 MAT，可断点续跑。两个版本在相同机器轮换执行，seconds 为 BLCMAES 函数耗时，含记录、排除保存与汇总。
runs.csv 给出最终上下层误差、UFE、LFE、运行时间和代理开销。generations.csv 以建模代为源代，actual_injected_now 是当代实际注入数，injected_next 是下一代是否真正使用该端点；终止后没有下一代。winner_generation 为胜出均值的原始代号，winner_age 为相差代数，A2 对应字段为空。MAT 中 meanStartStatus 按代标记 used / outside / nonfinite / duplicate；meanStartGenerations 按 starts 顺序标明来源。终止代也可能建模，其耗时计入运行总耗时。
summary.csv 按问题列出两种方法的中位数、IQR 和共同精度标准下的各自达标数。双层达标要求上下层最终误差均小于各自精度阈值。每题分别对 6 项指标按运行种子进行双侧配对 Wilcoxon 检验，并对这 6 项比较给出 Holm 校正 p 值。单种子验证不做显著性推断。
在 HM1 实际选出端点时，若当前均值也给出合格端点，gain_vs_current_standard_F 记录当前端点标准化 F 减去获选端点标准化 F，distance_vs_current_endpoint 记录二者归一化距离。这是同一已拟合模型上的比较。未注入端点没有额外真实 UF 评价。
