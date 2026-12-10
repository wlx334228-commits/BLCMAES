上层重组权重实验。入口为 MATLAB 的 runSMDUpperWeightStudy()。小规模可运行 runSMDUpperWeightStudy(1,1)。
配置项 BI.upperWeightAlpha 的合法范围为 [0,1]。省略或设为 0 时沿用原有对数权重。作用位置是 5 维联合搜索分布的 4 个正父代权重；独立下层搜索仍按原有 3 维公式初始化。
原 A0 轨迹位于 results_rbf_training_selection/SMD1_2_3_4_5_6_7_8_20runs/full/。正式批次重新运行所有版本计时。
MATLAB 中执行 addpath('weight_study'); out=runSMDUpperWeightStudy(); exportWeightStudy(out);
Python 3 (pandas、NumPy) 运行 python3 weight_study/analyse.py <结果目录>
MATLAB 中运行 plotWeights(out)。每个文件包含的运行、种子、参数与完整原始日志可在 MAT 中核查。
结果报告由 python3 weight_study/report.py <结果目录> 生成。报告解读对应此次 20 种子正式批次。
generation 的移动向量取实际更新后均值减更新前均值，父代向量取原算法长度限制后的真实更新步。终止代未执行更新，父代记录仅含执行更新的代。
upper_diversity 为上层 8 个点的 28 个两两欧氏距离的均值。joint_diversity 同时计入上下层。upper_angle 和 joint_angle 分别为相邻非零更新向量在 2 维或 5 维中的夹角。
rank34_share 为后两名上层向量长度和占 4 个上层向量长度和的比例。rank34_projection 为后两名上层向量之和在总移动方向上的有符号投影除以总移动长度；因方向抵消该量可能超出 [0,1]。
所有阶段按本次运行从首次评价到终止的 UFE 进度三等分，仅用于事后描述。future_gainH 为 t+H 相对 t 的历史最优 UF 改善，不足 H 代为空。改善按完整真实评价（包括精化前后）计算。
同问题、同种子配对，6 个终值指标各自独立校正 10 个版本对。并列绝对差取平均秩，零差剔除，精确双侧符号置换；正效应量代表左侧指标值较大。成功子集仅用于敏感性分析。
