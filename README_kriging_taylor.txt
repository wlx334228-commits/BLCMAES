普通Kriging的一次二阶泰勒预测（独立旁路实验）

正式运行：runSMDKrigingTaylorExperiment
正确性检查：testKrigingTaylorExperiment
指定问题与次数：runSMDKrigingTaylorExperiment([],1,[1 3])
默认(2+3)维SMD1--SMD8，每题10次，原种子(SMD-1)*10+run_no。
直接回放先前80次A0运行的3784个状态，不调用主BLCMAES。

源目录：results_standalone_surrogate_quality/DU2_DL3_local_ball_SMD1_2_3_4_5_6_7_8_10runs
结果目录：results_kriging_taylor_replay/SMD1_2_3_4_5_6_7_8_10runs
支持逐状态断点续跑；与所有旧实验目录分开。
换电脑时需复制上述完整源目录，或将第四参数sourceRoot设为源目录；不强制重跑A0。

选样严格复用S1最近40条真实历史记录/最近10代窗口；归一化参考和半径不变。
模型fitOrdinaryGaussianKriging只接收数据/归一化参数/超参数配置，不接收CMA状态。
常数均值+squaredexponential高斯核，沿用旧GPR的quasinewton最多60次估计设置。
固定标准化噪声std=0.01，仅作原GPR一致的数值nugget，不加二次趋势。
MATLAB参数[ell,sigma_f]，Lambda=I/ell^2，alpha=sigma_f^2*gp.Alpha。
数学定义：https://www.mathworks.com/help/stats/fitrgp.html
训练/预测值按F=-UF标准化，真实质量仍以UF越大越好比较。

每状态训练一次。K1当前搜索中心；K2当前已评价种群中UF最大者；K3同一训练集UF最大者。
三者共用模型与预测区域，参考点不使用下一代数据。K2不是全局历史精英。
ordinaryKrigingDerivatives计算精确解析梯度/Hessian；仅做一次delta=-(H\g)。
没有200候选、代理目标fmincon寻优或重复Newton迭代。
H正定且条件数<=1e10，点满足变量边界/原单位球，且原模型F严格改善才有效。
不修正H、不阻尼、不修复边界、不投影。相同坐标且相同评价协议时复用真实评价。
重复/近重复用原归一化坐标判定，近重复阈值1e-6，仅记录，不擅自改动候选。

仅需Statistics and Machine Learning Toolbox执行新拟合，不依赖Optimization Toolbox寻优代理。
QP-Original/QP-Local/RBF-S1/GPR-S1直接复用原评价，QP-Local为主要对照。
预测点真实评价用原下层求解接口和匹配种子；随机数/计数恢复，不修改主档案。
所有旁路UFE/LFE、共享训练时间单列；每行训练时间是归属该版本的时间，不能对三个版本重复相加。

输出kriging_taylor_details.csv：7版本逐状态，含全部原质量指标及泰勒导数/移动/失效信息。
kriging_taylor_run_summary.csv、summary.csv、overall_summary.csv：先运行内汇总再跨运行平均。
kriging_taylor_stage_summary.csv：原实际进度的阶段统计。
kriging_taylor_failure_summary.csv：失效原因，缺失原因补0后按运行平均。
kriging_taylor_pairwise.csv：独立运行级Wilcoxon与每问题每比较族Holm校正，可靠下层配对子集单列。
kriging_taylor_replay_audit.csv：主计数不变，额外诊断评价及实际共享拟合时间。
kriging_taylor_results.mat及每状态MAT：完整模型、导数、参考点、主状态、真实评价。
figures/：可编辑FIG及PNG；kriging_taylor_analysis.txt：汇总与解释范围。

有限差分只用于testKrigingTaylorExperiment的数学正确性测试，正式回放用解析导数。
得到的是局部二阶泰勒近似的极小值，不是Kriging模型自身精确极小值。
未将点注入进化流程，不能把旁路质量提升当作最终算法UFE/LFE加速。
