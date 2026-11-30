历史样本筛选对比（独立旁路版本）

直接运行：runSMDSurrogateHistorySelection
默认：(2+3)维SMD1--SMD8，每题10次，复用上一轮80次A0主运行的3784个状态。
小规模检查：testSurrogateHistorySelection
指定问题/运行数：runSMDSurrogateHistorySelection([],1,[1 3])
自定义结果/源目录：runSMDSurrogateHistorySelection(outputRoot,10,1:8,sourceRoot)

默认源目录：results_standalone_surrogate_quality/DU2_DL3_local_ball_SMD1_2_3_4_5_6_7_8_10runs
新结果目录：results_surrogate_history_selection/SMD1_2_3_4_5_6_7_8_10runs
保存逐状态MAT，可中断后原命令续跑；不覆盖原始实验。
若没有旧结果，重新以原种子运行A0并验证记录开关前后轨迹/RNG完全一致，补跑缺少的旧对照。
缺少旧数据时增加的主运行、对照恢复和新旁路成本分别记录。

固定K=40；保持原最近10代历史资格窗口。候选池为其中最近min(120,N)个有效记录。
S1最近40；S2最近1+39个贪心最远；S3最近20+20个贪心最远；
S4最近16+其余样本中UF最高12+12个贪心最远。按真实评价ID去重，不复制样本。
通用选择函数selectSurrogateHistorySamples不依赖CMA参数，也不调用目标函数或随机数。

输入坐标参考、归一化半径，以及F=-UF的标准化参数均固定为旧S1；
所有策略共享旧200个候选位置，预测范围仍为旧物理单位球与变量边界交集。
RBF/GPR模型核、正则化规则、5起点及fmincon设置不变。QP解析结果不重新拟合。
QP-Original/QP-Local/RBF-S1/GPR-S1复用旧结果，新增六个S2--S4预测评价。
同策略RBF/GPR使用完全相同样本；下层种子匹配且评价隔离。

验证集使用已保存的下一代8个正常个体；训练和预测完成后才读取其UF。
验证集不参与超参数选择、预测区域或预测候选筛选；无额外真实评价。
另外记录局部球内验证子集及8个验证点中UF最好的4个的误差/排序。

主要文件：history_selection_details.csv（十版本逐状态明细）
history_selection_samples.csv（四个训练集的ID及几何统计）
history_selection_overlap.csv（训练样本重合率）
history_selection_run_summary.csv、history_selection_summary.csv、history_selection_overall_summary.csv
history_selection_stage_summary.csv、history_selection_pairwise.csv（独立运行级配对检验及Holm校正）
history_selection_replay_audit.csv（主运行和独立旁路评价计数）
history_selection_results.mat、figures/*.fig及*.png、history_selection_report.txt

胜出/潜在父代入选率以所有机会为分母；另列有效预测条件下的比例。
质量先按独立运行汇总，再跨运行平均；双方下层精度均达标的配对结果单列。
S1时间来自旧批次，不能凭此宣称本批次计算加速。样本选择实际只执行一次，由两个模型共享。
本实验无实际注入，不能把旁路预测质量直接称为算法最终精度或收敛加速。
