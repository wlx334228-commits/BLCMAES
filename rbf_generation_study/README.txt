F1–F4 代际及质量分层实验（从项目根目录执行）

1. MATLAB 小规模验证 runSMDGenerationStudy(1,1)，随后 out=runSMDGenerationStudy();
   输入为 results_rbf_training_selection/SMD1_2_3_4_5_6_7_8_20runs 中的历史 MAT。
   冻结阶段复用 C1、C2 模型，检查 C1 源轨迹、后续实际使用、样本 ID、池种子及物理区域。
   通过后执行独立 F 系列。按整次运行原子保存，完整文件存在则跳过。若要改变协议请另建目录。
2. MATLAB exportGenerationStudy(out); 需要原 results_rbf_start_strategies/SMD1-8_20runs/full 用于核对。
3. Python 3（NumPy 和 pandas）
   python3 rbf_generation_study/analyse.py results_rbf_generations/SMD1_2_3_4_5_6_7_8_20runs
4. MATLAB addpath('rbf_generation_study');plotGenerationStudy(out);
5. python3 rbf_generation_study/report.py results_rbf_generations/SMD1_2_3_4_5_6_7_8_20runs
   中文报告的结论对应本批次。其他批次复用时需重新解释显著性、效应量及精度变化。

frozen 下的 states{t-9} 顺序为 C1 C2 F1 F2 F3 F4。每个模型保存响应、参考点、半径、原始样本和 starts.path（接受步）及 trials（回溯试探）。
full 下 MAT 为完整运行，A0/A1/C1/C2 为配置逐字段匹配的旧记录副本。个人编号由代数和槽位组成。模型表每行对应有下一代的源状态，阶段按源代 UFE 事后划分。
models_SMD*.csv 的 ids、train_UF、train_LF、train_RF、rank_in_generation、age、dist_radius 数组逐项对应。age=0 为当前代，rank_0 为外部精英，不占八人种群内排名。训练使用精化后 UF。正常验证和预测点质量均用首次真实评价 UF。条件下层最优性误差未额外求解。
full/individuals 为所有个体，injected 为注入点，weight 在未更新时为空。analysis 中的 terminal_summary 和 paired_wilcoxon_holm 为终值与双侧检验。结果只在同一问题、同一指标、同一分析样本内校正。跨批次时间只供参考。
