RBF 梯度下降起点实验，SMD1–SMD8，2+3 维。
在项目根目录的 MATLAB 命令窗口运行
    runRbfStartStrategyExperiment
默认保存到 results_rbf_start_strategies/SMD1-8_20runs，单种子完成后写入检查点。
原 A4 的逐次 MAT 保存在原目录，运行回放需要这些文件。验证示例：
    runRbfStartStrategyExperiment(fullfile(pwd,'results_rbf_start_strategies','validation'),1,1)
B1 复用原有 0.05 间隔的按模型评分排序规则。B2 在排名前 100 个位置中，先取第 1 名，再贪心最大化到已选集合的最小欧氏距离；并列按预测质量破同。
B3 优先取源代原参考中心、源代精化后种群最大 UF 所对应 UX、训练集最大 UF 所对应 UX。同优先级取原记录顺序，排除非有限、越界、半径超限、间隔小于 0.05 的点；从原 200 个位置按原间距和质量排序补足。
全部候选在同一归一化区域内寻优，去重半径 0.01。所有方法均保持原停止和近似端点准入规则。
冻结回放每个源状态只拟合一次，三策略共享同一模型和 200 个位置。full 中的每个独立运行自行生成档案和模型。
逐个体 raw_LF、raw_RF、true_UF 为首次评价值，post_* 为精化后进入算法的值。RF 是原求解器的停止标志；给定 UX 的真实下层最优值没有直接返回，conditional_lower_gap 留空。refine_LFE 仅分配给当代种群中被精化的个体，外部旧精英的精化 LFE 在代日志内单列。
full 计时仅覆盖 BLCMAES，含新增记录；排除 MAT 保存和离线后处理。B1、B2、B3 均保存 s.path（全部接受步）和 s.trials（包括回溯试探的归一化坐标、标准化 F、步长比、接受标志）。frozen 内的相同字段亦可读取。
数据后处理（不运行优化）：
    out=fullfile(pwd,'results_rbf_start_strategies','SMD1-8_20runs');
    addpath('rbf_start_study'); verifyRbfStartStudy(out); exportRbfStartStudy(out);
在命令行用装有 numpy、pandas 的 Python 执行
    python3 rbf_start_study/analyse_start_strategies.py results_rbf_start_strategies/SMD1-8_20runs
然后在同一 MATLAB 会话中运行 plotRbfStartStudy(out)。中文报告由 rbf_start_study/report_start_study.py 从汇总结果生成。
相对 A0 的独立样本显著性分析：生成 runs.csv 和 paired_terminal.csv 后，在上述 MATLAB 会话运行
    compareStartStrategiesToA0(fullfile(out,'full'));
输出 A0_ranksum_unadjusted_005.csv。每题各版本按 20 次终止结果比较上下层误差、UFE 和 LFE。
主标记使用双侧 Wilcoxon 秩和检验（正态近似，原始 p<0.05）；+ 表示显著更优，- 表示显著更差，= 表示未达显著。另附同种子配对符号秩检验的原始 p 值供核对。
