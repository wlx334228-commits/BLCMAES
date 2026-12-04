RBF 历史训练样本筛选实验

正式配置为 SMD1–SMD8、2+3 维、每题 20 个独立种子。A0、A1、C1、C2、C3、C4 六个版本轮换运行顺序。历史筛选沿用原有最近十代的有效档案和最大 120 条候选池，最终各取 40 条；各模型的物理搜索半径均由原最近邻 40 条记录确定。

从项目根目录在 MATLAB 运行。小规模核对可先单独执行 runSMDTrainingSelection(1,1)。冻结回放需要 results_rbf_start_strategies/SMD1-8_20runs/full 中原 B1、A0、A1 的 MAT 记录。下列步骤中只有第一步涉及真实算法，已有正式运行检查点会复用。

    out = runSMDTrainingSelection();
    exportRbfTrainingSelection(out);
    addpath('rbf_training_study');
    auditTrainingSelection(out);

在项目根目录用含 NumPy、pandas 的 Python 3 运行。

    python3 rbf_training_study/analyseTrainingSelection.py results_rbf_training_selection/SMD1_2_3_4_5_6_7_8_20runs
    python3 rbf_training_study/checkTrainingRecords.py results_rbf_training_selection/SMD1_2_3_4_5_6_7_8_20runs

返回 MATLAB 输出曲面、点分布、按已观察预算汇总的收敛曲线与 MAT 汇总。

    plotTrainingEndpoints(out);
    plotTrainingSelection(out);

在同一冻结状态下比较 C1–C4 的首选点距离、候选位置覆盖和留出正常个体的排名互补性。距离按当代预测半径归一化，分别统计超过 1% 和 10% 半径的比例，先在各运行内汇总。下面的命令读取上一步导出的预测点坐标。

    python3 rbf_training_study/compareFrozenPredictionPoints.py results_rbf_training_selection/SMD1_2_3_4_5_6_7_8_20runs

使用以下命令重建本次正式批次的中文报告。报告文字解读对应已经核验的本批次，若修改问题、种子或协议，需重新撰写结论。

    python3 rbf_training_study/reportTrainingSelection.py results_rbf_training_selection/SMD1_2_3_4_5_6_7_8_20runs

frozen 中每个源状态的 MAT 含四组记录 ID、原始训练样本、完整 RBF 参数、归一化中心和半径、代理池种子及优化轨迹。在 full 中可读取六个版本的完整算法状态、真实评价、精化及终止记录。analysis 中提供中文报告、终值、推断统计、逐个体 CSV 与图。编号由代数和槽位共同标识，槽位 9 表示真实评价过的外部精英。冻结记录的下层信息通过经过轨迹核对的 C1 日志链接，可在 frozen_selected_lower_status.csv.gz 核对。RF 表示原算法记录的状态标志；条件下层最优性误差未直接观测，保留缺失值。保存的早期 MAT 使用 selectionSeconds 表示训练样本筛选耗时，新建记录另以 historySelectionSeconds 命名，保留起点筛选耗时的原字段。CSV 中 select_sec 一直表示历史训练样本筛选耗时。
