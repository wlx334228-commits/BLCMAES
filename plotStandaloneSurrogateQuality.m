function plotStandaloneSurrogateQuality(experiment)
%PLOTSTANDALONESURROGATEQUALITY Independent-run means, fixed denominators.
T=experiment.analysis.summary; out=fullfile(experiment.outputRoot,'figures');
if ~isfolder(out), mkdir(out); end
fields={'valid_prediction_rate_mean','overall_best_win_rate_mean', ...
    'conditional_best_win_rate_mean','overall_parent_rate_mean', ...
    'mean_rank_mean','mean_total_prediction_seconds_mean'};
labels={'Valid predictions / all opportunities','Beats normal best / all opportunities', ...
    'Beats normal best / valid real predictions','Potential parent / all opportunities', ...
    'Mean rank (smaller is better)','Fit + search seconds / opportunity'};
problems=unique(T.SMD)'; ids=["QP-Original","QP-Local","RBF-Local","GPR-Local"];
f=figure('Visible','off','Position',[50 50 1400 800]);
for panel=1:numel(fields)
    values=NaN(numel(problems),4);
    for i=1:numel(problems), for j=1:4
        r=T(T.SMD==problems(i)&T.model==ids(j),:); values(i,j)=r.(fields{panel});
    end; end
    subplot(2,3,panel); bar(problems,values); xlabel('SMD'); title(labels{panel});
    legend(ids,'Location','best'); grid on;
end
savefig(f,fullfile(out,'surrogate_quality_comparison.fig'));
exportgraphics(f,fullfile(out,'surrogate_quality_comparison.png'),'Resolution',160); close(f);
f=figure('Visible','off','Position',[50 50 1250 420]);
original=T(T.model=="QP-Original",:);
metrics={'QP_original_outside_rate_mean','QP_original_outside_best_win_rate_mean', ...
    'QP_original_outside_parent_rate_mean'};
titles={'Outside ball / valid original QP','Outside QP beats normal best / valid outside QP', ...
    'Outside QP potential parent / valid outside QP'};
for i=1:3
    subplot(1,3,i); bar(original.SMD,original.(metrics{i})); xlabel('SMD'); title(titles{i}); ylim([0 1]); grid on;
end
savefig(f,fullfile(out,'original_QP_outside_ball.fig'));
exportgraphics(f,fullfile(out,'original_QP_outside_ball.png'),'Resolution',160); close(f);
fid=fopen(fullfile(experiment.outputRoot,'surrogate_quality_report.txt'),'w','n','UTF-8');
cleanup=onCleanup(@() fclose(fid)); %#ok<NASGU>
fprintf(fid,'独立QP/RBF/GPR逐代旁路预测质量实验\n');
fprintf(fid,'维度=(%d+%d)，共同区域模式=%s。\n',experiment.config.options.DU,experiment.config.options.DL,experiment.config.options.regionMode);
fprintf(fid,'UF越大越好；RBF/GPR训练原目标F=-UF并最小化预测F，GPR只使用均值。\n');
fprintf(fid,'第t代完成评价/更新后，仅使用截至t的历史生成点，与第t+1代正常种群比较。\n');
fprintf(fid,'QP保留原解析解及原有效性字段QP_original_valid，共同区域检查另行记录。\n');
fprintf(fid,'四种记录为QP-Original、QP-Local、RBF-Local、GPR-Local。QP球外点仍真实评价，只进入Original。\n');
fprintf(fid,'QP在球内时Original/Local共用一次真实评价，计数记在Original，复用关系逐条记录，不重复真实评价。\n');
fprintf(fid,'不以QP成功作为其他模型启动条件；200个公共位置、5个空间分离起点、相同寻优上限。\n');
fprintf(fid,'条件指标分母=本模型有效且真实评价成功次数；overall分母=全部符合时序的机会。\n');
fprintf(fid,'sample_sufficient字段另外给出样本满足要求的机会数，避免高维样本不足阶段混淆。\n');
fprintf(fid,'QP失效救援统计的分母、三者均有效的配对子集、逐运行统计均单独保存。\n');
fprintf(fid,'跨代记录先在每次独立运行内汇总，再跨运行求均值/中位数；代数不是独立重复。\n');
fprintf(fid,'主运行真实评价UFE=%d、LFE=%d；旁路UFE=%d、LFE=%d；隔离验证额外UFE=%d、LFE=%d。\n', ...
    sum(experiment.audit.main_UFE),sum(experiment.audit.main_LFE),sum(experiment.audit.diagnostic_UFE), ...
    sum(experiment.audit.diagnostic_LFE),sum(experiment.audit.isolation_check_UFE),sum(experiment.audit.isolation_check_LFE));
fprintf(fid,'所有模型共享同一A0主运行；不存在QP/RBF/GPR各自完整收敛后的UFE或最终误差。\n');
fprintf(fid,'coarse/local的改善是代理预测值改善，未额外真实评价粗筛点，不能视为真实收益证明。\n');
fprintf(fid,'fit_seconds中QP为原筛选加拟合耗时；其他模型为在既定样本上的拟合耗时；共享准备时间另列。\n');
fprintf(fid,'surrogate_evaluations计代理寻优位置数（200粗筛+各起点优化调用），不含训练内部代数运算。\n');
fprintf(fid,'GPR训练未收敛警告、原生均值回退和失败原因计数都单独保留；不把有限警告自动当作预测失败。\n');
fprintf(fid,'高维尚未运行时不作高维效果结论；高维LF真实值保留，2D专用条件下层精度不外推。\n');
end
