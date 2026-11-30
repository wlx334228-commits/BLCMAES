function tables=writeSurrogateHistorySelectionAnalysis(outputRoot)
%WRITESURROGATEHISTORYSELECTIONANALYSIS Readable results and paired evidence.
root=fileparts(mfilename('fullpath'));
if nargin<1||isempty(outputRoot)
    outputRoot=fullfile(root,'results_surrogate_history_selection','SMD1_2_3_4_5_6_7_8_10runs');
end
s=load(fullfile(outputRoot,'history_selection_results.mat'),'experiment'); e=s.experiment;
P=e.analysis.pairwise; S=e.analysis.summary; O=e.analysis.overall_summary;
selection=P(startsWith(P.family,'selection_'),:);
selection.significant_UF_advantage=selection.p_raw_holm<.05&selection.median_run_UF_delta>0;
selection.significant_best_win_advantage=selection.best_win_rate_p_raw_holm<.05&selection.overall_best_win_rate_delta>0;
selection.significant_reliable_UF_advantage=selection.reliable_p_raw_holm<.05&selection.reliable_median_UF_delta>0;
writetable(selection,fullfile(outputRoot,'history_selection_selection_tests.csv'));
models=unique(e.details.model,'stable'); rows=struct([]);
R=e.analysis.run_summary;
for id=models'
    T=R(R.model==id,:); D=e.details(e.details.model==id,:);
    row=struct('model',id,'opportunities',height(D),'valid_predictions',sum(D.prediction_valid), ...
        'valid_evaluations',sum(D.evaluation_valid),'new_UFE',sum(D.extra_UFE),'new_LFE',sum(D.extra_LFE), ...
        'macro_valid_rate',mean(T.valid_prediction_rate),'macro_best_win_rate',mean(T.overall_best_win_rate), ...
        'macro_parent_rate',mean(T.overall_parent_rate),'macro_lower_precision_rate',mean(T.lower_precision_rate,'omitnan'), ...
        'fit_failures',sum(~D.fit_success),'prediction_failures',sum(~D.prediction_valid), ...
        'GPR_training_warning_count',sum(startsWith(D.model,'GPR')&D.GPR_training_warning), ...
        'native_GP_mean_fallback_count',sum(D.native_GP_mean_fallback));
    if isempty(rows), rows=row; else, rows(end+1,1)=row; end %#ok<AGROW>
end
counts=struct2table(rows); writetable(counts,fullfile(outputRoot,'history_selection_counts.csv'));
% Display selector time in milliseconds to avoid an overlapping axis exponent.
figureRoot=fullfile(outputRoot,'figures');
f=openfig(fullfile(figureRoot,'history_selection_coverage_cost.fig'),'invisible');
axesHandles=findobj(f,'Type','axes');
for ax=axesHandles'
    if contains(string(ax.Title.String),'Selector seconds')
        bars=findobj(ax,'Type','bar');
        for b=bars', b.YData=1000*b.YData; end
        title(ax,'Selector time (ms; shared by RBF/GPR)'); ytickformat(ax,'%.2f');
    end
end
savefig(f,fullfile(figureRoot,'history_selection_coverage_cost.fig'));
exportgraphics(f,fullfile(figureRoot,'history_selection_coverage_cost.png'),'Resolution',160); close(f);
f=figure('Visible','off','Position',[50 50 1250 460]);
relations=e.analysis.coverage_quality_relations; pairs=e.analysis.pairwise_run;
for family=1:2
    kind='RBF'; if family==2, kind='GPR'; end
    subplot(1,2,family); hold on;
    for strategy=2:4
        id=string(sprintf('%s-S%d',kind,strategy));
        A=relations(relations.variant==id&relations.stage==0,:);
        B=pairs(pairs.variant==id&pairs.reference==string([kind '-S1']),:);
        A=sortrows(A,{'SMD','run_no'});
        B=sortrows(B,{'SMD','run_no'});
        assert(isequal(A.SMD,B.SMD)&&isequal(A.run_no,B.run_no));
        scatter(A.median_coverage_change,100*B.overall_best_win_rate_delta,25, ...
            'DisplayName',sprintf('S%d vs S1',strategy));
    end
    yline(0,':','HandleVisibility','off'); xline(0,':','HandleVisibility','off');
    xlabel('Median normalized pairwise coverage change');
    ylabel('Win over normal best: change in percentage points');
    title([kind ' paired changes per independent run']); legend('Location','best'); grid on;
end
savefig(f,fullfile(figureRoot,'history_selection_coverage_quality.fig'));
exportgraphics(f,fullfile(figureRoot,'history_selection_coverage_quality.png'),'Resolution',160); close(f);
fid=fopen(fullfile(outputRoot,'history_selection_analysis.txt'),'w','n','UTF-8');
cleanup=onCleanup(@() fclose(fid)); %#ok<NASGU>
fprintf(fid,'历史样本筛选对预测质量的影响：完整结果\n\n');
fprintf(fid,'数据：%d次主运行，%d个真实搜索状态，10个预测版本，共%d条记录。\n', ...
    height(e.audit),sum(e.audit.states),height(e.details));
fprintf(fid,'80次原主运行及4个对照全部复用；本轮新增主优化UFE=%d，新增旁路UFE=%d、LFE=%d。\n', ...
    sum(e.audit.new_main_UFE),sum(e.audit.new_diagnostic_UFE),sum(e.audit.new_diagnostic_LFE));
fprintf(fid,'统计单位是独立运行。下表先在每次运行内计算比例，再对运行取均值。\n');
fprintf(fid,'各比例均以全部预测机会为分母；条件比例在summary/run_summary中另列。\n\n');
fprintf(fid,'模型             有效预测率   胜正常最优率   潜在父代入选率\n');
for k=1:height(O)
    fprintf(fid,'%-16s %9.2f%% %12.2f%% %14.2f%%\n',O.model(k), ...
        100*O.valid_prediction_rate_mean(k),100*O.overall_best_win_rate_mean(k),100*O.overall_parent_rate_mean(k));
end
fprintf(fid,'\n主要观察：\n');
for family=["RBF","GPR"]
    base=O(O.model==family+"-S1",:); diverse=O(O.model==family+"-S2",:);
    fprintf(fid,'%s：S2相对S1的胜正常最优率变化为%+.2f个百分点，潜在父代率变化为%+.2f个百分点。\n', ...
        family,100*(diverse.overall_best_win_rate_mean-base.overall_best_win_rate_mean), ...
        100*(diverse.overall_parent_rate_mean-base.overall_parent_rate_mean));
end
fprintf(fid,'本轮S2提升了总体预测质量，但S3/S4并没有带来一致收益；SMD8的广覆盖筛选尤其需要谨慎。\n');
fprintf(fid,'QP-Original仍有更高的总体胜正常最优率。不能将样本筛选改善直接解释为RBF/GPR已能替换QP。\n');
fprintf(fid,'旁路预测点的下层精度达标比例约15%%（运行平均口径），双方下层达标的配对子集较小；可靠子集的显著结果单列如下。\n');
fprintf(fid,'\n逐问题胜正常最优率（全部机会，10次运行均值，%%）：\n');
for smd=unique(S.SMD)'
    fprintf(fid,'SMD%d：QP-Original %.2f，QP-Local %.2f\n',smd,lookup(S,smd,'QP-Original'),lookup(S,smd,'QP-Local'));
    for family=["RBF","GPR"]
        fprintf(fid,'  %s S1/S2/S3/S4：',family);
        for strategy=1:4, fprintf(fid,'%.2f ',lookup(S,smd,family+"-S"+strategy)); end
        fprintf(fid,'\n');
    end
end
fprintf(fid,'\n各改进筛选相对本模型S1的配对结果：\n');
fprintf(fid,'检验：每次独立运行的同状态UF差值中位数，双侧Wilcoxon符号秩；每问题每模型的3个筛选比较作Holm校正。\n');
fprintf(fid,'UF差值正数表示新筛选更好；胜正常最优率差为百分点。配对胜/平/负使用1e-12相对数值容差。\n');
for k=1:height(selection)
    t=selection(k,:);
    fprintf(fid,'SMD%d %s vs %s：UF差中位数 %.5g (p校正=%.5g)，胜正常最优率差 %+.2f点 (p校正=%.5g)；', ...
        t.SMD,t.variant,t.reference,t.median_run_UF_delta,t.p_raw_holm, ...
        100*t.overall_best_win_rate_delta,t.best_win_rate_p_raw_holm);
    fprintf(fid,'下层均达标 %d状态/%d运行，UF差 %.5g (p校正=%.5g)。\n', ...
        t.reliable_states,t.reliable_runs,t.reliable_median_UF_delta,t.reliable_p_raw_holm);
end
fprintf(fid,'\n显著更优的筛选比较数：原始UF %d/%d；胜正常最优率 %d/%d；双方下层可靠UF %d/%d。\n', ...
    sum(selection.significant_UF_advantage),height(selection),sum(selection.significant_best_win_advantage), ...
    height(selection),sum(selection.significant_reliable_UF_advantage),height(selection));
fprintf(fid,'\n数值有效性：\n');
for k=1:height(counts)
    t=counts(k,:); fprintf(fid,'%s：拟合失败%d，预测失败%d，GPR训练警告%d，GP原生均值回退%d；新UFE=%d/LFE=%d。\n', ...
        t.model,t.fit_failures,t.prediction_failures,t.GPR_training_warning_count,t.native_GP_mean_fallback_count,t.new_UFE,t.new_LFE);
end
fprintf(fid,'\n解释范围与后续判断：\n');
fprintf(fid,'1. S2--S4改变训练集覆盖，S1尺度/F标准化/200候选/物理单位球/求解预算保持原样，不能把结果归因于扩大搜索区域。\n');
fprintf(fid,'2. 先比较同一模型与S1，再比较QP；应同时看有效率、真实质量、父代入选率和下层可靠配对。\n');
fprintf(fid,'3. 训练集覆盖增加不等于代理极值更准确。sample_run_summary及coverage_quality_relations保留运行级/阶段级证据。\n');
fprintf(fid,'4. 验证集为下一代原正常种群8个真值，未用于训练/寻优；优质子集仅4点，Spearman需谨慎解释。\n');
fprintf(fid,'5. S1拟合/寻优计时来自旧批次；其他策略来自本批次。计时可描述开销，不能据此证明算法加速。\n');
fprintf(fid,'6. 本实验是旁路预测质量诊断，十个版本未独立进化；不能由这些比例推断最终精度或UFE/LFE减少。\n');
tables=struct('selectionTests',selection,'counts',counts);
save(fullfile(outputRoot,'history_selection_readable_analysis.mat'),'tables');
fprintf('Readable analysis saved in %s\n',outputRoot);
end
function y=lookup(T,smd,id)
t=T(T.SMD==smd&T.model==id,:); y=100*t.overall_best_win_rate_mean;
end
