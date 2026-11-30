function plotSurrogateHistorySelection(e)
%PLOTSURROGATEHISTORYSELECTION Run-level quality, coverage and cost figures.
out=fullfile(e.outputRoot,'figures'); if ~isfolder(out), mkdir(out); end
S=e.analysis.summary; problems=unique(S.SMD)';
f=figure('Visible','off','Position',[50 50 1400 800]);
fields={'overall_best_win_rate_mean','overall_parent_rate_mean'};
for family=1:2
    kind='RBF'; if family==2, kind='GPR'; end
    for panel=1:2
        subplot(2,2,(family-1)*2+panel); hold on;
        for strategy=1:4
            t=S(S.model==string(sprintf('%s-S%d',kind,strategy)),:);
            plot(t.SMD,t.(fields{panel}),'-o','DisplayName',sprintf('S%d',strategy));
        end
        for id=["QP-Original","QP-Local"]
            t=S(S.model==id,:); plot(t.SMD,t.(fields{panel}),'--','DisplayName',id);
        end
        xlabel('SMD'); ylabel('Rate / all prediction opportunities');
        title([kind ' ' strrep(fields{panel},'_',' ')]); legend('Location','best'); grid on; ylim([0 1]);
    end
end
savefig(f,fullfile(out,'history_selection_quality.fig'));
exportgraphics(f,fullfile(out,'history_selection_quality.png'),'Resolution',160); close(f);
T=e.analysis.sample_run_summary;
f=figure('Visible','off','Position',[50 50 1400 420]);
for panel=1:3
    fields2={'pairwise_distance_mean','distance_max','selection_seconds'};
    names={'Normalized pairwise coverage','Maximum normalized training radius','Selector seconds (shared by RBF/GPR)'};
    value=zeros(4,1);
    for strategy=1:4, sub=T(string(T.strategy)=="S"+strategy,:); value(strategy)=mean(sub.(fields2{panel})); end
    subplot(1,3,panel); bar(value); xticks(1:4); xticklabels({'S1','S2','S3','S4'}); title(names{panel}); grid on;
end
savefig(f,fullfile(out,'history_selection_coverage_cost.fig'));
exportgraphics(f,fullfile(out,'history_selection_coverage_cost.png'),'Resolution',160); close(f);
f=figure('Visible','off','Position',[50 50 1250 450]);
for family=1:2
    subplot(1,2,family); hold on; kind='RBF'; if family==2, kind='GPR'; end
    for strategy=1:4
        t=S(S.model==string(sprintf('%s-S%d',kind,strategy)),:);
        plot(t.SMD,1000*t.mean_total_prediction_seconds_mean,'-o','DisplayName',sprintf('S%d',strategy));
    end
    xlabel('SMD'); ylabel('Selector + fit + search (ms)'); title([kind ': S1 fit/search timings reused from prior batch']);
    legend('Location','best'); grid on;
end
savefig(f,fullfile(out,'history_selection_model_cost.fig'));
exportgraphics(f,fullfile(out,'history_selection_model_cost.png'),'Resolution',160); close(f);
T=e.analysis.stage_run_summary;
f=figure('Visible','off','Position',[50 50 1300 700]);
for family=1:2
    kind='RBF'; if family==2, kind='GPR'; end
    for panel=1:2
        subplot(2,2,(family-1)*2+panel); hold on;
        field='overall_best_win_rate'; if panel==2, field='overall_parent_rate'; end
        for strategy=1:4
            value=NaN(3,1);
            for stage=1:3
                rows=T.model==string(sprintf('%s-S%d',kind,strategy))&T.stage==stage;
                value(stage)=mean(T.(field)(rows),'omitnan');
            end
            plot(1:3,value,'-o','DisplayName',sprintf('S%d',strategy));
        end
        xticks(1:3); xticklabels({'Early','Middle','Late'}); ylim([0 1]); grid on;
        title([kind ' ' strrep(field,'_',' ')]); legend('Location','best');
    end
end
savefig(f,fullfile(out,'history_selection_stage_quality.fig'));
exportgraphics(f,fullfile(out,'history_selection_stage_quality.png'),'Resolution',160); close(f);
f=figure('Visible','off','Position',[50 50 1300 450]);
T=e.analysis.run_summary;
for panel=1:2
    field='validation_normalized_RMSE'; if panel==2, field='validation_quality_Spearman'; end
    values=NaN(4,2);
    for family=1:2
        kind='RBF'; if family==2, kind='GPR'; end
        for strategy=1:4
            rows=T.model==string(sprintf('%s-S%d',kind,strategy));
            values(strategy,family)=mean(T.(field)(rows),'omitnan');
        end
    end
    subplot(1,2,panel); bar(values); xticks(1:4); xticklabels({'S1','S2','S3','S4'});
    title(strrep(field,'_',' ')); legend({'RBF','GPR'}); grid on;
end
savefig(f,fullfile(out,'history_selection_holdout.fig'));
exportgraphics(f,fullfile(out,'history_selection_holdout.png'),'Resolution',160); close(f);
fid=fopen(fullfile(e.outputRoot,'history_selection_report.txt'),'w','n','UTF-8');
cleanup=onCleanup(@() fclose(fid)); %#ok<NASGU>
fprintf(fid,'历史样本组成消融：QP不变，RBF/GPR分别采用S1--S4\n');
fprintf(fid,'%d次独立运行，%d个状态，%d条预测记录。\n',height(e.audit),sum(e.audit.states),height(e.details));
fprintf(fid,'最近10代窗口保持不变，公共池取最近min(120,可用样本数)，训练数固定40。\n');
fprintf(fid,'输入尺度、F均值/标准差、物理单位球、200个寻优候选均固定为原S1状态。\n');
fprintf(fid,'复用QP和S1的真实评价；新主运行UFE=%d/LFE=%d，新旁路UFE=%d/LFE=%d。\n', ...
    sum(e.audit.new_main_UFE),sum(e.audit.new_main_LFE),sum(e.audit.new_diagnostic_UFE),sum(e.audit.new_diagnostic_LFE));
fprintf(fid,'S1质量结果原样复用；S1拟合/寻优耗时来自上一批次，不应用来宣称本批次相对计算加速。\n');
fprintf(fid,'训练样本选择时间每个策略每状态只实际执行一次，RBF/GPR共享；不要重复合计两条标签的选择时间。\n');
fprintf(fid,'验证集为第t+1代8个正常个体的已保存真实评价；不参与t代模型训练、候选优化或超参数选择。\n');
fprintf(fid,'验证的优质子集定义为这8个正常个体中UF较好的前半；局部区域子集及样本数另列。\n');
fprintf(fid,'所有比例先在独立运行内统计再跨运行平均；overall指标以全部预测机会为分母，失败算未胜出。\n');
fprintf(fid,'配对检验按独立运行UF差值中位数进行；各预设比较族内按问题Holm校正；下层可靠子集另列。\n');
fprintf(fid,'阶段沿用上一轮实际UFE进度；覆盖与收益关联先在每次运行内计算Spearman，不将代数当独立重复。\n');
fprintf(fid,'本实验全为旁路预测，不能从这些结果推断替换模型后的最终收敛UFE。\n\n');
O=e.analysis.overall_summary;
fprintf(fid,'以下为独立运行的平均：模型；有效率；整体胜正常最优率；整体潜在父代率\n');
for k=1:height(O)
    fprintf(fid,'%s；%.2f%%；%.2f%%；%.2f%%\n',O.model(k),100*O.valid_prediction_rate_mean(k), ...
        100*O.overall_best_win_rate_mean(k),100*O.overall_parent_rate_mean(k));
end
end
