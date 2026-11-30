function plotKrigingTaylorResults(e)
%PLOTKRIGINGTAYLORRESULTS Descriptive independent-run rates and report.
out=fullfile(e.outputRoot,'figures'); if ~isfolder(out), mkdir(out); end
S=e.analysis.summary; models=["QP-Original","QP-Local","RBF-S1","GPR-S1","K1","K2","K3"];
f=figure('Visible','off','Position',[50 50 1400 820]);
fields={'valid_prediction_rate_mean','overall_best_win_rate_mean','overall_median_win_rate_mean','overall_parent_rate_mean'};
titles={'Valid prediction / all opportunities','Beat next normal best / all opportunities', ...
    'Beat next normal median / all opportunities','Potential parent / all opportunities'};
for panel=1:4
    subplot(2,2,panel); hold on;
    for id=models
        T=S(S.model==id,:); plot(T.SMD,T.(fields{panel}),'-o','DisplayName',id);
    end
    xlabel('SMD'); ylim([0 1]); title(titles{panel}); legend('Location','best'); grid on;
end
savePlot(f,out,'kriging_taylor_quality');
f=figure('Visible','off','Position',[50 50 1200 420]);
for panel=1:2
    subplot(1,2,panel); hold on;
    for id=["K1","K2","K3"]
        T=S(S.model==id,:); field='hessian_PD_all_rate_mean';
        if panel==2, field='reference_inside_rate_mean'; end
        plot(T.SMD,T.(field),'-o','DisplayName',id);
    end
    title(strrep(field,'_',' ')); xlabel('SMD'); ylim([0 1]); grid on; legend('Location','best');
end
savePlot(f,out,'kriging_taylor_reference_hessian');
T=e.analysis.stage_run_summary;
f=figure('Visible','off','Position',[50 50 1200 420]);
for panel=1:2
    subplot(1,2,panel); hold on;
    for id=models
        values=NaN(3,1); field='overall_best_win_rate'; if panel==2, field='valid_prediction_rate'; end
        for stage=1:3, values(stage)=mean(T.(field)(T.model==id&T.stage==stage),'omitnan'); end
        plot(1:3,values,'-o','DisplayName',id);
    end
    xticks(1:3); xticklabels({'Early','Middle','Late'}); title(strrep(field,'_',' '));
    ylim([0 1]); grid on; legend('Location','best');
end
savePlot(f,out,'kriging_taylor_stages');
fid=fopen(fullfile(e.outputRoot,'kriging_taylor_analysis.txt'),'w','n','UTF-8');
cleanup=onCleanup(@() fclose(fid)); %#ok<NASGU>
fprintf(fid,'普通Kriging一次二阶泰勒预测实验\n\n');
fprintf(fid,'%d次原A0运行，%d个状态，%d条预测记录。\n',height(e.audit),sum(e.audit.states),height(e.details));
fprintf(fid,'S1最近40个样本，最近10代窗口；归一化及物理预测区域保持旧实验一致。\n');
fprintf(fid,'fitrgp常数均值+squaredexponential（单一长度尺度）；固定标准化噪声std=0.01沿用旧GPR。\n');
fprintf(fid,'参数[ell,sigma_f]，Lambda=I/ell^2；sigma_f^2吸收到alpha。\n');
fprintf(fid,'参数定义来源：https://www.mathworks.com/help/stats/fitrgp.html\n');
fprintf(fid,'每状态拟合一次，共享K1/K2/K3；只解一次delta=-(H\\g)，无迭代/代理寻优/200候选/修正/投影。\n');
fprintf(fid,'Hessian条件数上限1e10，只拒绝不修改；原模型严格F(xPred)<F(x0)方有效。\n');
fprintf(fid,'所有梯度/Hessian/求解使用归一化z坐标和真实F单位；H_x=H_z/s^2另存。\n');
fprintf(fid,'K1=当代搜索中心，K2=当代已评价种群最优，K3=S1样本最优；不使用t+1评价确定参考点。\n');
fprintf(fid,'旧4对照真实评价复用；新主UFE=%d，旁路UFE=%d，旁路LFE=%d。\n', ...
    sum(e.audit.new_main_UFE),sum(e.audit.diagnostic_UFE),sum(e.audit.diagnostic_LFE));
fprintf(fid,'实际共享拟合耗时总计%.3f秒；单模型行重复归属训练时间不能再按3版本相加。\n',sum(e.audit.actual_shared_training_seconds));
fprintf(fid,'新旧计时来自不同批次；不能据此直接宣称完整算法加速。\n\n');
O=e.analysis.overall_summary;
fprintf(fid,'以下比例先在运行内计算，再跨独立运行平均；整体以全部机会为分母。\n');
fprintf(fid,'模型；有效率；整体胜正常最优率；条件胜正常最优率；整体父代率；整体H正定率\n');
for id=models
    T=O(O.model==id,:);
    fprintf(fid,'%s；%.2f%%；%.2f%%；%.2f%%；%.2f%%；%.2f%%\n',id,100*T.valid_prediction_rate_mean, ...
        100*T.overall_best_win_rate_mean,100*T.conditional_best_win_rate_mean, ...
        100*T.overall_parent_rate_mean,100*T.hessian_PD_all_rate_mean);
end
fprintf(fid,'\nK1--K3失效原因（跨运行平均占全部机会比例；valid表示有效）：\n');
F=e.analysis.failure_run;
for id=["K1","K2","K3"]
    for reason=unique(F.reason)'
        t=F(F.model==id&F.reason==reason,:);
        fprintf(fid,'%s %s：%.2f%%，%d次\n',id,reason,100*mean(t.rate),sum(t.count));
    end
end
fprintf(fid,'\n与QP-Local的配对检验，按独立运行中位UF差值做双侧Wilcoxon符号秩；每问题3个参考点比较作Holm校正。\n');
P=e.analysis.pairwise; P=P(P.reference=="QP-Local",:);
for k=1:height(P)
    t=P(k,:); fprintf(fid,'SMD%d %s：共同有效%d次，UF差中位数%+.6g，p校正%.5g；双方下层达标%d次/%d运行，差%+.6g，p校正%.5g\n', ...
        t.SMD,t.variant,t.both_valid,t.median_run_UF_delta,t.p_raw_holm, ...
        t.reliable_states,t.reliable_runs,t.reliable_median_UF_delta,t.reliable_p_raw_holm);
end
fprintf(fid,'\n失效不计作质量胜出；条件指标为NaN时表示没有可用分母，不能视作0误差。\n');
fprintf(fid,'本实验只诊断预测点质量，未注入主算法。下一代正常候选质量比较不能证明最终收敛收益。\n');
fprintf(fid,'Taylor预测值不同于原Kriging预测值；候选处梯度通常不为0，不能称为Kriging精确极小值。\n');
end
function savePlot(f,out,name)
savefig(f,fullfile(out,[name '.fig'])); exportgraphics(f,fullfile(out,[name '.png']),'Resolution',160); close(f);
end
