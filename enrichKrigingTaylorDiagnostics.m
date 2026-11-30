function result=enrichKrigingTaylorDiagnostics(outputRoot,sourceRoot)
%ENRICHKRIGINGTAYLORDIAGNOSTICS Post-only distances to ALL known history.
% No fitting/evaluation/update. Run after runSMDKrigingTaylorExperiment.
root=fileparts(mfilename('fullpath'));
if nargin<1||isempty(outputRoot), outputRoot=fullfile(root,'results_kriging_taylor_replay','SMD1_2_3_4_5_6_7_8_10runs'); end
if nargin<2||isempty(sourceRoot), sourceRoot=fullfile(root,'results_standalone_surrogate_quality','DU2_DL3_local_ball_SMD1_2_3_4_5_6_7_8_10runs'); end
saved=rng; cleanup=onCleanup(@() rng(saved)); %#ok<NASGU>
s=load(fullfile(outputRoot,'kriging_taylor_results.mat'),'experiment'); e=s.experiment;
rows=struct([]); summaries=struct([]);
for k=1:height(e.audit)
    smd=e.audit.SMD(k); runNo=e.audit.run_no(k); globalHistory=zeros(0,5);
    leaf=fullfile(outputRoot,sprintf('SMD%d',smd),sprintf('run%03d',runNo));
    source=fullfile(sourceRoot,sprintf('SMD%d',smd),sprintf('run%03d',runNo),'main_run.mat');
    main=load(source,'mainIns'); events=main.mainIns.predictionModelQualityCapture.events;
    for j=1:numel(events)
        event=events{j}; globalHistory=[globalHistory;event.history(event.history(:,1)==event.generation,:)]; %#ok<AGROW>
        file=fullfile(leaf,sprintf('state_gen%04d.mat',event.generation));
        if ~isfile(file), continue; end
        a=load(file,'state','part'); p=a.state.prepared; D=a.part;
        for h=1:3
            r=p.predictions{h};
            row=struct('SMD',smd,'run_no',runNo,'seed',e.audit.seed(k),'generation',event.generation, ...
                'stage',D.stage(1),'model',string(sprintf('K%d',h)),'prediction_valid',r.valid, ...
                'model_numerically_valid',p.model.valid,'training_native_relative_error',p.model.meanCheckRelativeError, ...
                'eligible_history_count',size(event.history,1),'all_past_history_count',size(globalHistory,1), ...
                'nearest_eligible_history_distance',NaN,'nearest_all_past_distance',NaN, ...
                'nearest_all_past_normalized_distance',NaN,'duplicate_eligible_exact',false, ...
                'duplicate_all_past_exact',false,'duplicate_eligible_near',false,'duplicate_all_past_near',false);
            if all(isfinite(r.x))
                local=vecnorm(event.history(:,3:4)-r.x,2,2); allPast=vecnorm(globalHistory(:,3:4)-r.x,2,2);
                row.nearest_eligible_history_distance=min(local); row.nearest_all_past_distance=min(allPast);
                row.nearest_all_past_normalized_distance=min(allPast)/p.shared.scale;
                row.duplicate_eligible_exact=any(all(event.history(:,3:4)==r.x,2));
                row.duplicate_all_past_exact=any(all(globalHistory(:,3:4)==r.x,2));
                row.duplicate_eligible_near=min(local)/p.shared.scale<=e.config.options.nearDuplicateTolerance;
                row.duplicate_all_past_near=min(allPast)/p.shared.scale<=e.config.options.nearDuplicateTolerance;
                assert(min(allPast)<=r.nearestTrainingDistance+1e-10||~isfinite(r.nearestTrainingDistance));
            end
            if isempty(rows), rows=row; else, rows(end+1,1)=row; end %#ok<AGROW>
        end
    end
end
details=struct2table(rows);
for k=1:height(e.audit)
    for id=["K1","K2","K3"]
        D=details(details.SMD==e.audit.SMD(k)&details.run_no==e.audit.run_no(k)&details.model==id,:);
        row=struct('SMD',e.audit.SMD(k),'run_no',e.audit.run_no(k),'model',id, ...
            'opportunities',height(D),'numerically_valid_model_rate',mean(D.model_numerically_valid), ...
            'valid_points',sum(D.prediction_valid),'all_past_near_duplicate_count',sum(D.prediction_valid&D.duplicate_all_past_near), ...
            'conditional_all_past_near_duplicate_rate',NaN);
        if any(D.prediction_valid), row.conditional_all_past_near_duplicate_rate=mean(D.duplicate_all_past_near(D.prediction_valid)); end
        if isempty(summaries), summaries=row; else, summaries(end+1,1)=row; end %#ok<AGROW>
    end
end
runSummary=struct2table(summaries);
writetable(details,fullfile(outputRoot,'kriging_taylor_history_distances.csv'));
writetable(runSummary,fullfile(outputRoot,'kriging_taylor_history_distance_run_summary.csv'));
result=struct('details',details,'runSummary',runSummary);
save(fullfile(outputRoot,'kriging_taylor_history_distances.mat'),'result','-v7.3');
fid=fopen(fullfile(outputRoot,'kriging_taylor_findings.txt'),'w','n','UTF-8');
closer=onCleanup(@() fclose(fid)); %#ok<NASGU>
fprintf(fid,'Kriging一次泰勒预测：结果解释\n\n');
fprintf(fid,'距离补充表分别检查40个训练点以外的最近10代历史、以及本次运行截至t代的全部历史；都不含t+1。\n');
fprintf(fid,'全部历史仅用于事后重复性诊断，没有重新选样、重拟合模型或改变预测点。\n');
O=e.analysis.overall_summary;
for id=["K1","K2","K3","QP-Local"]
    T=O(O.model==id,:);
    fprintf(fid,'%s：有效率%.2f%%，胜下一代正常最优率（全部机会）%.2f%%，（条件有效）%.2f%%。\n', ...
        id,100*T.valid_prediction_rate_mean,100*T.overall_best_win_rate_mean,100*T.conditional_best_win_rate_mean);
end
fprintf(fid,'\nK3扩大了有效预测覆盖，但不能只按有效率判断预测质量。K1条件胜率更高，而全部机会胜率较低。\n');
P=e.analysis.pairwise; P=P(P.reference=="QP-Local",:);
better=sum(P.p_raw_holm<.05&P.median_run_UF_delta>0);
worse=sum(P.p_raw_holm<.05&P.median_run_UF_delta<0);
fprintf(fid,'对QP-Local的24个逐问题参考点比较中：经Holm后原始真实UF显著更好%d个、显著更差%d个。\n',better,worse);
fprintf(fid,'双方下层精度达标的有效配对量经常很少，NaN检验不能解读成等效或无差异。\n');
fprintf(fid,'在当前固定噪声、S1样本和未修正的一次泰勒规则下，数据不足以支持用该策略替代QP-Local。\n');
fprintf(fid,'这不是对其他Kriging核、超参数或迭代寻优方法的结论；本次未测试这些变化。\n');
fprintf(fid,'预测失败主要来自Hessian非正定、原模型未严格改善和区域限制；失败计入全部预测机会分母。\n');
fprintf(fid,'GP均值数值一致性失败也单列，不能当成模型生成了低质量的有效点。\n');
fprintf(fid,'\n按独立运行统计的历史近重复情况：\n');
for id=["K1","K2","K3"]
    T=runSummary(runSummary.model==id,:);
    fprintf(fid,'%s：已通过数值检验模型比例%.2f%%；有效点中近重复率（全已知历史）%.2f%%，共%d个。\n', ...
        id,100*mean(T.numerically_valid_model_rate),100*mean(T.conditional_all_past_near_duplicate_rate,'omitnan'),sum(T.all_past_near_duplicate_count));
end
fprintf('Enriched all-past history diagnostics: %d records.\n',height(details));
end
