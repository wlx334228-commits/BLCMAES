function report=auditStandaloneSurrogateQuality(outputRoot)
%AUDITSTANDALONESURROGATEQUALITY Read-only validation and numerical report.
% Reuses saved true evaluations. Never calls an objective or lower solver.
s=load(fullfile(outputRoot,'surrogate_quality_results.mat'),'experiment');
e=s.experiment; D=e.details; A=e.audit; S=e.analysis.summary;
assert(all(A.isolation_verified));
assert(height(D)==4*sum(arrayfun(@(i)sum(D.SMD==A.SMD(i)&D.run_no==A.run_no(i)&D.model=="QP-Original"),1:height(A))));
assert(all(D.target_generation==D.generation+1&D.generation>=10));
assert(all(D.history_sample_count(D.modeling_eligible)==e.config.options.sampleCount));
assert(sum(A.diagnostic_UFE)==sum(D.extra_UFE)&&sum(A.diagnostic_LFE)==sum(D.extra_LFE));
maxScaleDifference=0; checkedStates=0;
for i=1:height(A)
    run=D(D.SMD==A.SMD(i)&D.run_no==A.run_no(i),:);
    O=run(run.model=="QP-Original",:); L=run(run.model=="QP-Local",:);
    assert(all(L.prediction_valid<=O.prediction_valid));
    assert(all(L.evaluation_reused(L.evaluation_valid))&&all(L.extra_UFE==0&L.extra_LFE==0));
    assert(all(L.true_UF(L.evaluation_valid)==O.true_UF(L.evaluation_valid)));
    for j=1:height(O)
        state=run(run.generation==O.generation(j),:);
        assert(height(state)==4&&numel(unique(state.sample_indices))==1);
        file=fullfile(outputRoot,sprintf('SMD%d',A.SMD(i)),sprintf('run%03d',A.run_no(i)), ...
            sprintf('state_gen%04d.mat',O.generation(j)));
        v=load(file,'stateResult'); r=v.stateResult;
        assert(r.models(1).originalQPValid==r.legacyQP.valid);
        assert(isequaln(r.models(1).x,r.models(2).x));
        maxScaleDifference=max(maxScaleDifference,abs(r.shared.scale-r.legacyQP.scale));
        for k=3:4
            m=r.models(k);
            if m.fitValid
                assert(size(r.shared.candidateZ,1)==200&&numel(m.startIndices)==5);
                assert(isequal(m.startZ,r.shared.candidateZ(m.startIndices,:)));
                for p=1:4
                    assert(all(vecnorm(m.startZ(p+1:end,:)-m.startZ(p,:),2,2)>=.05-1e-12));
                end
            end
        end
        assert(all(state.inside_common_region(state.prediction_valid&state.model~="QP-Original")));
        checkedStates=checkedStates+1;
    end
end
% Reliability sensitivity: compare only identical states with both lower
% errors below the existing tolerance. Runs with no such state stay missing.
P=e.analysis.pairwise; P.p_holm=NaN(height(P),1); P.family=repmat("reference_control",height(P),1);
P.family(P.reference~="QP-Original")="local_models";
P.family(P.reference=="QP-Original"&P.variant~="QP-Local")="original_reference";
for smd=unique(P.SMD)'
    for family=unique(P.family)'
        index=P.SMD==smd&P.family==family; P.p_holm(index)=holm(P.p_raw(index));
    end
end
writetable(P,fullfile(outputRoot,'surrogate_quality_pairwise_adjusted.csv'));
rows=struct([]);
for i=1:height(P)
    deltas=NaN(sum(A.SMD==P.SMD(i)),1); count=0; position=0;
    for runNo=A.run_no(A.SMD==P.SMD(i))'
        position=position+1;
        X=D(D.SMD==P.SMD(i)&D.run_no==runNo&D.model==P.reference(i),:);
        Y=D(D.SMD==P.SMD(i)&D.run_no==runNo&D.model==P.variant(i),:);
        valid=X.prediction_valid&X.evaluation_valid&Y.prediction_valid&Y.evaluation_valid& ...
            X.lower_precision_passed&Y.lower_precision_passed;
        if any(valid), deltas(position)=median(Y.true_UF(valid)-X.true_UF(valid)); end
        count=count+sum(valid);
    end
    finite=deltas(isfinite(deltas)); p=NaN;
    if numel(finite)>=3
        if all(finite==0), p=1; else, p=signrank(finite,0,'method','exact'); end
    end
    row=struct('SMD',P.SMD(i),'reference',P.reference(i),'variant',P.variant(i), ...
        'both_lower_accurate_states',count,'runs_with_accurate_pairs',numel(finite), ...
        'median_run_reliable_UF_delta',NaN,'p_raw',p);
    if ~isempty(finite), row.median_run_reliable_UF_delta=median(finite); end
    if isempty(rows), rows=row; else, rows(end+1,1)=row; end %#ok<AGROW>
end
reliable=struct2table(rows); writetable(reliable,fullfile(outputRoot,'surrogate_quality_reliable_pairs.csv'));
O=D(D.model=="QP-Original",:);
outside=O.prediction_valid&~O.inside_common_region;
outsideEvaluated=outside&O.evaluation_valid;
report=struct('passed',true,'independentRuns',height(A),'checkedStates',checkedStates, ...
    'modelRecords',height(D),'maxNormalizationScaleDifference',maxScaleDifference, ...
    'QPOriginalValid',sum(O.prediction_valid),'QPOriginalOutside',sum(outside), ...
    'QPOutsideEvaluated',sum(outsideEvaluated), ...
    'QPOutsideBeatsNormalBest',sum(outsideEvaluated&O.better_than_normal_best), ...
    'QPOutsidePotentialParent',sum(outsideEvaluated&O.potential_parent), ...
    'diagnosticUFE',sum(D.extra_UFE),'diagnosticLFE',sum(D.extra_LFE), ...
    'newTrueEvaluationsDuringAudit',0);
save(fullfile(outputRoot,'surrogate_quality_validation.mat'),'report','P','reliable');
fid=fopen(fullfile(outputRoot,'surrogate_quality_findings.txt'),'w','n','UTF-8');
cleanup=onCleanup(@() fclose(fid)); %#ok<NASGU>
fprintf(fid,'QP/RBF/GPR旁路预测质量：正式结果\n\n');
fprintf(fid,'%d次独立A0运行、%d个配对状态、%d条模型记录，主轨迹隔离验证全部通过。\n',height(A),checkedStates,height(D));
fprintf(fid,'以下百分比先在每个独立运行内统计，再在该问题的10次运行间平均。\n');
fprintf(fid,'有效率分母=全部预测机会；整体胜出/父代率分母也为全部机会，失败计为未胜出/未入选。\n\n');
for smd=unique(S.SMD)'
    fprintf(fid,'SMD%d：模型；有效率；整体胜正常最优率；条件胜正常最优率；整体潜在父代率；平均预测毫秒\n',smd);
    for id=["QP-Original","QP-Local","RBF-Local","GPR-Local"]
        r=S(S.SMD==smd&S.model==id,:);
        fprintf(fid,'%s；%.2f%%；%.2f%%；%.2f%%；%.2f%%；%.4f\n',id, ...
            100*r.valid_prediction_rate_mean,100*r.overall_best_win_rate_mean, ...
            100*r.conditional_best_win_rate_mean,100*r.overall_parent_rate_mean, ...
            1000*r.mean_total_prediction_seconds_mean);
    end
end
fprintf(fid,'\nQP-Original共%d次有效预测，%d次落在局部球外，均单独保留旁路评价。\n',sum(O.prediction_valid),sum(outside));
fprintf(fid,'这些球外点中%d次胜过正常最优个体，%d次可进入潜在父代集合。\n', ...
    report.QPOutsideBeatsNormalBest,report.QPOutsidePotentialParent);
fprintf(fid,'\n总体观察：RBF/GPR的预测有效率更高，原QP在多数问题的配对真实UF质量更好。\n');
fprintf(fid,'GPR在SMD6等QP经常失效的问题上可提供更多候选；这属于互补性观察，不是整体优化加速证明。\n');
fprintf(fid,'配对检验以独立运行的UF差值中位数为样本；局部三模型的3组比较、原始QP参照2组比较分别做Holm校正。\n');
fprintf(fid,'\n下层精度限制：不少预测点未通过原条件下层误差阈值。所有原始LF、误差和RF保留；\n');
fprintf(fid,'reliable_pairs另列双方下层精度均达标的同状态子集，若有效独立运行不足3次则不计算p值。\n');
fprintf(fid,'不同模型各自有效的状态不完全相同，平均F不能直接作为公平配对结果；应查看pairwise/triple指标。\n');
fprintf(fid,'本研究没有把模型点注入A0；主最终精度只对应同一A0轨迹，不存在四种优化算法各自的终止UFE。\n');
disp(report);
end

function adjusted=holm(p)
adjusted=NaN(size(p)); valid=find(isfinite(p));
[sorted,order]=sort(p(valid)); previous=0;
for i=1:numel(sorted)
    previous=max(previous,min(1,(numel(sorted)-i+1)*sorted(i)));
    adjusted(valid(order(i)))=previous;
end
end
