function [details,result,samples,overlap]=evaluateSurrogateSelectionState( ...
    event,next,basePart,baseline,BI,options,smd,runNo,seed,index,endUFE,startUFE,priorStudy)
%EVALUATESURROGATESELECTIONSTATE Reuse four controls; evaluate six new points.
prepared=prepareSurrogateSelectionState(event,next,baseline,options,seed);
newPositions=[4 5 6 8 9 10];
new=struct('models',prepared.models(newPositions), ...
    'modelShared',{prepared.modelShared(newPositions)},'reuseExactEvaluations',true);
[raw,newResult]=evaluatePredictionModelQualityState(event,next,BI,options,smd,runNo, ...
    seed,index,endUFE,startUFE,new);
newDetails=basePart(ones(6,1),:);
for name=raw.Properties.VariableNames
    newDetails.(name{1})=raw.(name{1});
end
base=basePart;
base.model=["QP-Original";"QP-Local";"RBF-S1";"GPR-S1"];
base.prior_extra_UFE=double(priorStudy)*base.extra_UFE;
base.prior_extra_LFE=double(priorStudy)*base.extra_LFE;
if priorStudy, base.extra_UFE(:)=0; base.extra_LFE(:)=0; end
newDetails.prior_extra_UFE=zeros(6,1); newDetails.prior_extra_LFE=zeros(6,1);
combined=[base;newDetails]; order=[1 2 3 5 6 7 4 8 9 10]; details=combined(order,:);
details.prior_result_reused=false(10,1); details.prior_result_reused([1 2 3 7])=priorStudy;
details.timing_source=repmat("current_batch",10,1);
if priorStudy, details.timing_source([1 2 3 7])="prior_batch_fit_and_search"; end
details.strategy=["S1";"S1";"S1";"S2";"S3";"S4";"S1";"S2";"S3";"S4"];
details.selection_seconds=zeros(10,1);
details.coarse_best_predicted_F=[prepared.models.coarseBestF]';
details.local_best_predicted_F=[prepared.models.localBestF]';
details.local_predicted_improvement=details.coarse_best_predicted_F-details.local_best_predicted_F;
details.coarse_candidate_retained=[prepared.models.coarseRetained]';
details.native_GP_mean_fallback=[prepared.models.nativeGPMeanFallback]';
details.GPR_training_warning=strlength(details.gpr_warnings)>1;
details.fit_reuses_QP=details.model=="QP-Local";
numeric={'pool_count','training_sample_count','training_distance_mean','training_distance_max', ...
    'training_pairwise_distance_mean','training_nearest_neighbor_mean','training_UF_best', ...
    'training_UF_median','training_UF_variance','nearest_training_distance'};
prototype=surrogateSelectionHoldout(struct('fitValid',false),[],[],[],[],[],[],[]);
numeric=[numeric,fieldnames(prototype)'];
for name=numeric, details.(name{1})=NaN(10,1); end
details.start_indices=string(arrayfun(@(m)jsonencode(m.startIndices),prepared.models,'UniformOutput',false));
details.start_positions_normalized=string(arrayfun(@(m)jsonencode(m.startZ),prepared.models,'UniformOutput',false));
details.improvement_vs_QP_original=NaN(10,1); details.improvement_vs_QP_local=NaN(10,1);
for i=1:10
    if i>=3
        strategy=str2double(extractAfter(details.strategy(i),'S'));
        info=prepared.selection(strategy); details.selection_seconds(i)=info.selection_seconds;
    else, info=prepared.selection(1); end
    details.pool_count(i)=info.pool_count; details.training_sample_count(i)=info.selected_count;
    details.training_distance_mean(i)=info.distance_mean; details.training_distance_max(i)=info.distance_max;
    details.training_pairwise_distance_mean(i)=info.pairwise_distance_mean;
    details.training_nearest_neighbor_mean(i)=info.nearest_neighbor_distance_mean;
    details.training_UF_best(i)=info.UF_best; details.training_UF_median(i)=info.UF_median;
    details.training_UF_variance(i)=info.UF_variance;
    details.nearest_training_distance(i)=NaN;
    if details.prediction_valid(i)
        details.nearest_training_distance(i)=min(vecnorm(prepared.modelShared{i}.selectedSamples(:,3:4)-prepared.models(i).x,2,2));
    end
    for q=1:2
        if details.evaluation_valid(i)&&details.evaluation_valid(q)
            name='improvement_vs_QP_original'; if q==2, name='improvement_vs_QP_local'; end
            details.(name)(i)=details.true_UF(i)-details.true_UF(q);
        end
    end
    holdout=surrogateSelectionHoldout(prepared.models(i),baseline.legacyQP, ...
        vertcat(next.normalPopulation.UX),[next.normalPopulation.UF]',prepared.reference, ...
        prepared.normalizationScale,prepared.FMean,prepared.FScale);
    for name=fieldnames(holdout)'
        details.(name{1})(i)=holdout.(name{1});
    end
end
details.improvement_vs_QP=details.improvement_vs_QP_local;
details.total_prediction_seconds=details.selection_seconds+details.fit_seconds+details.search_seconds;
details.prediction_error=details.predicted_upper_objective-details.true_upper_objective;
details.absolute_prediction_error=abs(details.prediction_error);
details.new_fit_seconds=details.fit_seconds; details.new_search_seconds=details.search_seconds;
if priorStudy, details.new_fit_seconds([1 2 3 7])=0; details.new_search_seconds([1 2 3 7])=0; end
% raw evaluator reuse indices refer to six new models, map to ten-arm IDs.
for j=1:6
    if raw.evaluation_reused(j)
        details.evaluation_reused_from(newPositions(j))=newPositions(raw.evaluation_reused_from(j));
    end
end
sampleRows=struct([]); overlapRows=struct([]);
for strategy=1:4
    info=prepared.selection(strategy);
    info.SMD=smd; info.run_no=runNo; info.seed=seed; info.generation=event.generation;
    info.stage=details.stage(1); info.sample_ids=string(jsonencode(info.sample_ids));
    info.pool_ids=string(jsonencode(info.pool_ids)); info.source_indices=string(jsonencode(info.source_indices));
    if isempty(sampleRows), sampleRows=info; else, sampleRows(end+1,1)=info; end %#ok<AGROW>
    for other=strategy+1:4
        count=size(intersect(prepared.selection(strategy).sample_ids,prepared.selection(other).sample_ids,'rows'),1);
        fraction=NaN;
        if prepared.selection(strategy).selected_count==options.sampleCount&&prepared.selection(other).selected_count==options.sampleCount
            fraction=count/options.sampleCount;
        end
        row=struct('SMD',smd,'run_no',runNo,'seed',seed,'generation',event.generation, ...
            'strategy_A',string(sprintf('S%d',strategy)),'strategy_B',string(sprintf('S%d',other)), ...
            'shared_samples',count,'overlap_fraction',fraction);
        if isempty(overlapRows), overlapRows=row; else, overlapRows(end+1,1)=row; end %#ok<AGROW>
    end
end
samples=struct2table(sampleRows); overlap=struct2table(overlapRows);
result=struct('prepared',prepared,'newEvaluationResult',newResult,'baseline',baseline, ...
    'event',event,'nextEvent',next,'priorStudy',priorStudy);
end
