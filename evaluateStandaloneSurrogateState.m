function [details,result]=evaluateStandaloneSurrogateState(event,next,BI,options,smd,runNo,seed,index,endUFE,startUFE)
%EVALUATESTANDALONESURROGATESTATE External BL adapter; generic core is data-only.
BI.predictionInjection=struct('mode','A0','logEnabled',false, ...
    'sampleCount',options.sampleCount,'historyGenerations',options.historyGenerations, ...
    'useAllHistory',options.useAllHistory,'startGeneration',options.startGeneration, ...
    'maxPredictionNormalizedDistance',options.maxPredictionNormalizedDistance);
fitOptions=predictionInjectionOptions(BI); clock=tic;
legacy=fitLocalUpperQuadratic(event.history,event.CMA.xmean(1:BI.u_dim),event.generation,fitOptions);
qpSeconds=toc(clock); samples=legacy.selectedSamples;
region=struct('lower',BI.u_lb,'upper',BI.u_ub,'radius',options.localRadius, ...
    'boundaryReference',next.normalPopulation(end).UX,'selectedSamples',samples,'qpFitSeconds',qpSeconds);
p=options; p.minScaleRelative=fitOptions.minScaleRelative;
poolSeed=mod(seed*104729+event.generation*8191+271828,2^31-2)+1;
[models,shared]=predictLocalSurrogateCandidates(samples(:,3:BI.u_dim+2),samples(:,end), ...
    event.CMA.xmean(1:BI.u_dim),region,p,poolSeed,legacy);
prepared=struct('models',models,'modelShared',{{shared,shared,shared,shared}},'reuseExactEvaluations',true);
[details,result]=evaluatePredictionModelQualityState(event,next,BI,options, ...
    smd,runNo,seed,index,endUFE,startUFE,prepared);
details.archive_count=repmat(size(event.history,1),4,1);
details.modeling_eligible=repmat(size(event.history,1)>=options.sampleCount,4,1);
details.QP_original_valid=repmat(legacy.valid,4,1);
details.QP_original_inside_common_region=repmat(models(1).insideCommonRegion,4,1);
details.QP_original_requested_x=repmat(string(jsonencode(models(1).requestedX)),4,1);
details.QP_original_actual_x=repmat(string(jsonencode(models(1).x)),4,1);
details.coarse_best_predicted_F=[models.coarseBestF]';
details.local_best_predicted_F=[models.localBestF]';
details.local_predicted_improvement=details.coarse_best_predicted_F-details.local_best_predicted_F;
details.coarse_candidate_retained=[models.coarseRetained]';
details.native_GP_mean_fallback=[models.nativeGPMeanFallback]';
details.GPR_training_warning=strlength(details.gpr_warnings)>1;
details.shared_selection_and_QP_fit_seconds=repmat(qpSeconds,4,1);
details.total_prediction_seconds=details.fit_seconds+details.search_seconds;
details.prediction_error=details.predicted_upper_objective-details.true_upper_objective;
details.absolute_prediction_error=abs(details.prediction_error);
details.normal_worst_UF=repmat(min([next.normalPopulation.UF]),4,1);
details.normal_worst_upper_objective=-details.normal_worst_UF;
details.start_indices=string(arrayfun(@(m)jsonencode(m.startIndices),models,'UniformOutput',false));
details.start_positions_normalized=string(arrayfun(@(m)jsonencode(m.startZ),models,'UniformOutput',false));
details.min_start_separation=repmat(options.minStartSeparation,4,1);
details.search_target=repmat("minimize original F=-UF; GP mean only",4,1);
details.fit_reuses_QP=details.model=="QP-Local";
details.improvement_vs_QP_original=NaN(4,1); details.improvement_vs_QP_local=NaN(4,1);
for i=1:4
    if details.evaluation_valid(i)&&details.evaluation_valid(1)
        details.improvement_vs_QP_original(i)=details.true_UF(i)-details.true_UF(1);
    end
    if details.evaluation_valid(i)&&details.evaluation_valid(2)
        details.improvement_vs_QP_local(i)=details.true_UF(i)-details.true_UF(2);
    end
end
details.improvement_vs_QP=details.improvement_vs_QP_local;
if BI.u_dim~=2
    % The old evaluator's conditional-optimum formula is specific to (2+3).
    % Preserve real LF/RF and joint error, do not invent high-D lower accuracy.
    details.lower_conditional_optimal_UF(:)=NaN; details.lower_conditional_error(:)=NaN;
    details.lower_precision_passed(:)=false;
end
result.legacyQP=legacy; result.region=region;
end
