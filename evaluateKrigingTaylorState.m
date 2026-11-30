function [details,state]=evaluateKrigingTaylorState(event,next,base,baseline,BI,o,smd,runNo,seed,index,endU,startU)
%EVALUATEKRIGINGTAYLORSTATE Reuse four controls, privately evaluate K1--K3.
p=prepareKrigingTaylorState(event,BI,o,seed);
assert(isequal(p.shared.selectedSamples,baseline.shared.selectedSamples));
assert(isequaln(p.shared.scale,baseline.shared.scale)&&isequaln(p.shared.yScale,baseline.shared.yScale));
models=repmat(record(p.predictions{1},p.model,'K1',BI.u_dim),3,1);
for j=1:3, models(j)=record(p.predictions{j},p.model,sprintf('K%d',j),BI.u_dim); end
prepared=struct('models',models,'modelShared',{{p.shared,p.shared,p.shared}},'reuseExactEvaluations',true);
[raw,evaluated]=evaluatePredictionModelQualityState(event,next,BI,o,smd,runNo,seed,index,endU,startU,prepared);
new=base(ones(3,1),:);
for name=raw.Properties.VariableNames, new.(name{1})=raw.(name{1}); end
base.model=["QP-Original";"QP-Local";"RBF-S1";"GPR-S1"];
base.prior_extra_UFE=base.extra_UFE; base.prior_extra_LFE=base.extra_LFE;
base.extra_UFE(:)=0; base.extra_LFE(:)=0;
new.prior_extra_UFE=zeros(3,1); new.prior_extra_LFE=zeros(3,1);
D=[base;new]; D.prior_result_reused=[true(4,1);false(3,1)];
D.is_kriging_taylor=[false(4,1);true(3,1)];
numeric={'selection_seconds','shared_training_seconds','derivative_seconds','linear_solve_seconds', ...
    'validity_check_seconds','taylor_point_seconds','reference_predicted_F','reference_gradient_norm', ...
    'hessian_min_eigenvalue','hessian_max_eigenvalue','hessian_condition', ...
    'normalized_move_distance','physical_move_distance','taylor_predicted_F', ...
    'original_model_predicted_F','taylor_minus_original_F','model_improvement_from_reference', ...
    'candidate_gradient_norm','nearest_training_distance','nearest_training_normalized_distance', ...
    'training_native_mean_relative_error','reference_native_mean_relative_error', ...
    'candidate_native_mean_relative_error','kernel_length_scale','kernel_signal_std', ...
    'normalized_nugget_std','one_step_solve_count','reference_source_generation','analytic_model_calls','native_predict_calls'};
for name=numeric, D.(name{1})=NaN(7,1); end
for name={'reference_inside_region','hessian_positive_definite','duplicate_training_exact','duplicate_training_near','training_reused_in_state'}
    D.(name{1})=false(7,1);
end
for name={'reference_x','reference_z','gradient_z','hessian_z','hessian_x','delta_z','reference_source','kriging_train_seed','attempted_x_pred','attempted_z_pred'}
    D.(name{1})=repmat("",7,1);
end
D.improvement_vs_QP_original=NaN(7,1); D.improvement_vs_QP_local=NaN(7,1);
for j=1:7
    for q=1:2
        name='improvement_vs_QP_original'; if q==2, name='improvement_vs_QP_local'; end
        if D.evaluation_valid(j)&&D.evaluation_valid(q), D.(name)(j)=D.true_UF(j)-D.true_UF(q); end
    end
end
for j=1:3
    k=j+4; r=p.predictions{j};
    D.selection_seconds(k)=p.selectionSeconds; D.shared_training_seconds(k)=p.model.seconds;
    D.derivative_seconds(k)=r.derivativeSeconds; D.linear_solve_seconds(k)=r.solveSeconds;
    D.validity_check_seconds(k)=r.checkSeconds; D.taylor_point_seconds(k)=r.seconds;
    D.reference_predicted_F(k)=r.referenceF; D.reference_gradient_norm(k)=r.gradientNorm;
    D.hessian_min_eigenvalue(k)=r.minEigenvalue; D.hessian_max_eigenvalue(k)=r.maxEigenvalue;
    D.hessian_condition(k)=r.condition; D.hessian_positive_definite(k)=r.positiveDefinite;
    D.reference_inside_region(k)=r.referenceInside;
    D.normalized_move_distance(k)=r.normalizedMoveDistance; D.physical_move_distance(k)=r.physicalMoveDistance;
    D.taylor_predicted_F(k)=r.taylorF; D.original_model_predicted_F(k)=r.modelF;
    D.taylor_minus_original_F(k)=r.taylorMinusModelF; D.model_improvement_from_reference(k)=r.predictedImprovement;
    D.candidate_gradient_norm(k)=r.candidateGradientNorm;
    D.nearest_training_distance(k)=r.nearestTrainingDistance;
    D.nearest_training_normalized_distance(k)=r.nearestTrainingNormalizedDistance;
    D.training_native_mean_relative_error(k)=p.model.meanCheckRelativeError;
    D.reference_native_mean_relative_error(k)=r.referenceMeanCheckError;
    D.candidate_native_mean_relative_error(k)=r.candidateMeanCheckError;
    D.kernel_length_scale(k)=p.model.parameters(1); D.kernel_signal_std(k)=p.model.parameters(2);
    D.normalized_nugget_std(k)=p.model.noiseSigma; D.one_step_solve_count(k)=r.solveCount;
    D.reference_source_generation(k)=event.generation; D.training_reused_in_state(k)=j>1;
    D.analytic_model_calls(k)=r.modelCalls; D.native_predict_calls(k)=r.nativePredictCalls;
    D.duplicate_training_exact(k)=r.duplicateExact; D.duplicate_training_near(k)=r.duplicateNear;
    D.reference_x(k)=string(jsonencode(r.x0)); D.reference_z(k)=string(jsonencode(r.z0));
    D.gradient_z(k)=string(jsonencode(r.g)); D.hessian_z(k)=string(jsonencode(r.H));
    D.hessian_x(k)=string(jsonencode(r.H/p.shared.scale^2)); D.delta_z(k)=string(jsonencode(r.delta));
    D.attempted_x_pred(k)=string(jsonencode(r.x)); D.attempted_z_pred(k)=string(jsonencode(r.z));
    sources=["current_search_reference","current_evaluated_population_best","S1_training_best"];
    D.reference_source(k)=sources(j); D.kriging_train_seed(k)=string(p.trainSeed);
    D.coarse_best_predicted_F(k)=NaN; D.local_best_predicted_F(k)=NaN;
    D.local_predicted_improvement(k)=NaN; D.coarse_candidate_retained(k)=false;
    D.native_GP_mean_fallback(k)=false; D.fit_reuses_QP(k)=false;
    D.GPR_training_warning(k)=strlength(string(p.model.warnings))>1;
    D.shared_selection_and_QP_fit_seconds(k)=0;
    D.total_prediction_seconds(k)=p.selectionSeconds+p.model.seconds+r.seconds;
    D.prediction_error(k)=D.predicted_upper_objective(k)-D.true_upper_objective(k);
    D.absolute_prediction_error(k)=abs(D.prediction_error(k));
    D.start_indices(k)="[]"; D.start_positions_normalized(k)="[]"; D.min_start_separation(k)=NaN;
    D.search_target(k)="one Taylor solve for minimum F=-UF; no surrogate optimizer";
    if raw.evaluation_reused(j), D.evaluation_reused_from(k)=4+raw.evaluation_reused_from(j); end
    if D.prediction_valid(k)&&D.prediction_valid(2)
        D.distance_to_QP(k)=norm(p.predictions{j}.x-baseline.models(2).x);
    end
end
D.improvement_vs_QP=D.improvement_vs_QP_local;
details=D; state=struct('prepared',p,'evaluations',{evaluated.evaluations}, ...
    'event',event,'nextEvent',next,'lowerSeed',evaluated.lowerSeed);
end
function m=record(r,model,id,d)
m=struct('id',id,'fitValid',model.valid,'valid',r.valid,'reason',r.reason,'failureMessage',r.message, ...
    'x',r.x,'requestedX',r.x,'z',r.z,'predictedUF',-r.modelF,'predictedStd',NaN, ...
    'fitTime',model.seconds,'optimizationTime',r.seconds,'fitRMSE',model.fitRMSE, ...
    'designCondition',model.trainingCondition,'regularization',model.noiseSigma^2, ...
    'H',r.H,'payload',struct(),'startIndices',zeros(0,1),'startZ',zeros(0,d), ...
    'exitFlags',zeros(0,1),'optimizerFunctionCounts',zeros(0,1),'successfulStarts',0, ...
    'optimizerSolutions',zeros(0,d),'surrogateEvaluations',r.modelCalls+r.nativePredictCalls, ...
    'duplicateHistory',r.duplicateNear,'duplicateEarlierModel',false, ...
    'duplicateOptimizerSolutions',0,'boundaryRepaired',false,'atBoundary',false, ...
    'insideCommonRegion',r.valid,'gpMeanCheckError',model.meanCheckRelativeError, ...
    'gpWarnings',model.warnings);
end
