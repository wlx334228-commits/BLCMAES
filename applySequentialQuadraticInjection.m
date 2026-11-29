function [upper,lower,entry] = applySequentialQuadraticInjection( ...
    CMA,rawUpper,rawLower,generation,BI,options,state)
%APPLYSEQUENTIALQUADRATICINJECTION Original P1 plus a second analytic QP.
% P1 stays in slot lambda, exactly as in K1. P2 replaces slot lambda-1.
% Neither fitting step evaluates a real objective or consumes random draws.
% Both use the same eligible true archive and the existing quadratic rules.

firstOptions=options;
firstOptions.mode='K1'; firstOptions.predictionInjectCount=1;
firstOptions.candidatePolicy='direct_plus_auxiliary';
firstOptions.usesAuxiliary=false;
[upper,lower,entry]=applyPredictionInjection( ...
    CMA,rawUpper,rawLower,generation,BI,firstOptions,state);
entry.mode=options.mode;
entry.candidate_policy=options.candidatePolicy;
entry.prediction_inject_count=2;
entry.requested_injected_count=2;
second=struct('attempted',false,'fit_valid',false,'injected',false, ...
    'reason','p1_not_injected','index',NaN,'source_generation',NaN, ...
    'selection_centre',NaN(1,BI.u_dim),'requested_x',NaN(1,BI.u_dim), ...
    'actual_x',NaN(1,BI.u_dim),'boundary_repaired',false(1,BI.u_dim), ...
    'distance_to_P1',NaN,'numerically_coincident',false, ...
    'coincidence_tolerance',1e-8,'sample_overlap',NaN, ...
    'sample_count',0,'fit_seconds',0,'model',struct());
if entry.prediction_valid_used
    second.attempted=true;
    second.selection_centre=entry.x_pred_actual;
    second.source_generation=state.pending.source_generation;
    clock=tic;
    model=fitLocalUpperQuadratic(state.history,second.selection_centre, ...
        second.source_generation,options);
    second.fit_seconds=toc(clock);
    second.model=model; second.fit_valid=model.valid;
    second.reason=model.reason; second.sample_count=size(model.selectedSamples,1);
    if isfield(state.pending.model,'selectedSamples')
        first=state.pending.model.selectedSamples;
        second.sample_overlap=size(intersect(first(:,1:2), ...
            model.selectedSamples(:,1:2),'rows'),1);
    end
    if model.valid
        index=size(rawUpper,1)-1;
        second.index=index; second.requested_x=model.x_pred;
        x=model.x_pred;
        high=x>BI.u_ub; low=x<BI.u_lb;
        % Identical to the existing direct-candidate boundary rule.
        x(high)=(rawUpper(index,high)+BI.u_ub(high))/2;
        x(low)=(rawUpper(index,low)+BI.u_lb(low))/2;
        second.boundary_repaired=high|low;
        if isreal(x)&&all(isfinite(x))&&all(x>=BI.u_lb)&&all(x<=BI.u_ub)
            second.actual_x=x; second.injected=true;
            second.distance_to_P1=norm(x-entry.x_pred_actual);
            second.numerically_coincident= ...
                second.distance_to_P1<=second.coincidence_tolerance;
            % Keep valid coincident points as requested; report the overlap
            % rather than silently changing the two-point experiment.
            upper(index,:)=x;
            entry.source_labels{index}='predicted_p2';
            entry.injection_reason='sequential_p1_p2_injected';
        else
            second.reason='invalid_repaired_prediction';
        end
    end
    if ~second.injected
        entry.injection_reason=['p2_' second.reason '_p1_only'];
    end
end
entry.sequential_quadratic=second;
entry.upper_after_injection=upper;
entry.lower_after_injection=lower;
entry.joint_after_injection=[upper,lower];
entry.injected_indices=find(~strcmp(entry.source_labels,'normal'))';
entry.injected_count=numel(entry.injected_indices);
entry.effective_injected_count=entry.injected_count;
entry.normal_sample_count=size(rawUpper,1)-entry.injected_count;
end
