function [run,G,C,S]=collectNonlinearInjectionRun(ins,BI,meta)
% Align the model built after evaluation at t with its use at t+1.
logs=ins.predictionInjectionLog; n=numel(logs); id=meta.id;
base=struct('SMD',meta.smd,'run_no',meta.run,'seed',meta.seed,'variant',"A"+id);
generationRows=cell(n,1); candidateRows=cell(n*3,1); startRows=cell(n*5,1); nc=0; ns=0;
for k=1:n
    e=logs(k); idx=e.injected_indices; count=numel(idx);
    selected=ismember(idx,e.selected_parent_indices);
    row=base; row.generation=k; row.UFE=e.UFE; row.LFE=e.LFE_total;
    row.elite_UF=ins.record(k).UF; row.elite_LF=ins.record(k).LF;
    if k==n, row.elite_UF=ins.UF; row.elite_LF=ins.LF; end
    row.upper_error=abs(row.elite_UF-BI.u_fopt); row.lower_error=abs(row.elite_LF-BI.l_fopt);
    row.historical_best_UF=e.best_so_far_UF;
    row.sigma=e.sigma_before_sampling; row.mean=string(jsonencode(e.cma_mean_before_sampling));
    row.covariance=string(jsonencode(e.C_before_sampling));
    row.normal_count=e.normal_sample_count; row.injected=count;
    row.real_parent_selection=e.mean_update_applied; row.selected=sum(selected);
    row.generation_best_injected=ismember(e.generation_best_index,idx);
    row.injection_reason=string(e.injection_reason); row.stop_reason=string(e.termination_reason);
    row.eligible_injection=(id>0 && k>10); row.fit_success=false; row.generation_attempt=(id>0&&k>=10);
    row.next_distinct=0; row.next_retained=0; row.next_failure=string(e.next_prediction_reason);
    row.fit_seconds=0; row.search_seconds=0; row.surrogate_evaluations=0;
    row.converged_pairs=0; row.merged_pairs=0; row.normalized_pair_distances="[]";
    model=e.next_prediction_model;
    if id==1 && row.generation_attempt
        row.fit_success=all(isfinite(model.coefficients)); row.next_distinct=double(model.valid);
        row.next_retained=row.next_distinct; row.fit_seconds=model.fitSeconds;
    elseif id>=2 && row.generation_attempt && isfield(model,'fitValid')
        row.fit_success=model.fitValid; row.fit_seconds=model.fitSeconds; row.search_seconds=model.searchSeconds;
        row.surrogate_evaluations=model.surrogateEvaluations; row.next_distinct=model.distinctCount;
        row.next_retained=size(model.points,1); row.converged_pairs=model.convergedPairs; row.merged_pairs=model.mergedPairs;
        for j=1:numel(model.starts)
            s=model.starts(j); a=base; a.source_generation=k; a.start_no=j;
            a.start_z=string(jsonencode(s.start)); a.end_z=string(jsonencode(s.z));
            a.start_standard_F=s.startValue; a.end_standard_F=s.value; a.reason=string(s.reason);
            a.converged=s.converged; a.on_boundary=s.boundary; a.approximate=s.approximate;
            a.passed_quality_filter=s.acceptable; a.retained=ismember(j,model.acceptedStarts);
            a.updates=s.updates; a.evaluations=s.evaluations; a.projected_gradient=s.projectedGradient;
            ns=ns+1; startRows{ns}=a;
        end
    end
    if k>1 && id>=2
        prev=logs(k-1).next_prediction_model;
        if count>0, assert(isequal(e.upper_after_injection(idx,:),prev.points)); end
        if count>1
            row.normalized_pair_distances=string(jsonencode(pdist(prev.points)/prev.scale));
        end
    end
    for j=1:count
        slot=idx(j); c=base; c.generation=k; c.slot=slot; c.model_rank=j;
        c.x=string(jsonencode(e.upper_after_injection(slot,:)));
        c.true_UF=e.upper_objective_after_true_evaluation(slot); c.update_UF=e.population_UF(slot);
        c.fitness_rank=e.fitness_rank(slot); c.update_applied=e.mean_update_applied;
        c.selected_parent=selected(j); c.generation_best=(slot==e.generation_best_index);
        c.predicted_F=-e.predicted_UF_by_model; c.endpoint_type="analytic_QP";
        if id>=2
            c.predicted_F=prev.valuesF(j); s=prev.starts(prev.acceptedStarts(j));
            if s.approximate, c.endpoint_type="budget_approximation";
            elseif s.boundary, c.endpoint_type="boundary_stationary";
            else, c.endpoint_type="interior_stationary"; end
        end
        nc=nc+1; candidateRows{nc}=c;
    end
    generationRows{k}=row;
end
G=struct2table(vertcat(generationRows{:})); C=table(); S=table();
if nc, C=struct2table(vertcat(candidateRows{1:nc})); end
if ns, S=struct2table(vertcat(startRows{1:ns})); end
r=base; r.upper_error=abs(ins.UF-BI.u_fopt); r.lower_error=abs(ins.LF-BI.l_fopt);
r.upper_success=r.upper_error<BI.u_ftol; r.lower_success=r.lower_error<BI.l_ftol;
r.joint_success=r.upper_success && r.lower_success;
r.UFE=ins.UFEs; r.LFE=ins.LFEs; r.runtime_seconds=meta.seconds; r.generations=n;
r.fit_attempts=sum(G.generation_attempt); r.fit_successes=sum(G.fit_success);
r.valid_generated_generations=nnz(G.next_retained); r.generated_points=sum(G.next_distinct);
r.injected_generations=nnz(G.injected); r.injected_points=sum(G.injected);
r.fit_seconds=sum(G.fit_seconds); r.search_seconds=sum(G.search_seconds); r.surrogate_evaluations=sum(G.surrogate_evaluations);
r.selected_parents=sum(G.selected); r.parent_eligible_points=sum(G.injected(G.real_parent_selection));
r.parent_rate=r.selected_parents/r.parent_eligible_points;
r.best_count=sum(G.generation_best_injected); r.best_rate=r.best_count/r.injected_points;
r.converged_pairs=sum(G.converged_pairs); r.coincident_converged_pairs=sum(G.merged_pairs);
r.coincidence_rate=r.coincident_converged_pairs/r.converged_pairs;
r.eligible_generations=nnz(G.eligible_injection);
for i=0:3
    col=sprintf('inject%d_generations',i); r.(col)=nnz(G.eligible_injection & G.injected==i);
    r.(sprintf('inject%d_rate',i))=r.(col)/r.eligible_generations;
end
r.approximate_points=0; r.boundary_stationary_points=0;
if nc
    r.approximate_points=nnz(C.endpoint_type=="budget_approximation");
    r.boundary_stationary_points=nnz(C.endpoint_type=="boundary_stationary");
end
r.termination_reason=G.stop_reason(end); run=struct2table(r);
assert(r.fit_successes<=r.fit_attempts && r.injected_points==nc);
end
