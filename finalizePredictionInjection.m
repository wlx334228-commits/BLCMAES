function [state,entry] = finalizePredictionInjection( ...
    state,entry,POP,elite,extraRefinedElite,samplingMean,generation,BI, ...
    options,UFE,LFE)
%FINALIZEPREDICTIONINJECTION Archive actual evaluations and fit t+1 model.
if isempty(state)
    state = initializePredictionInjectionState(BI,options);
end

populationUF = [POP.UF];
populationFit = [POP.fit];
jointForUpdate = cell2mat(arrayfun(@(p)[p.UX p.LX],POP', ...
    'UniformOutput',false));
[~,fitnessOrder] = sort(-populationFit);
fitnessRank = NaN(numel(POP),1);
fitnessRank(fitnessOrder) = 1:numel(POP);
bestIndex = fitnessOrder(1);
previousBest = state.bestUF;
state.bestUF = max([state.bestUF,populationUF,elite.UF]);

entry.joint_for_cma_update = jointForUpdate;
entry.population_UF = populationUF(:);
entry.population_fit = populationFit(:);
entry.fitness_rank = fitnessRank;
entry.generation_best_index = bestIndex;
entry.generation_best_source = entry.source_labels{bestIndex};
entry.direct_is_generation_best = strcmp(entry.generation_best_source, ...
    'predicted_direct');
entry.auxiliary_is_generation_best = strcmp(entry.generation_best_source, ...
    'predicted_auxiliary');
directIndices = find(strcmp(entry.source_labels,'predicted_direct'));
auxiliaryIndices = find(strcmp(entry.source_labels,'predicted_auxiliary'));
entry.direct_fitness_ranks = fitnessRank(directIndices);
entry.auxiliary_fitness_ranks = fitnessRank(auxiliaryIndices);
entry.direct_true_UF = NaN;
entry.direct_better_than_normal_pair_rate = NaN;
entry.direct_better_than_all_normal = false;
if numel(directIndices) == 1
    % Use the one true evaluation at the injected location, before an
    % optional existing refinement can alter POP(bestIdx).  This is the
    % direct-point quality requested for model comparison; the separately
    % logged fitness rank still reflects the exact post-refinement state
    % actually supplied to the original CMA-ES selection/update.
    directUF = entry.upper_objective_after_true_evaluation(directIndices);
    normalUF = entry.upper_objective_after_true_evaluation( ...
        strcmp(entry.source_labels,'normal'));
    entry.direct_true_UF = directUF;
    if ~isempty(normalUF)
        entry.direct_better_than_normal_pair_rate = mean(directUF > normalUF);
        entry.direct_better_than_all_normal = all(directUF > normalUF);
    end
end
entry.new_best_so_far = populationUF(bestIndex) > previousBest;
entry.best_so_far_UF = state.bestUF;
entry.UFE = UFE;
entry.LFE_total = LFE;
entry.elite_after_refinement_joint = [elite.UX,elite.LX];
entry.elite_after_refinement_UF = elite.UF;
entry.external_refinement_upper_evaluated = ~isempty(extraRefinedElite);
if isfield(BI,'rbfHistorySelection')
    entry.external_LF=NaN; entry.external_RF=NaN;
    if ~isempty(extraRefinedElite)
        entry.external_LF=extraRefinedElite.LF; entry.external_RF=extraRefinedElite.RF;
    end
end
if ~isempty(extraRefinedElite)
    entry.external_refinement_joint = [extraRefinedElite.UX,extraRefinedElite.LX];
    entry.external_refinement_UF = extraRefinedElite.UF;
    entry.external_refinement_UFE = UFE;
end
entry.new_best_so_far = state.bestUF > previousBest;
entry.external_refinement_is_new_best = ...
    entry.new_best_so_far && entry.external_refinement_upper_evaluated && ...
    extraRefinedElite.UF >= max(populationUF);

if options.rlEnabled
    % The two auxiliary candidates share exactly one pre-sampling action.
    % Their single reward is formed only now, from their already completed
    % true evaluations; no additional upper/lower evaluation is introduced.
    [state.rlState,rlUpdate] = updatePredictionRLActor( ...
        state.rlState,entry,previousBest,BI,options);
    entry.rl_actor_updated = rlUpdate.updated;
    entry.rl_update_reason = rlUpdate.reason;
    entry.rl_reward = rlUpdate.reward;
    entry.rl_reward_aux_vs_normal = rlUpdate.reward_aux_vs_normal;
    entry.rl_reward_aux_vs_direct = rlUpdate.reward_aux_vs_direct;
    entry.rl_reward_history_improvement = rlUpdate.reward_history_improvement;
    entry.rl_reward_baseline_before = rlUpdate.reward_baseline_before;
    entry.rl_reward_baseline_after = rlUpdate.reward_baseline_after;
    entry.rl_advantage = rlUpdate.advantage;
    entry.rl_auxiliary_UF = rlUpdate.auxiliary_UF;
    entry.rl_auxiliary_direction_performance = ...
        rlUpdate.auxiliary_direction_performance;
    entry.rl_gradient_norm_before_clip = rlUpdate.gradient_norm_before_clip;
    entry.rl_gradient_norm_after_clip = rlUpdate.gradient_norm_after_clip;
    entry.rl_actor_step_before = rlUpdate.actor_step_before;
    entry.rl_actor_step_after = rlUpdate.actor_step_after;
    entry.rl_actor_parameter_norm_before = ...
        rlUpdate.actor_parameter_norm_before;
    entry.rl_actor_parameter_norm_after = ...
        rlUpdate.actor_parameter_norm_after;
    entry.rl_actor_parameters_before = rlUpdate.actor_parameters_before;
    entry.rl_actor_parameters_after = rlUpdate.actor_parameters_after;
end

if isfield(BI,'i2') || isfield(BI,'i7') || isfield(BI,'i10')
    if ~isfield(state,'spaceTree'), state.spaceTree=[]; end
    if isfield(BI,'i10')
        [state.spaceTree,model]=updateI10Regions(state.spaceTree,entry,extraRefinedElite, ...
            samplingMean(1:BI.u_dim),generation,BI.u_lb,BI.u_ub,BI.i10,options);
    elseif isfield(BI,'i7')
        [state.spaceTree,model]=updateI7Regions(state.spaceTree,entry,extraRefinedElite, ...
            samplingMean(1:BI.u_dim),generation,BI.u_lb,BI.u_ub,BI.i7,options);
    else
        [state.spaceTree,model]=updateI2Tree(state.spaceTree,entry,samplingMean(1:BI.u_dim), ...
            generation,BI.u_lb,BI.u_ub,BI.i2,options);
    end
    state.pending=struct('valid',model.valid,'x_pred',model.x_pred, ...
        'source_generation',generation,'model',model);
    entry.next_prediction_valid=model.valid;
    entry.next_prediction_reason=model.reason;
    entry.next_x_pred=model.x_pred;
    entry.next_prediction_model=model;
elseif options.usesPrediction
    historyColumns = BI.u_dim + 3;
    rows = zeros(numel(POP),historyColumns);
    for i = 1:numel(POP)
        rows(i,:) = [generation,i,POP(i).UX,POP(i).UF];
    end
    if ~isempty(extraRefinedElite)
        rows(end+1,:) = [generation,numel(POP)+1, ...
            extraRefinedElite.UX,extraRefinedElite.UF];
    end
    state.history = [state.history;rows];
    if ~options.useAllHistory
        state.history = state.history(state.history(:,1) >= ...
            generation-options.historyGenerations+1,:);
    end
    if isfield(BI,'rbfStartStrategy') && strcmp(BI.rbfStartStrategy,'historical_means')
        % This trajectory survives eviction from the ten-generation UF archive.
        state.upperMeanHistory(generation,:) = samplingMean(1:BI.u_dim);
        BI.upperMeanHistory = state.upperMeanHistory;
    end
    if isfield(BI,'centerStudy') && generation>=options.startGeneration
        model=fitCenteredRbf(state.history,samplingMean(1:BI.u_dim), ...
            POP(bestIndex).UX,generation,BI,options);
    else
        model = fitLocalUpperPredictionModel(state.history, ...
            samplingMean(1:BI.u_dim),generation,BI,options,state.modelStream);
    end
    state.pending = struct('valid',model.valid,'x_pred',model.x_pred, ...
        'source_generation',generation,'model',model);
    entry.next_prediction_valid = model.valid;
    entry.next_prediction_reason = model.reason;
    entry.next_x_pred = model.x_pred;
    entry.next_prediction_model = model;
else
    entry.next_prediction_reason = 'disabled_A0';
end
end
