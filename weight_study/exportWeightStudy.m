function exportWeightStudy(out,problems,nRuns)
if nargin<2,problems=1:8;end
if nargin<3,nRuns=20;end
names=["A0","G1","G2","G3","G4"]; weights=cell(5,1);
for smd=problems
    runs={};generations={};parents={};
    for r=1:nRuns
        for j=1:5
            name=names(j);
            data=load(fullfile(out,sprintf('SMD%d_%s_run%02d.mat',smd,name,r)));
            [run,G,P]=describe(data);
            runs{end+1}=run;generations{end+1}=G;parents{end+1}=P;
            if isempty(weights{j})
                par=data.ins.upperRecombination;
                weights{j}=struct2table(rmfield(par,'weights'));weights{j}.variant=name;
                for h=1:4,weights{j}.("w"+h)=par.weights(h);end
            end
        end
    end
    writetable(vertcat(runs{:}),fullfile(out,sprintf('runs_SMD%d.csv',smd)));
    writetable(vertcat(generations{:}),fullfile(out,sprintf('generations_SMD%d.csv',smd)));
    writetable(vertcat(parents{:}),fullfile(out,sprintf('parents_SMD%d.csv',smd)));
    fprintf('Exported SMD%d\n',smd);
end
writetable(vertcat(weights{:}),fullfile(out,'weights.csv'));
end

function [run,G,P]=describe(data)
ins=data.ins;cfg=data.BI;meta=data.meta;
logs=ins.predictionInjectionLog;n=numel(logs);
base=struct('SMD',meta.smd,'run_no',meta.run,'seed',meta.seed,'variant',meta.variant);
r=base;r.alpha=cfg.upperWeightAlpha;r.upper_error=abs(ins.UF-cfg.u_fopt);r.lower_error=abs(ins.LF-cfg.l_fopt);
r.UFE=ins.UFEs;r.LFE=ins.LFEs;r.TFE=r.UFE+r.LFE;r.runtime_seconds=meta.seconds;
r.upper_success=r.upper_error<cfg.u_ftol;r.lower_success=r.lower_error<cfg.l_ftol;
r.joint_success=r.upper_success&&r.lower_success;r.termination_reason=string(logs(end).termination_reason);r.generations=n;
run=struct2table(r);rows=cell(n,1);par=cell(n*4,1);count=0;
previous=nan(1,5);best=-Inf;history=nan(n,1);
for t=1:n
    e=logs(t);row=base;row.generation=t;row.UFE=e.UFE;row.LFE=e.LFE_total;row.TFE=row.UFE+row.LFE;
    row.upper_error=abs(ins.record(t).UF-cfg.u_fopt);row.lower_error=abs(ins.record(t).LF-cfg.l_fopt);
    if t==n,row.upper_error=r.upper_error;row.lower_error=r.lower_error;end
    pop=e.joint_for_cma_update;fit=e.population_fit;row.mean_fit=mean(fit);row.best_fit=max(fit);
    row.upper_diversity=mean(pdist(pop(:,1:2)));row.joint_diversity=mean(pdist(pop));
    % Track all real upper evaluations, including original and refined individuals.
    best=max([best;e.upper_objective_after_true_evaluation(:);e.population_UF(:);e.elite_after_refinement_UF]);
    if e.external_refinement_upper_evaluated,best=max(best,e.external_refinement_UF);end
    history(t)=best;row.best_UF=best;row.mueff=ins.upperRecombination.mueff;
    before=e.cma_mean_before_sampling;after=e.cma_mean_after_update;move=after-before;
    row.mean_before=encode(before);row.mean_after=encode(after);row.ux_before=before(1);row.uy_before=before(2);
    row.ux_after=after(1);row.uy_after=after(2);row.move_vector=encode(move);
    row.updated=e.mean_update_applied;row.joint_step=NaN;row.upper_step=NaN;row.upper_angle=NaN;row.joint_angle=NaN;
    row.rank34_share=NaN;row.rank34_projection=NaN;
    if row.updated
        row.joint_step=norm(move);row.upper_step=norm(move(1:2));
        row.upper_angle=angleBetween(move(1:2),previous(1:2));row.joint_angle=angleBetween(move,previous);
        previous=move;
        vectors=e.sigma_before_sampling*e.parent_recombination_weights.*e.parent_clipped_steps;
        assert(norm(move-sum(vectors,1))<1e-10*max(1,norm(before)));
        lengths=vecnorm(vectors(:,1:2),2,2);
        if sum(lengths)>0,row.rank34_share=sum(lengths(3:4))/sum(lengths);end
        if row.upper_step>0,row.rank34_projection=dot(sum(vectors(3:4,1:2),1),move(1:2))/row.upper_step^2;end
        for rank=1:4
            slot=e.selected_parent_indices(rank);assert(e.fitness_rank(slot)==rank);
            p=base;p.generation=t;p.rank=rank;p.slot=slot;p.UF=e.population_UF(slot);p.fitness=fit(slot);
            p.weight=e.parent_recombination_weights(rank);p.coordinates=encode(pop(slot,:));p.weighted_move=encode(vectors(rank,:));
            p.upper_length=lengths(rank);p.clip_factor=e.parent_step_scales(rank);
            count=count+1;par{count}=p;
        end
    end
    row.sigma_before=e.sigma_before_sampling;row.sigma_after=e.sigma_after_update;
    row.eigen_before=encode(eig(e.C_before_sampling));row.eigen_after=encode(eig(e.C_after_update));
    row.cond_before=cond(e.C_before_sampling);row.cond_after=cond(e.C_after_update);
    row.upper_cond=cond(e.C_after_update(1:2,1:2));
    rows{t}=row;
end
G=struct2table(vertcat(rows{:}));P=struct2table(vertcat(par{1:count}));
G.current_gain=[NaN;diff(history)];
for horizon=[1 3 5]
    gain=nan(n,1);gain(1:n-horizon)=history(1+horizon:n)-history(1:n-horizon);
    G.("future_gain"+horizon)=gain;
end
end
function s=encode(x)
s=string(jsonencode(x));
end
function a=angleBetween(x,y)
v=norm(x)*norm(y);a=NaN;
if v>0,a=acosd(max(-1,min(1,dot(x,y)/v)));end
end
