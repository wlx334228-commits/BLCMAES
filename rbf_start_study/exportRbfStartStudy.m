function exportRbfStartStudy(out,problems,runs)
if nargin<2, problems=1:8; end
if nargin<3, runs=1:20; end
% Each problem is a self-contained export. MAT checkpoints retain all line-search trials.
for smd=problems
    frozen=fullfile(out,'frozen'); full=fullfile(out,'full');
    for r=runs
        offState={}; offStart={}; fullState={}; fullStart={}; terminal={}; generations={}; individuals={};
        a=load(fullfile(frozen,sprintf('SMD%d_run%02d.mat',smd,r)));
        for t=1:numel(a.states)
            state=a.states{t};
            for name=["B1","B2","B3"]
                m=state.(name);
                [s,g]=describe(m,state.progress,smd,r,name,state.generation);
                s.fit_seconds=state.fits; % one shared, timed frozen reconstruction
                s.replay_max_error=state.replayError;
                s.delta_best_vs_B1=bestValue(state.B1)-bestValue(m);
                offState{end+1}=s; offStart{end+1}=g;
            end
        end
        for name=["A0","A1","B1","B2","B3"]
            a=load(fullfile(full,sprintf('SMD%d_%s_run%02d.mat',smd,name,r)));
            [rt,g]=collectNonlinearInjectionRun(a.ins,a.BI,a.meta);
            rt.variant(:)=name; g.variant(:)=name;
            terminal{end+1}=rt; generations{end+1}=g;
            logs=a.ins.predictionInjectionLog;
            for t=1:numel(logs)
                e=logs(t);
                if t>=10 && t<numel(logs) && startsWith(name,"B")
                    model=e.next_prediction_model;
                    progress=(e.UFE-logs(10).UFE)/(logs(end).UFE-logs(10).UFE);
                    if isfield(model,'starts') && ~isempty(model.starts)
                        [s,h]=describe(model,progress,smd,r,name,t);
                        fullState{end+1}=s; fullStart{end+1}=h;
                    end
                end
                eligible=t>10 && e.mean_update_applied;
                slots=e.injected_indices;
                for i=1:8
                    v=struct('SMD',smd,'run_no',r,'variant',name,'generation',t,'slot',i, ...
                        'x1',e.upper_after_injection(i,1),'x2',e.upper_after_injection(i,2), ...
                        'true_UF',e.upper_objective_after_true_evaluation(i),'raw_LF',e.raw_LF(i),'raw_RF',e.raw_RF(i), ...
                        'post_UF',e.population_UF(i),'post_LF',e.post_LF(i),'post_RF',e.post_RF(i), ...
                        'raw_LFE',e.raw_LFE(i),'refine_LFE',e.refinement_LFE*(i==e.refinement_target), ...
                        'conditional_lower_gap',NaN,'rank',e.fitness_rank(i),'applied',e.mean_update_applied, ...
                        'parent',ismember(i,e.selected_parent_indices),'generation_best',i==e.generation_best_index, ...
                        'model_rank',0,'pred_F',NaN,'error_F_std',NaN,'nearest_train',NaN, ...
                        'dist_to_P1',NaN,'angle_to_P1',NaN,'beats_P1',NaN,'rescues_P1',NaN);
                    j=find(slots==i,1);
                    if ~isempty(j)
                        v.model_rank=j;
                        if startsWith(name,"B")
                            m=logs(t-1).next_prediction_model; v.pred_F=m.valuesF(j);
                            v.error_F_std=(v.pred_F+v.true_UF)/std(m.selectedSamples(:,end));
                            v.nearest_train=min(vecnorm(m.selectedSamples(:,3:4)-m.points(j,:),2,2))/m.scale;
                            if j>1
                                x=m.points(j,:); first=m.points(1,:); ctr=e.cma_mean_before_sampling(1:2);
                                v.dist_to_P1=norm(x-first)/m.scale;
                                u=x-ctr; w=first-ctr;
                                if norm(u)*norm(w)>0, v.angle_to_P1=acosd(max(-1,min(1,dot(u,w)/(norm(u)*norm(w))))); end
                                v.beats_P1=v.true_UF>e.upper_objective_after_true_evaluation(slots(1));
                                if eligible, v.rescues_P1=v.parent && ~ismember(slots(1),e.selected_parent_indices); end
                            end
                        end
                    end
                    individuals{end+1}=v;
                end
            end
        end
    saveRows(frozen,'states',smd,r==runs(1),offState); saveRows(frozen,'starts',smd,r==runs(1),offStart);
    saveRows(full,'states',smd,r==runs(1),fullState); saveRows(full,'starts',smd,r==runs(1),fullStart);
    saveRows(full,'runs',smd,r==runs(1),terminal); saveRows(full,'generations',smd,r==runs(1),generations); saveRows(full,'individuals',smd,r==runs(1),individuals);
    end
    fprintf('SMD%d CSV ready\n',smd);
end
end
function saveRows(folder,name,smd,first,rows)
if isempty(rows), return; end
if istable(rows{1}), T=vertcat(rows{:}); else, T=struct2table(vertcat(rows{:})); end
file=fullfile(folder,sprintf('%s_SMD%d.csv',name,smd));
if first, writetable(T,file); else, writetable(T,file,'WriteMode','append','WriteVariableNames',false); end
end
function b=bestValue(m)
b=NaN; if ~isempty(m.acceptedStarts), b=m.starts(m.acceptedStarts(1)).value; end
end
function [s,g]=describe(m,progress,smd,r,name,t)
starts=m.starts; ids=m.acceptedStarts;
z=vertcat(starts.start); ends=vertcat(starts.z);
dist=pdist(z); gap=pdist(ends);
C=[starts.converged]; pair=nchoosek(1:5,2);
both=C(pair(:,1)) & C(pair(:,2)); neither=~(C(pair(:,1)) | C(pair(:,2)));
Z=(m.selectedSamples(:,3:4)-m.reference)/m.scale;
hull=convhull(Z); inside=inpolygon(ends(:,1),ends(:,2),Z(hull,1),Z(hull,2));
n=numel(ids); values=nan(1,3); values(1:n)=[starts(ids).value];
stage="early"; if progress>=2/3, stage="late"; elseif progress>=1/3, stage="middle"; end
s=struct('SMD',smd,'run_no',r,'variant',name,'source_generation',t,'stage',stage, ...
    'start_mean',mean(dist),'start_min',min(dist),'start_max',max(dist),'converged',sum(C), ...
    'pre_dedup',nnz([starts.acceptable]),'distinct',m.distinctCount,'retained',n, ...
    'retained_converged',nnz(C(ids)),'retained_approximate',nnz([starts(ids).approximate]), ...
    'duplicate_pairs',nnz(gap<=.01),'both_conv_pairs',nnz(both),'duplicate_both_conv',nnz(both & gap<=.01), ...
    'both_nonconv_pairs',nnz(neither),'duplicate_both_nonconv',nnz(neither & gap<=.01), ...
    'end_mean',mean(pdist(ends(ids,:))),'hull_out',sum(~inside(ids)), ...
    'p1_standard_F',values(1),'p2_standard_F',values(2),'p3_standard_F',values(3), ...
    'surrogate_evals',m.surrogateEvaluations,'fit_seconds',m.fitSeconds, ...
    'pool_seconds',m.poolSeconds,'select_seconds',m.selectionSeconds,'gd_seconds',m.descentSeconds, ...
    'search_seconds',m.searchSeconds,'center',m.knowledge(1),'population_best',m.knowledge(2), ...
    'training_best',m.knowledge(3),'extra_pool_fill',sum(m.knowledge=="outside" | m.knowledge=="duplicate"));
for j=1:5
    a=starts(j); idx=find(ids==j,1); rank=0; if ~isempty(idx), rank=idx; end
    x=m.reference+m.scale*a.start; y=m.reference+m.scale*a.z;
    h=struct('SMD',smd,'run_no',r,'variant',name,'source_generation',t,'stage',stage,'start_no',j, ...
        'source',a.source,'z1',a.start(1),'z2',a.start(2),'end_z1',a.z(1),'end_z2',a.z(2), ...
        'start_x1',x(1),'start_x2',x(2),'end_x1',y(1),'end_x2',y(2), ...
        'start_radius',norm(a.start),'nearest_train_start',min(vecnorm(Z-a.start,2,2)), ...
        'nearest_train_end',min(vecnorm(Z-a.z,2,2)),'pool_rank',a.poolRank, ...
        'start_standard_F',a.startValue,'end_standard_F',a.value,'model_gain',a.startValue-a.value, ...
        'updates',a.updates,'evals',a.evaluations,'move',norm(a.z-a.start), ...
        'residual',a.projectedGradient,'converged',a.converged,'approximate',a.approximate, ...
        'reason',string(a.reason),'acceptable',a.acceptable,'outside_hull',~inside(j), ...
        'retained_rank',rank,'seconds',a.seconds);
    if j==1, g=h; else, g(j,1)=h; end
end
end
