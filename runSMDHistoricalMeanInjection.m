function out=runSMDHistoricalMeanInjection(problems,nRuns)
% Real one-point RBF injection, original five starts vs all feasible past means.
if nargin<1 || isempty(problems), problems=1:8; end
if nargin<2 || isempty(nRuns), nRuns=20; end
validateattributes(problems,{'numeric'},{'vector','integer','>=',1,'<=',8});
validateattributes(nRuns,{'numeric'},{'scalar','integer','>=',1,'<=',20});
problems=problems(:)'; assert(numel(unique(problems))==numel(problems));
root=fileparts(mfilename('fullpath')); addpath(root,fullfile(root,'BLEA_D'));
out=fullfile(root,'results_historical_mean_injection', ...
    sprintf('SMD%s_%druns',strjoin(string(problems),'_'),nRuns));
if ~isfolder(out), mkdir(out); end
global ulFunctionEvaluations llFunctionEvaluations
saved=rng; u=ulFunctionEvaluations; l=llFunctionEvaluations;
cleanup=onCleanup(@() restore(saved,u,l)); %#ok<NASGU>
testHistoricalMeanInjection;
runs={}; generations={};
for smd=problems
    for r=1:nRuns
        seed=20*(smd-1)+r;
        variants=["A2","HM1"];
        if mod(seed,2)==0, variants=fliplr(variants); end
        for name=variants
            file=fullfile(out,sprintf('SMD%d_%s_run%02d.mat',smd,name,r));
            if isfile(file)
                load(file,'ins','BI','seconds');
            else
                BI=nonlinearInjectionProblem(smd,seed,2);
                BI.rbfStartStrategy="B1"; % original selector, single-point cap from A2
                if name=="HM1", BI.rbfStartStrategy="historical_means"; end
                rng(seed,'twister'); timer=tic; ins=BLCMAES(BI); seconds=toc(timer);
            end
            [run,gen]=extractRun(ins,BI,seconds,smd,r,seed,name);
            if ~isfile(file)
                tmp=[tempname(out) '.mat']; save(tmp,'ins','BI','seconds','smd','r','seed','name','-v7');
                movefile(tmp,file);
            end
            runs{end+1}=run; generations{end+1}=gen; %#ok<AGROW>
        end
    end
    fprintf('SMD%d: %d matched pairs complete.\n',smd,nRuns);
end
R=struct2table(vertcat(runs{:})); G=vertcat(generations{:});
writetable(R,fullfile(out,'runs.csv')); writetable(G,fullfile(out,'generations.csv'));
metrics=["upper_error","lower_error","UFE","LFE","seconds","surrogate_evaluations"];
rows={};
for smd=problems
    a=sortrows(R(R.SMD==smd & R.variant=="A2",:),'seed');
    h=sortrows(R(R.SMD==smd & R.variant=="HM1",:),'seed'); assert(isequal(a.seed,h.seed));
    pvalues=nan(1,numel(metrics));
    for j=1:numel(metrics)
        x=h.(metrics(j)); y=a.(metrics(j));
        if nRuns>=3
            if all(x==y), pvalues(j)=1; else, pvalues(j)=signrank(x,y,'method','exact'); end
        end
    end
    [ps,order]=sort(pvalues); adjusted=nan(size(ps));
    if nRuns>=3, adjusted(order)=min(1,cummax(ps.*(numel(ps):-1:1))); end
    for j=1:numel(metrics)
        x=h.(metrics(j)); y=a.(metrics(j));
        rows(end+1,:)={smd,metrics(j),median(y),iqr(y),median(x),iqr(x), ...
            sum(a.success),sum(h.success),nRuns,pvalues(j),adjusted(j)}; %#ok<AGROW>
    end
end
summary=cell2table(rows,'VariableNames',{'SMD','metric','A2_median','A2_IQR','HM1_median', ...
    'HM1_IQR','A2_joint_success','HM1_joint_success','pairs','p_signedrank','p_holm'});
writetable(summary,fullfile(out,'summary.csv'));
end

function [run,G]=extractRun(ins,BI,seconds,smd,r,seed,name)
logs=ins.predictionInjectionLog; n=numel(logs);
assert(all([logs.consistency_passed]) && all([logs.population_size]==8) && all([logs.injected_count]<=1));
assert(ins.UFEs==8*n+nnz([logs.population_refinement_upper_evaluated])+nnz([logs.external_refinement_upper_evaluated]));
means=vertcat(logs.cma_mean_before_sampling); means=means(:,1:BI.u_dim);
rows=cell(n,1);
for t=1:n
    e=logs(t); m=e.next_prediction_model;
    v=struct('SMD',smd,'run_no',r,'seed',seed,'variant',name,'source_generation',t, ...
        'UFE',e.UFE,'LFE',e.LFE_total,'reached_next_generation',t<n,'actual_injected_now',e.injected_count, ...
        'model_valid',e.next_prediction_valid,'reason',string(e.next_prediction_reason),'starts',0, ...
        'outside',0,'duplicates',0,'winner_generation',NaN,'winner_age',NaN, ...
        'current_start_accepted',NaN,'gain_vs_current_standard_F',NaN,'distance_vs_current_endpoint',NaN, ...
        'generated_for_next',0,'injected_next',0,'winner_real_UF',NaN,'parent_selected_next',NaN, ...
        'winner_model_F',NaN,'surrogate_evals',0,'fit_seconds',0,'search_seconds',0);
    if isfield(m,'starts')
        v.starts=numel(m.starts); v.surrogate_evals=m.surrogateEvaluations;
        v.fit_seconds=m.fitSeconds; v.search_seconds=m.searchSeconds;
        if isfield(m,'meanStartStatus')
            eligible=m.meanStartGenerations;
            assert(numel(m.meanStartStatus)==t && isequal(eligible,find(m.meanStartStatus=="used")));
            assert(isempty(eligible) || isequal(vertcat(m.starts.start),(means(eligible,:)-m.reference)/m.scale));
            v.outside=nnz(m.meanStartStatus=="outside"); v.duplicates=nnz(m.meanStartStatus=="duplicate");
            if m.valid
                best=m.acceptedStarts(1);
                v.winner_generation=eligible(best); v.winner_age=t-v.winner_generation;
                % An exactly repeated current mean is represented by its first appearance.
                cur=find(all(means(eligible,:)==m.reference,2),1);
                if ~isempty(cur)
                    v.current_start_accepted=m.starts(cur).acceptable;
                    if m.starts(cur).acceptable
                        v.gain_vs_current_standard_F=m.starts(cur).value-m.starts(best).value;
                        v.distance_vs_current_endpoint=norm(m.starts(cur).z-m.starts(best).z);
                    end
                end
            end
        end
        if m.valid
            assert(numel(m.acceptedStarts)==1 && m.starts(m.acceptedStarts).value==min([m.starts([m.starts.acceptable]).value]));
            v.generated_for_next=1; v.winner_model_F=m.valuesF(1);
        end
    end
    if t<n
        next=logs(t+1); slot=next.injected_indices; v.injected_next=numel(slot);
        assert(v.injected_next==v.generated_for_next && next.normal_sample_count==8-numel(slot));
        if ~isempty(slot)
            assert(isequal(next.upper_after_injection(slot,:),m.points));
            v.winner_real_UF=next.upper_objective_after_true_evaluation(slot);
            if next.mean_update_applied, v.parent_selected_next=ismember(slot,next.selected_parent_indices); end
        end
    end
    rows{t}=v;
end
G=struct2table(vertcat(rows{:}));
ue=abs(ins.UF-BI.u_fopt); le=abs(ins.LF-BI.l_fopt); used=G.injected_next==1;
run=struct('SMD',smd,'run_no',r,'seed',seed,'variant',name,'upper_error',ue,'lower_error',le, ...
    'UFE',ins.UFEs,'LFE',ins.LFEs,'seconds',seconds,'success',ue<BI.u_ftol && le<BI.l_ftol, ...
    'injected',nnz(used),'surrogate_evaluations',sum(G.surrogate_evals),'search_seconds',sum(G.search_seconds), ...
    'mean_starts',mean(G.starts(G.source_generation>=10 & G.reached_next_generation)), ...
    'parent_rate',mean(G.parent_selected_next,'omitnan'),'historical_winner_rate',NaN);
if name=="HM1" && any(used), run.historical_winner_rate=mean(G.winner_age(used)>0); end
end
function restore(saved,u,l)
global ulFunctionEvaluations llFunctionEvaluations
rng(saved); ulFunctionEvaluations=u; llFunctionEvaluations=l;
end
