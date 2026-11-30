function analysis=summariseKrigingTaylor(D,out)
%SUMMARISEKRIGINGTAYLOR Run-first, paired inference; failures stay denominators.
keys=unique(D(:,{'SMD','run_no','seed'}),'rows'); ids=unique(D.model,'stable');
runs=struct([]); stages=struct([]); pairs=struct([]); failures=struct([]);
comparisons=cell(0,3);
for ref=["QP-Original","QP-Local","RBF-S1","GPR-S1"]
    for id=["K1","K2","K3"], comparisons(end+1,:)={ref,id,ref}; end %#ok<AGROW>
end
comparisons=[comparisons;{"K1","K2","references"};{"K1","K3","references"};{"K2","K3","references"}];
for i=1:height(keys)
    run=D(D.SMD==keys.SMD(i)&D.run_no==keys.run_no(i),:); Q=run(run.model=="QP-Local",:);
    for id=ids'
        S=run(run.model==id,:); assert(isequal(S.generation,Q.generation));
        runs=append(runs,one(S,Q,0));
        for stage=1:3
            index=S.stage==stage;
            if any(index), stages=append(stages,one(S(index,:),Q(index,:),stage)); end
        end
        if startsWith(id,"K")
            for reason=unique(S.failure_reason)'
                row=struct('SMD',S.SMD(1),'run_no',S.run_no(1),'model',id,'reason',reason, ...
                    'count',sum(S.failure_reason==reason),'rate',mean(S.failure_reason==reason));
                failures=append(failures,row);
            end
        end
    end
    for j=1:size(comparisons,1)
        A=run(run.model==comparisons{j,1},:); B=run(run.model==comparisons{j,2},:);
        valid=A.evaluation_valid&B.evaluation_valid; reliable=valid&A.lower_precision_passed&B.lower_precision_passed;
        delta=B.true_UF(valid)-A.true_UF(valid); rd=B.true_UF(reliable)-A.true_UF(reliable);
        row=struct('SMD',A.SMD(1),'run_no',A.run_no(1),'reference',A.model(1),'variant',B.model(1), ...
            'family',string(comparisons{j,3}),'opportunities',height(A),'both_valid',sum(valid), ...
            'wins',sum(delta>0),'ties',sum(delta==0),'losses',sum(delta<0), ...
            'conditional_win_rate',ratio(sum(delta>0),sum(valid)),'overall_win_rate',sum(delta>0)/height(A), ...
            'median_UF_delta',med(delta),'overall_best_win_rate_delta',mean(B.evaluation_valid&B.better_than_normal_best)-mean(A.evaluation_valid&A.better_than_normal_best), ...
            'overall_parent_rate_delta',mean(B.evaluation_valid&B.potential_parent)-mean(A.evaluation_valid&A.potential_parent), ...
            'reliable_states',sum(reliable),'reliable_median_UF_delta',med(rd), ...
            'reliable_conditional_win_rate',ratio(sum(rd>0),sum(reliable)));
        pairs=append(pairs,row);
    end
end
runSummary=struct2table(runs); stageRun=struct2table(stages); pairRun=struct2table(pairs);
summary=aggregate(runSummary,{'SMD','model'}); stageSummary=aggregate(stageRun,{'SMD','model','stage'});
overallNames={'model','valid_prediction_rate','overall_best_win_rate','conditional_best_win_rate', ...
    'overall_median_win_rate','conditional_median_win_rate','overall_parent_rate','conditional_parent_rate', ...
    'hessian_PD_all_rate','hessian_PD_reference_inside_rate','reference_inside_rate', ...
    'overall_win_vs_QP_Local','conditional_win_vs_QP_Local','lower_precision_rate', ...
    'mean_fit_seconds','mean_point_seconds','mean_total_prediction_seconds','mean_rank'};
overall=aggregate(runSummary(:,overallNames),{'model'});
groups=unique(pairRun(:,{'SMD','reference','variant','family'}),'rows'); rows=struct([]);
for i=1:height(groups)
    S=pairRun(pairRun.SMD==groups.SMD(i)&pairRun.reference==groups.reference(i)&pairRun.variant==groups.variant(i),:);
    row=table2struct(groups(i,:)); row.independent_runs=height(S); row.paired_runs=sum(isfinite(S.median_UF_delta));
    row.both_valid=sum(S.both_valid); row.wins=sum(S.wins); row.ties=sum(S.ties); row.losses=sum(S.losses);
    row.mean_run_conditional_win_rate=avg(S.conditional_win_rate); row.mean_run_overall_win_rate=avg(S.overall_win_rate);
    row.median_run_UF_delta=med(S.median_UF_delta); row.p_raw=pairedP(S.median_UF_delta);
    row.overall_best_win_rate_delta=avg(S.overall_best_win_rate_delta); row.best_rate_p_raw=pairedP(S.overall_best_win_rate_delta);
    row.overall_parent_rate_delta=avg(S.overall_parent_rate_delta); row.parent_rate_p_raw=pairedP(S.overall_parent_rate_delta);
    row.reliable_states=sum(S.reliable_states); row.reliable_runs=sum(isfinite(S.reliable_median_UF_delta));
    row.reliable_median_UF_delta=med(S.reliable_median_UF_delta); row.reliable_p_raw=pairedP(S.reliable_median_UF_delta);
    row.mean_run_reliable_win_rate=avg(S.reliable_conditional_win_rate); rows=append(rows,row);
end
pairwise=struct2table(rows);
for name={'p_raw','best_rate_p_raw','parent_rate_p_raw','reliable_p_raw'}
    pairwise.([name{1} '_holm'])=NaN(height(pairwise),1);
    for smd=unique(pairwise.SMD)'
        for family=unique(pairwise.family)'
            ix=pairwise.SMD==smd&pairwise.family==family;
            pairwise.([name{1} '_holm'])(ix)=holm(pairwise.(name{1})(ix));
        end
    end
end
% Include zero counts for absent reasons before averaging across runs.
F=struct2table(failures); reasons=unique(F.reason); complete=struct([]);
for i=1:height(keys)
    for id=["K1","K2","K3"]
        for reason=reasons'
            x=F(F.SMD==keys.SMD(i)&F.run_no==keys.run_no(i)&F.model==id&F.reason==reason,:);
            count=0; rate=0; if ~isempty(x), count=x.count; rate=x.rate; end
            complete=append(complete,struct('SMD',keys.SMD(i),'run_no',keys.run_no(i),'model',id,'reason',reason,'count',count,'rate',rate));
        end
    end
end
failureRun=struct2table(complete); failureSummary=aggregate(failureRun,{'SMD','model','reason'});
analysis=struct('run_summary',runSummary,'summary',summary,'overall_summary',overall, ...
    'stage_run_summary',stageRun,'stage_summary',stageSummary,'pairwise_run',pairRun, ...
    'pairwise',pairwise,'failure_run',failureRun,'failure_summary',failureSummary);
for name=fieldnames(analysis)'
    T=analysis.(name{1}); writetable(T,fullfile(out,['kriging_taylor_' name{1} '.csv']));
end
end
function row=one(S,Q,stage)
n=height(S); valid=S.evaluation_valid&S.prediction_valid; count=sum(valid); paired=valid&Q.evaluation_valid;
row=struct('SMD',S.SMD(1),'run_no',S.run_no(1),'seed',S.seed(1),'model',S.model(1),'stage',stage, ...
    'opportunities',n,'valid_predictions',sum(S.prediction_valid),'valid_prediction_rate',mean(S.prediction_valid), ...
    'overall_best_win_rate',sum(valid&S.better_than_normal_best)/n,'conditional_best_win_rate',ratio(sum(valid&S.better_than_normal_best),count), ...
    'overall_median_win_rate',sum(valid&S.better_than_normal_median)/n,'conditional_median_win_rate',ratio(sum(valid&S.better_than_normal_median),count), ...
    'overall_parent_rate',sum(valid&S.potential_parent)/n,'conditional_parent_rate',ratio(sum(valid&S.potential_parent),count), ...
    'lower_precision_rate',ratio(sum(valid&S.lower_precision_passed),count),'mean_rank',avg(S.rank(valid)), ...
    'overall_win_vs_QP_Local',sum(paired&S.true_UF>Q.true_UF)/n,'conditional_win_vs_QP_Local',ratio(sum(paired&S.true_UF>Q.true_UF),sum(paired)), ...
    'mean_fit_seconds',mean(S.fit_seconds),'mean_point_seconds',mean(S.search_seconds),'mean_total_prediction_seconds',mean(S.total_prediction_seconds), ...
    'reference_inside_rate',NaN,'hessian_PD_all_rate',NaN,'hessian_PD_reference_inside_rate',NaN, ...
    'median_hessian_condition',med(S.hessian_condition),'mean_derivative_seconds',avg(S.derivative_seconds), ...
    'mean_solve_seconds',avg(S.linear_solve_seconds),'near_duplicate_rate',NaN, ...
    'new_UFE',sum(S.extra_UFE),'new_LFE',sum(S.extra_LFE));
if startsWith(row.model,'K')
    row.reference_inside_rate=mean(S.reference_inside_region); row.hessian_PD_all_rate=mean(S.hessian_positive_definite);
    row.hessian_PD_reference_inside_rate=ratio(sum(S.hessian_positive_definite),sum(S.reference_inside_region&S.fit_success));
    row.near_duplicate_rate=ratio(sum(valid&S.duplicate_training_near),count);
end
end
function result=aggregate(T,keys)
groups=unique(T(:,keys),'rows'); names=setdiff(T.Properties.VariableNames,[keys,{'SMD','run_no','seed','stage','model','reason'}],'stable'); rows=struct([]);
for i=1:height(groups)
    ix=true(height(T),1);
    for key=keys, ix=ix&string(T.(key{1}))==string(groups.(key{1})(i)); end
    row=table2struct(groups(i,:)); row.independent_runs=sum(ix);
    for name=names
        x=T.(name{1})(ix); row.([name{1} '_mean'])=avg(x); row.([name{1} '_median'])=med(x);
        x=x(isfinite(x)); value=NaN; if numel(x)>1, value=std(x); end
        row.([name{1} '_std'])=value;
    end
    rows=append(rows,row);
end
result=struct2table(rows);
end
function p=pairedP(x)
x=x(isfinite(x)); p=NaN;
if numel(x)>=3, if all(x==0), p=1; else, p=signrank(x,0,'method','exact'); end; end
end
function y=holm(x)
y=NaN(size(x)); valid=find(isfinite(x)); [v,order]=sort(x(valid)); previous=0;
for i=1:numel(v), previous=max(previous,min(1,(numel(v)-i+1)*v(i))); y(valid(order(i)))=previous; end
end
function x=avg(x)
x=x(isfinite(x)); if isempty(x), x=NaN; else, x=mean(x); end
end
function x=med(x)
x=x(isfinite(x)); if isempty(x), x=NaN; else, x=median(x); end
end
function x=ratio(a,b)
x=NaN; if b>0, x=a/b; end
end
function rows=append(rows,row)
if isempty(rows), rows=row; else, rows(end+1,1)=row; end
end
