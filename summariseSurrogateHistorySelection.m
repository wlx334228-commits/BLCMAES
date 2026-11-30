function analysis=summariseSurrogateHistorySelection(D,samples,out)
%SUMMARISESURROGATEHISTORYSELECTION Independent-run inference, not generations.
keys=unique(D(:,{'SMD','run_no','seed'}),'rows'); ids=unique(D.model,'stable');
runRows=struct([]); stageRows=struct([]); pairRows=struct([]); relationRows=struct([]);
comparisons=cell(0,3);
for family=["RBF","GPR"]
    for strategy=2:4
        comparisons(end+1,:)={family+"-S1",family+"-S"+strategy,"selection_"+family}; %#ok<AGROW>
    end
end
for strategy=1:4
    comparisons(end+1,:)={"RBF-S"+strategy,"GPR-S"+strategy,"cross_models"}; %#ok<AGROW>
end
for q=["QP-Original","QP-Local"]
    for id=ids'
        if ~startsWith(id,"QP"), comparisons(end+1,:)={q,id,q}; end %#ok<AGROW>
    end
end
for k=1:height(keys)
    run=D(D.SMD==keys.SMD(k)&D.run_no==keys.run_no(k),:);
    O=run(run.model=="QP-Original",:); Q=run(run.model=="QP-Local",:);
    for id=ids'
        S=run(run.model==id,:); assert(isequal(S.generation,Q.generation));
        runRows=append(runRows,oneRun(S,Q,O,0));
        for stage=1:3
            sel=S.stage==stage;
            if any(sel), stageRows=append(stageRows,oneRun(S(sel,:),Q(sel,:),O(sel,:),stage)); end
        end
    end
    for j=1:size(comparisons,1)
        A=run(run.model==comparisons{j,1},:); B=run(run.model==comparisons{j,2},:);
        valid=A.prediction_valid&A.evaluation_valid&B.prediction_valid&B.evaluation_valid;
        delta=B.true_UF(valid)-A.true_UF(valid);
        tolerance=1e-12*max(1,max(abs([A.true_UF(valid),B.true_UF(valid)]),[],2));
        reliable=valid&A.lower_precision_passed&B.lower_precision_passed;
        row=struct('SMD',A.SMD(1),'run_no',A.run_no(1),'seed',A.seed(1), ...
            'reference',A.model(1),'variant',B.model(1),'family',string(comparisons{j,3}), ...
            'opportunities',height(A),'both_valid',sum(valid),'variant_wins',sum(delta>tolerance), ...
            'ties',sum(abs(delta)<=tolerance),'reference_wins',sum(delta< -tolerance), ...
            'conditional_win_rate',ratio(sum(delta>tolerance),sum(valid)), ...
            'overall_win_rate',sum(delta>tolerance)/height(A),'median_UF_delta',med(delta), ...
            'overall_best_win_rate_delta',mean(B.better_than_normal_best&B.evaluation_valid)-mean(A.better_than_normal_best&A.evaluation_valid), ...
            'overall_parent_rate_delta',mean(B.potential_parent&B.evaluation_valid)-mean(A.potential_parent&A.evaluation_valid), ...
            'reliable_states',sum(reliable),'reliable_median_UF_delta',med(B.true_UF(reliable)-A.true_UF(reliable)), ...
            'reliable_variant_wins',sum(B.true_UF(reliable)>A.true_UF(reliable)), ...
            'reliable_reference_wins',sum(B.true_UF(reliable)<A.true_UF(reliable)), ...
            'reliable_ties',sum(B.true_UF(reliable)==A.true_UF(reliable)), ...
            'reliable_conditional_win_rate',ratio(sum(B.true_UF(reliable)>A.true_UF(reliable)),sum(reliable)));
        pairRows=append(pairRows,row);
        if startsWith(row.family,'selection_')
            for stage=0:3
                use=valid; if stage>0, use=use&A.stage==stage; end
                coverage=B.training_pairwise_distance_mean(use)-A.training_pairwise_distance_mean(use);
                gain=B.true_UF(use)-A.true_UF(use);
                r=struct('SMD',A.SMD(1),'run_no',A.run_no(1),'seed',A.seed(1), ...
                    'variant',B.model(1),'stage',stage,'paired_states',sum(use), ...
                    'median_coverage_change',med(coverage),'median_UF_gain',med(gain), ...
                    'coverage_gain_Spearman',spearman(coverage,gain));
                relationRows=append(relationRows,r);
            end
        end
    end
end
runSummary=struct2table(runRows); stageRun=struct2table(stageRows); pairRun=struct2table(pairRows);
summary=aggregate(runSummary,{'SMD','model'}); stageSummary=aggregate(stageRun,{'SMD','model','stage'});
overallNames={'model','valid_prediction_rate','overall_best_win_rate','conditional_best_win_rate', ...
    'overall_median_win_rate','overall_parent_rate','conditional_parent_rate','mean_rank', ...
    'mean_selection_seconds','mean_fit_seconds','mean_search_seconds','mean_total_prediction_seconds', ...
    'validation_normalized_RMSE','validation_Spearman','validation_quality_Spearman','lower_precision_rate'};
overall=aggregate(runSummary(:,overallNames),{'model'});
pairKeys=unique(pairRun(:,{'SMD','reference','variant','family'}),'rows'); rows=struct([]);
for k=1:height(pairKeys)
    s=pairRun(pairRun.SMD==pairKeys.SMD(k)&pairRun.reference==pairKeys.reference(k)&pairRun.variant==pairKeys.variant(k),:);
    row=table2struct(pairKeys(k,:)); row.independent_runs=height(s);
    row.paired_runs=sum(isfinite(s.median_UF_delta)); row.both_valid=sum(s.both_valid);
    row.variant_wins=sum(s.variant_wins); row.ties=sum(s.ties); row.reference_wins=sum(s.reference_wins);
    row.mean_run_conditional_win_rate=avg(s.conditional_win_rate);
    row.median_run_UF_delta=med(s.median_UF_delta); row.p_raw=pairedP(s.median_UF_delta);
    row.overall_best_win_rate_delta=avg(s.overall_best_win_rate_delta);
    row.best_win_rate_p_raw=pairedP(s.overall_best_win_rate_delta);
    row.reliable_states=sum(s.reliable_states); row.reliable_runs=sum(isfinite(s.reliable_median_UF_delta));
    row.reliable_median_UF_delta=med(s.reliable_median_UF_delta);
    row.reliable_p_raw=pairedP(s.reliable_median_UF_delta);
    row.reliable_variant_wins=sum(s.reliable_variant_wins);
    row.reliable_reference_wins=sum(s.reliable_reference_wins);
    row.reliable_ties=sum(s.reliable_ties);
    row.mean_run_reliable_win_rate=avg(s.reliable_conditional_win_rate); rows=append(rows,row);
end
pairwise=struct2table(rows);
for name={'p_raw','best_win_rate_p_raw','reliable_p_raw'}
    pairwise.([name{1} '_holm'])=NaN(height(pairwise),1);
    for smd=unique(pairwise.SMD)'
        for family=unique(pairwise.family)'
            index=pairwise.SMD==smd&pairwise.family==family;
            pairwise.([name{1} '_holm'])(index)=holm(pairwise.(name{1})(index));
        end
    end
end
sampleRows=struct([]);
for k=1:height(keys)
    for strategy=["S1","S2","S3","S4"]
        s=samples(samples.SMD==keys.SMD(k)&samples.run_no==keys.run_no(k)&string(samples.strategy)==strategy,:);
        row=struct('SMD',keys.SMD(k),'run_no',keys.run_no(k),'strategy',strategy, ...
            'distance_mean',avg(s.distance_mean),'distance_max',avg(s.distance_max), ...
            'pairwise_distance_mean',avg(s.pairwise_distance_mean), ...
            'nearest_neighbor_distance_mean',avg(s.nearest_neighbor_distance_mean), ...
            'selection_seconds',avg(s.selection_seconds),'UF_variance',avg(s.UF_variance));
        sampleRows=append(sampleRows,row);
    end
end
sampleRun=struct2table(sampleRows); relations=struct2table(relationRows);
analysis=struct('run_summary',runSummary,'summary',summary,'overall_summary',overall, ...
    'stage_run_summary',stageRun,'stage_summary',stageSummary,'pairwise_run',pairRun, ...
    'pairwise',pairwise,'sample_run_summary',sampleRun,'coverage_quality_relations',relations);
for name=fieldnames(analysis)'
    T=analysis.(name{1}); writetable(T,fullfile(out,['history_selection_' name{1} '.csv']));
    save(fullfile(out,['history_selection_' name{1} '.mat']),'T');
end
end

function row=oneRun(S,Q,O,stage)
n=height(S); valid=S.prediction_valid&S.evaluation_valid; v=sum(valid);
row=struct('SMD',S.SMD(1),'run_no',S.run_no(1),'seed',S.seed(1),'model',S.model(1),'stage',stage, ...
    'opportunities',n,'valid_predictions',sum(S.prediction_valid),'valid_evaluations',v, ...
    'valid_prediction_rate',sum(S.prediction_valid)/n, ...
    'overall_best_win_rate',sum(valid&S.better_than_normal_best)/n, ...
    'conditional_best_win_rate',ratio(sum(valid&S.better_than_normal_best),v), ...
    'overall_median_win_rate',sum(valid&S.better_than_normal_median)/n, ...
    'conditional_median_win_rate',ratio(sum(valid&S.better_than_normal_median),v), ...
    'overall_parent_rate',sum(valid&S.potential_parent)/n, ...
    'conditional_parent_rate',ratio(sum(valid&S.potential_parent),v), ...
    'mean_rank',avg(S.rank(valid)),'median_true_UF',med(S.true_UF(valid)), ...
    'lower_precision_rate',ratio(sum(valid&S.lower_precision_passed),v), ...
    'mean_selection_seconds',mean(S.selection_seconds),'mean_fit_seconds',mean(S.fit_seconds), ...
    'mean_search_seconds',mean(S.search_seconds),'mean_total_prediction_seconds',mean(S.total_prediction_seconds), ...
    'mean_new_fit_seconds',mean(S.new_fit_seconds),'mean_new_search_seconds',mean(S.new_search_seconds), ...
    'timing_reused_fraction',mean(S.prior_result_reused), ...
    'new_UFE',sum(S.extra_UFE),'new_LFE',sum(S.extra_LFE), ...
    'training_pairwise_distance_mean',avg(S.training_pairwise_distance_mean), ...
    'training_distance_max',avg(S.training_distance_max), ...
    'validation_RMSE',avg(S.validation_RMSE),'validation_normalized_RMSE',avg(S.validation_normalized_RMSE), ...
    'validation_Spearman',avg(S.validation_Spearman),'validation_quality_RMSE',avg(S.validation_quality_RMSE), ...
    'validation_quality_Spearman',avg(S.validation_quality_Spearman));
for ref={'QP_original','QP_local'}
    R=O; if strcmp(ref{1},'QP_local'), R=Q; end
    paired=valid&R.prediction_valid&R.evaluation_valid;
    better=paired&S.true_UF>R.true_UF;
    missing=~R.prediction_valid;
    row.([ref{1} '_paired_count'])=sum(paired);
    row.(['conditional_win_vs_' ref{1}])=ratio(sum(better),sum(paired));
    row.(['overall_win_vs_' ref{1}])=sum(better)/n;
    row.([ref{1} '_invalid_count'])=sum(missing);
    row.(['valid_rate_when_' ref{1} '_invalid'])=ratio(sum(missing&valid),sum(missing));
    row.(['best_win_rate_when_' ref{1} '_invalid'])=ratio(sum(missing&valid&S.better_than_normal_best),sum(missing));
end
end
function result=aggregate(T,keys)
groups=unique(T(:,keys),'rows'); names=setdiff(T.Properties.VariableNames, ...
    {'SMD','run_no','seed','stage','model'},'stable'); rows=struct([]);
for k=1:height(groups)
    index=true(height(T),1);
    for key=keys
        if isnumeric(T.(key{1})), index=index&T.(key{1})==groups.(key{1})(k);
        else, index=index&string(T.(key{1}))==string(groups.(key{1})(k)); end
    end
    s=T(index,:); row=table2struct(groups(k,:)); row.independent_runs=height(s);
    for name=names
        values=s.(name{1}); row.([name{1} '_mean'])=avg(values); row.([name{1} '_median'])=med(values);
        finite=values(isfinite(values)); spread=NaN; if numel(finite)>1, spread=std(finite); end
        row.([name{1} '_std'])=spread;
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
y=NaN(size(x)); valid=find(isfinite(x)); [values,order]=sort(x(valid)); previous=0;
for i=1:numel(values), previous=max(previous,min(1,(numel(values)-i+1)*values(i))); y(valid(order(i)))=previous; end
end
function y=avg(x)
x=x(isfinite(x)); y=NaN; if ~isempty(x), y=mean(x); end
end
function y=med(x)
x=x(isfinite(x)); y=NaN; if ~isempty(x), y=median(x); end
end
function y=ratio(a,b)
y=NaN; if b>0, y=a/b; end
end
function y=spearman(a,b)
y=NaN; if numel(a)>=3&&range(a)>0&&range(b)>0, y=corr(a,b,'Type','Spearman'); end
end
function rows=append(rows,row)
if isempty(rows), rows=row; else, rows(end+1,1)=row; end
end
