function results=summariseNonlinearInjectionExperiment(out)
% Read completed runs only. No objective or model fits in this analysis.
a=load(fullfile(out,'configuration.mat'),'cfg'); cfg=a.cfg;
n=numel(cfg.problems)*cfg.numberOfRuns*6;
runs=cell(n,1); gens=runs; candidates=runs; starts=runs; k=0;
for smd=cfg.problems
    for r=1:cfg.numberOfRuns
        for id=0:5
            file=fullfile(out,sprintf('SMD%d/A%d_run%03d.mat',smd,id,r));
            a=load(file,'ins','BI','meta'); k=k+1;
            assert(a.meta.id==id && a.meta.smd==smd && a.meta.run==r && a.meta.seed==20*(smd-1)+r);
            [runs{k},gens{k},candidates{k},starts{k}]=collectNonlinearInjectionRun(a.ins,a.BI,a.meta);
        end
    end
end
runs=vertcat(runs{:}); generations=vertcat(gens{:});
candidates=vertcat(candidates{~cellfun(@isempty,candidates)});
starts=vertcat(starts{~cellfun(@isempty,starts)});
metrics=["upper_error","lower_error","UFE","LFE","runtime_seconds"];
rows={}; overallRows={};
for smd=cfg.problems
    for v=cfg.variants
        t=runs(runs.SMD==smd & runs.variant==v,:); assert(height(t)==cfg.numberOfRuns);
        s=describe(t,metrics); s.SMD=smd; s.variant=v; rows{end+1}=s; %#ok<AGROW>
    end
end
summary=movevars(struct2table(vertcat(rows{:})),{'SMD','variant'},'Before',1);
for v=cfg.variants
    t=runs(runs.variant==v,:); s=describe(t,metrics); s.variant=v;
    overallRows{end+1}=s; %#ok<AGROW>
end
overall=movevars(struct2table(vertcat(overallRows{:})),'variant','Before',1);
tests=pairedTests(runs,cfg,metrics);
results=struct('configuration',cfg,'runs',runs,'problem_summary',summary,'overall_summary',overall, ...
    'paired_tests',tests,'generations',generations,'prediction_candidates',candidates,'gradient_starts',starts);
for field=["runs","problem_summary","overall_summary","paired_tests","generations","prediction_candidates","gradient_starts"]
    writetable(results.(field),fullfile(out,field+".csv"));
end
save(fullfile(out,'nonlinear_injection_results.mat'),'results','-v7.3');
plotNonlinearInjectionExperiment(results,out);
root=fileparts(mfilename('fullpath'));
for file=["collectNonlinearInjectionRun.m","summariseNonlinearInjectionExperiment.m", ...
        "plotNonlinearInjectionExperiment.m","README_nonlinear_injection.txt"]
    copyfile(fullfile(root,file),fullfile(out,'source_snapshot',file),'f');
end
fprintf('Saved %d complete independent runs, %d generations and %d injected predictions to %s\n', ...
    height(runs),height(generations),height(candidates),out);
end

function s=describe(t,metrics)
s=struct('runs',height(t),'upper_successes',nnz(t.upper_success),'lower_successes',nnz(t.lower_success), ...
    'joint_successes',nnz(t.joint_success));
for metric=[metrics,"fit_seconds","search_seconds","surrogate_evaluations"]
    x=t.(metric); s.(metric+"_median")=median(x); s.(metric+"_IQR")=iqr(x);
end
s.eligible_generations=sum(t.eligible_generations); s.fit_attempts=sum(t.fit_attempts);
s.fits=sum(t.fit_successes); s.valid_generated_generations=sum(t.valid_generated_generations);
s.generated_unique_endpoints=sum(t.generated_points); s.injected=sum(t.injected_points);
s.parent_selections=sum(t.selected_parents); s.generation_best_count=sum(t.best_count);
s.approximate_points=sum(t.approximate_points); s.boundary_stationary_points=sum(t.boundary_stationary_points);
for metric=["parent_rate","best_rate","coincidence_rate","inject0_rate","inject1_rate","inject2_rate","inject3_rate"]
    s.(metric+"_run_mean")=mean(t.(metric),'omitnan');
end
end

function T=pairedTests(runs,cfg,metrics)
pairs=[1 0;2 0;2 1;3 0;3 1;2 3;4 2;5 3;4 5]; rows={};
for smd=cfg.problems
    for metric=metrics
        p=ones(size(pairs,1),1); family=cell(size(p));
        for j=1:size(pairs,1)
            v="A"+pairs(j,1); ref="A"+pairs(j,2);
            a=sortrows(runs(runs.SMD==smd & runs.variant==v,:),'seed');
            b=sortrows(runs(runs.SMD==smd & runs.variant==ref,:),'seed');
            assert(isequal(a.seed,b.seed)&&height(a)==cfg.numberOfRuns);
            x=a.(metric); y=b.(metric); delta=x-y; assert(all(isfinite(delta)));
            if any(delta~=0), p(j)=signrank(x,y,'method','exact'); end
            family{j}=struct('SMD',smd,'variant',v,'reference',ref,'metric',metric, ...
                'pairs',height(a),'nonzero_pairs',nnz(delta),'median_paired_difference',median(delta), ...
                'variant_median',median(x),'reference_median',median(y),'smaller',nnz(delta<0), ...
                'tied',nnz(delta==0),'larger',nnz(delta>0),'variant_joint_successes',nnz(a.joint_success), ...
                'reference_joint_successes',nnz(b.joint_success),'p_raw',p(j),'p_holm',NaN);
        end
        [ps,ix]=sort(p); corrected=min(1,cummax(ps.*(numel(p):-1:1)'));
        for j=1:numel(ix), family{ix(j)}.p_holm=corrected(j); end
        rows=[rows;family]; %#ok<AGROW>
    end
end
T=struct2table(vertcat(rows{:}));
T.significant_lower=T.p_holm<.05 & T.median_paired_difference<0;
T.significant_higher=T.p_holm<.05 & T.median_paired_difference>0;
end
