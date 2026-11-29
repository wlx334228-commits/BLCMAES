function experiment=runSMDSequentialQuadraticInjection(outputRoot,numberOfRuns,problemNumbers)
%RUNSMDSEQUENTIALQUADRATICINJECTION Full P1 versus P1+P2 optimization runs.
% P1: 7 normal + original quadratic prediction.
% P1P2: 6 normal + P1 + a quadratic refitted around P1, no auxiliaries.
% Defaults: (2+3), SMD1--8, 20 paired seeds, original stopping rules.
%   runSMDSequentialQuadraticInjection
%   runSMDSequentialQuadraticInjection([],1,[1 3])
root=fileparts(mfilename('fullpath')); addpath(root,fullfile(root,'BLEA_D'));
if nargin<2||isempty(numberOfRuns), numberOfRuns=20; end
if nargin<3||isempty(problemNumbers), problemNumbers=1:8; end
validateattributes(numberOfRuns,{'numeric'},{'scalar','integer','positive'});
validateattributes(problemNumbers,{'numeric'},{'vector','integer','>=',1,'<=',8});
assert(numel(unique(problemNumbers))==numel(problemNumbers));
if nargin<1||isempty(outputRoot)
    label=sprintf('SMD%s_%druns',strjoin(string(problemNumbers),'_'),numberOfRuns);
    outputRoot=fullfile(root,'results_sequential_quadratic_injection_2D',label);
end
if ~isfolder(outputRoot), mkdir(outputRoot); end
config=struct('version',1,'DU',2,'DL',3,'populationSize',8,'numberOfRuns',numberOfRuns, ...
    'problems',problemNumbers(:)','variants',{{'P1','P1P2'}},'sampleCount',40, ...
    'startGeneration',10,'historyGenerations',10,'UmaxFEs',2500, ...
    'UmaxImprFEs',350,'LmaxFEs',250,'LmaxImprFEs',25, ...
    'seedRule','seed=(SMD-1)*numberOfRuns+run_no', ...
    'P2failure','keep P1 and restore the second normal slot', ...
    'coincidentPolicy','retain both valid predictions; log distance<=1e-8');
configFile=fullfile(outputRoot,'p1_p2_config.mat');
if isfile(configFile)
    old=load(configFile,'config'); assert(isequaln(old.config,config), ...
        'Output settings differ. Choose a new output directory.');
else, save(configFile,'config'); end
snapshot(root,outputRoot);
global ulFunctionEvaluations llFunctionEvaluations;
savedU=ulFunctionEvaluations; savedL=llFunctionEvaluations; savedRng=rng;
cleanup=onCleanup(@() restore(savedU,savedL,savedRng)); %#ok<NASGU>
runs=table(); generations=table(); candidates=table();
for smd=problemNumbers(:)'
    for runNo=1:numberOfRuns
        seed=(smd-1)*numberOfRuns+runNo;
        for id=string(config.variants)
            relative=sprintf('SMD%d/run%03d.mat',smd,runNo);
            leaf=fullfile(outputRoot,char(id),sprintf('SMD%d',smd));
            if ~isfolder(leaf), mkdir(leaf); end
            file=fullfile(outputRoot,char(id),strrep(relative,'/',filesep));
            if isfile(file)
                saved=load(file,'ins','BI','run','metadata');
                assert(saved.metadata.seed==seed&&strcmp(saved.metadata.variant,id));
                [row,G,C]=collectSequentialQuadraticMetrics(saved.ins,saved.BI, ...
                    smd,runNo,seed,id,saved.run.runtime_seconds);
                run=row; generationTable=G; candidateTable=C; %#ok<NASGU>
                save(file,'run','generationTable','candidateTable','-append');
                fprintf('Skip completed SMD%d %s run%d.\n',smd,id,runNo);
            else
                BI=getBLOPinfo('SMD',smd,5);
                BI.UmaxFEs=config.UmaxFEs; BI.UmaxImprFEs=config.UmaxImprFEs;
                BI.LmaxFEs=config.LmaxFEs; BI.LmaxImprFEs=config.LmaxImprFEs;
                BI.enablePredictionCorrection=false; BI.predictionCorrection=struct('logEnabled',false);
                BI.enableIndividualPredictionCorrection=false;
                BI.individualPredictionCorrection=struct('mode','A0','logEnabled',false);
                K=1; policy='direct_plus_auxiliary';
                if id=="P1P2", K=2; policy='sequential_quadratic'; end
                BI.predictionInjection=struct('mode',sprintf('K%d',K), ...
                    'predictionInjectCount',K,'candidatePolicy',policy, ...
                    'predictionModelType','quadratic','sampleCount',40, ...
                    'startGeneration',10,'historyGenerations',10,'useAllHistory',false, ...
                    'logEnabled',true,'consistencyCheckEnabled',true,'randomSeed',seed);
                rng(seed,'twister'); rngBefore=rng; clock=tic;
                ins=BLCMAES(BI); runtime=toc(clock); rngAfter=rng;
                injectionLog=ins.predictionInjectionLog;
                [row,G,C]=collectSequentialQuadraticMetrics(ins,BI,smd,runNo,seed,id,runtime);
                metadata=struct('variant',char(id),'seed',seed,'run_no',runNo, ...
                    'config',config,'rngBefore',rngBefore,'rngAfter',rngAfter);
                run=row; generationTable=G; candidateTable=C; %#ok<NASGU>
                temporary=[file '.tmp.mat'];
                save(temporary,'ins','injectionLog','BI','metadata','run','generationTable','candidateTable','-v7');
                movefile(temporary,file);
                fprintf('SMD%d %s run%d: Uerr=%.6g Lerr=%.6g UFE=%d LFE=%d P2=%d.\n', ...
                    smd,id,runNo,row.upper_error,row.lower_error,row.UFE,row.LFE_total,row.P2_injected);
            end
            row.mat_file=string(relative); row.result_directory=id;
            runs=[runs;row]; generations=[generations;G]; candidates=[candidates;C]; %#ok<AGROW>
            % Every completed run is durable even if a later run is interrupted.
            writetable(runs,fullfile(outputRoot,'p1_p2_runs.csv'));
        end
    end
end
specifications=struct('id',{'P1','P1P2'},'reportedEta',{NaN,NaN}, ...
    'normalCount',{7,6},'directCount',{1,2},'auxiliaryCount',{0,0});
comparisons={'P1P2_vs_P1','P1','P1P2'};
[summary,pairedTests]=summariseFixedAuxiliaryScaleComparison( ...
    runs,specifications,problemNumbers,comparisons,'holm');
pairedTests.all_paired_runs_successful=false(height(pairedTests),1);
for smd=problemNumbers(:)'
    sub=runs(runs.SMD==smd,:);
    % Terminal FE savings alone do not establish acceleration for failures.
    allSuccessful=all(sub.upper_success&sub.lower_success);
    index=pairedTests.SMD==smd;
    pairedTests.UFE_advantage(index)=pairedTests.UFE_advantage(index)&allSuccessful;
    pairedTests.LFE_advantage(index)=pairedTests.LFE_advantage(index)&allSuccessful;
    pairedTests.all_paired_runs_successful(index)=allSuccessful;
end
writetable(summary,fullfile(outputRoot,'p1_p2_summary.csv'));
writetable(pairedTests,fullfile(outputRoot,'p1_p2_paired_wilcoxon.csv'));
writetable(generations,fullfile(outputRoot,'p1_p2_generation_details.csv'));
writetable(candidates,fullfile(outputRoot,'p1_p2_candidate_details.csv'));
[matchedRuns,matchedSummary]=commonBudget(outputRoot,runs,problemNumbers);
experiment=struct('config',config,'outputRoot',outputRoot,'runs',runs,'summary',summary, ...
    'pairedTests',pairedTests,'generations',generations,'candidates',candidates, ...
    'matchedBudgetRuns',matchedRuns,'matchedBudgetSummary',matchedSummary);
save(fullfile(outputRoot,'p1_p2_results.mat'),'experiment','-v7.3');
disp(summary(:,{'SMD','variant','upper_error_median','lower_error_median', ...
    'upper_successes','lower_successes','UFE_median','LFE_median'}));
fprintf('Full P1/P1P2 optimization results: %s\n',outputRoot);
end

function [runs,summary]=commonBudget(root,allRuns,problems)
rows=cell(0,7); aggregate=cell(0,7);
for smd=problems(:)'
    A=sortrows(allRuns(allRuns.SMD==smd&allRuns.variant=="P1",:),'run_no');
    B=sortrows(allRuns(allRuns.SMD==smd&allRuns.variant=="P1P2",:),'run_no');
    assert(isequal(A.seed,B.seed)&&isequal(A.run_no,B.run_no));
    values=zeros(height(A),2);
    for i=1:height(A)
        budget=min(A.UFE(i),B.UFE(i));
        values(i,:)=[errorAt(root,A(i,:),budget),errorAt(root,B(i,:),budget)];
        rows(end+1,:)={smd,A.run_no(i),A.seed(i),budget,values(i,1),values(i,2), ...
            values(i,2)-values(i,1)}; %#ok<AGROW>
    end
    test=pairedWilcoxonSignedRank(values(:,2),values(:,1));
    aggregate(end+1,:)={smd,height(A),median(values(:,1)),median(values(:,2)), ...
        test.p,test.method,mean(values(:,2)<values(:,1))}; %#ok<AGROW>
end
runs=cell2table(rows,'VariableNames',{'SMD','run_no','seed','common_UFE', ...
    'P1_upper_error','P1P2_upper_error','error_delta'});
summary=cell2table(aggregate,'VariableNames',{'SMD','paired_runs', ...
    'P1_upper_error_median','P1P2_upper_error_median','p_raw','method','P1P2_better_rate'});
writetable(runs,fullfile(root,'p1_p2_matched_budget_runs.csv'));
writetable(summary,fullfile(root,'p1_p2_matched_budget_summary.csv'));
end

function value=errorAt(root,row,budget)
file=fullfile(root,char(row.result_directory),strrep(char(row.mat_file),'/',filesep));
s=load(file,'injectionLog','BI'); bestError=Inf;
for k=1:numel(s.injectionLog)
    e=s.injectionLog(k);
    eligible=e.candidate_upper_evaluation_UFE<=budget;
    values=e.upper_objective_after_true_evaluation(eligible);
    if e.population_refinement_upper_evaluated&&e.population_refinement_UFE<=budget
        values(end+1)=e.population_refinement_UF; %#ok<AGROW>
    end
    if e.external_refinement_upper_evaluated&&e.external_refinement_UFE<=budget
        values(end+1)=e.external_refinement_UF; %#ok<AGROW>
    end
    values=values(isfinite(values));
    if ~isempty(values), bestError=min(bestError,min(abs(values-s.BI.u_fopt))); end
end
assert(isfinite(bestError)); value=bestError;
end

function snapshot(root,out)
files={'BLCMAES.m','predictionInjectionOptions.m','initializePredictionInjectionState.m', ...
    'applyPredictionInjection.m','applySequentialQuadraticInjection.m','fitLocalUpperQuadratic.m', ...
    'fitLocalUpperPredictionModel.m','recordPredictionInjectionTrueEvaluation.m', ...
    'recordPredictionInjectionEvaluationInput.m','finalizePredictionInjection.m', ...
    'appendPredictionInjectionLog.m','runSMDSequentialQuadraticInjection.m', ...
    'collectSequentialQuadraticMetrics.m','testSequentialQuadraticInjection.m', ...
    'summariseFixedAuxiliaryScaleComparison.m','pairedWilcoxonSignedRank.m', ...
    'BLEA_D/getBLOPinfo.m','BLEA_D/ulTestProblem.m','BLEA_D/llTestProblem.m'};
for i=1:numel(files)
    source=fullfile(root,files{i}); target=fullfile(out,'source_snapshot',files{i});
    if ~isfolder(fileparts(target)), mkdir(fileparts(target)); end
    if isfile(target)
        assert(strcmp(fileread(source),fileread(target)), ...
            'Code differs from the saved experiment. Choose a new output directory.');
    else, copyfile(source,target); end
end
end
function restore(U,L,state)
global ulFunctionEvaluations llFunctionEvaluations;
ulFunctionEvaluations=U; llFunctionEvaluations=L; rng(state);
end
