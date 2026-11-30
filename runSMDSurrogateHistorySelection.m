function experiment=runSMDSurrogateHistorySelection(outputRoot,numberOfRuns,problemNumbers,sourceRoot)
%RUNSMDSURROGATEHISTORYSELECTION Replay S1--S4 on the original A0 states.
% Default: the same (2+3) SMD1--8, ten seeds and 3784 prediction states.
%   runSMDSurrogateHistorySelection
%   runSMDSurrogateHistorySelection([],1,1)
root=fileparts(mfilename('fullpath')); addpath(root,fullfile(root,'BLEA_D'));
if nargin<2||isempty(numberOfRuns), numberOfRuns=10; end
if nargin<3||isempty(problemNumbers), problemNumbers=1:8; end
if nargin<4||isempty(sourceRoot)
    sourceRoot=fullfile(root,'results_standalone_surrogate_quality', ...
        'DU2_DL3_local_ball_SMD1_2_3_4_5_6_7_8_10runs');
end
validateattributes(numberOfRuns,{'numeric'},{'scalar','integer','>=',1,'<=',10});
validateattributes(problemNumbers,{'numeric'},{'vector','integer','>=',1,'<=',8});
assert(numel(unique(problemNumbers))==numel(problemNumbers));
if nargin<1||isempty(outputRoot)
    outputRoot=fullfile(root,'results_surrogate_history_selection', ...
        sprintf('SMD%s_%druns',strjoin(string(problemNumbers),'_'),numberOfRuns));
end
if ~isfolder(outputRoot), mkdir(outputRoot); end
options=standaloneSurrogateQualityOptions(5);
assert(exist('fitrgp','file')==2&&exist('fmincon','file')==2);
config=struct('version',1,'options',options,'numberOfRuns',numberOfRuns, ...
    'problems',problemNumbers(:)','seedRule','seed=(SMD-1)*10+run_no; replay original ten-run schedule', ...
    'pool','nearest min(3K, available) within unchanged ten-generation eligibility', ...
    'normalization','input scale and F mean/std fixed to the original S1 state', ...
    'holdout','next original normal population; validation only after prediction');
file=fullfile(outputRoot,'history_selection_config.mat');
if isfile(file), s=load(file,'config'); assert(isequaln(s.config,config),'Choose a new output directory.');
else, save(file,'config'); end
snapshot(root,outputRoot);
global ulFunctionEvaluations llFunctionEvaluations;
U=ulFunctionEvaluations; L=llFunctionEvaluations; R=rng;
cleanup=onCleanup(@() restore(U,L,R)); %#ok<NASGU>
allDetails=table(); allSamples=table(); allOverlap=table(); audits=cell(0,13);
for smd=problemNumbers(:)'
    for runNo=1:numberOfRuns
        seed=(smd-1)*10+runNo;
        leaf=fullfile(outputRoot,sprintf('SMD%d',smd),sprintf('run%03d',runNo));
        if ~isfolder(leaf), mkdir(leaf); end
        [mainIns,BI,audit,newMainU,newMainL]=recoverMain(leaf,sourceRoot,smd,runNo,seed,options);
        events=mainIns.predictionModelQualityCapture.events;
        eligible=find(cellfun(@(e)e.generation>=10&&e.updateApplied,events));
        eligible=eligible(eligible<numel(events)); assert(~isempty(eligible));
        details=table(); samples=table(); overlap=table(); baseRecoveredU=0; baseRecoveredL=0;
        for j=1:numel(eligible)
            k=eligible(j); event=events{k}; next=events{k+1};
            stateFile=fullfile(leaf,sprintf('state_gen%04d.mat',event.generation));
            if isfile(stateFile)
                s=load(stateFile,'part','sampleTable','overlapTable','recoveryUFE','recoveryLFE');
                part=s.part; sampleTable=s.sampleTable; overlapTable=s.overlapTable;
                recoveryUFE=s.recoveryUFE; recoveryLFE=s.recoveryLFE;
            else
                [basePart,baseline,priorStudy]=recoverBaseline(leaf,sourceRoot,event,next,BI,options, ...
                    smd,runNo,seed,j,mainIns.UFEs,events{eligible(1)}.UFE);
                recoveryUFE=0; recoveryLFE=0;
                if ~priorStudy, recoveryUFE=sum(basePart.extra_UFE); recoveryLFE=sum(basePart.extra_LFE); end
                before=rng; beforeU=ulFunctionEvaluations; beforeL=llFunctionEvaluations;
                [part,stateResult,sampleTable,overlapTable]=evaluateSurrogateSelectionState( ...
                    event,next,basePart,baseline,BI,options,smd,runNo,seed,j, ...
                    mainIns.UFEs,events{eligible(1)}.UFE,priorStudy);
                assert(isequal(before,rng)&&isequaln(beforeU,ulFunctionEvaluations)&&isequaln(beforeL,llFunctionEvaluations));
                % Store each model once; keep every datum needed for replay.
                stateResult.newEvaluations=stateResult.newEvaluationResult.evaluations;
                stateResult=rmfield(stateResult,'newEvaluationResult');
                stateResult.baseline=rmfield(stateResult.baseline,{'models','modelShared'});
                temporary=[stateFile '.tmp.mat'];
                save(temporary,'part','stateResult','sampleTable','overlapTable','recoveryUFE','recoveryLFE','-v7');
                movefile(temporary,stateFile);
            end
            details=[details;part]; samples=[samples;sampleTable]; overlap=[overlap;overlapTable]; %#ok<AGROW>
            baseRecoveredU=baseRecoveredU+recoveryUFE; baseRecoveredL=baseRecoveredL+recoveryLFE;
            if mod(j,20)==0, fprintf('SMD%d run%d: replayed %d/%d states.\n',smd,runNo,j,numel(eligible)); end
        end
        save(fullfile(leaf,'history_selection_run.mat'),'details','samples','overlap','config','-v7.3');
        writetable(details,fullfile(leaf,'history_selection_details.csv'));
        allDetails=[allDetails;details]; allSamples=[allSamples;samples]; allOverlap=[allOverlap;overlap]; %#ok<AGROW>
        audits(end+1,:)={smd,runNo,seed,mainIns.UFEs,mainIns.LFEs,audit.verified, ...
            newMainU,newMainL,baseRecoveredU,baseRecoveredL,sum(details.extra_UFE),sum(details.extra_LFE),numel(eligible)}; %#ok<AGROW>
        fprintf('Finished SMD%d run%d: %d replay states; new side UFE=%d LFE=%d.\n', ...
            smd,runNo,numel(eligible),sum(details.extra_UFE),sum(details.extra_LFE));
    end
    writetable(allDetails,fullfile(outputRoot,'history_selection_details.csv'));
end
audit=cell2table(audits,'VariableNames',{'SMD','run_no','seed','prior_main_UFE','prior_main_LFE', ...
    'main_isolation_verified','new_main_UFE','new_main_LFE','baseline_recovery_UFE', ...
    'baseline_recovery_LFE','new_diagnostic_UFE','new_diagnostic_LFE','states'});
writetable(audit,fullfile(outputRoot,'history_selection_replay_audit.csv'));
writetable(allSamples,fullfile(outputRoot,'history_selection_samples.csv'));
writetable(allOverlap,fullfile(outputRoot,'history_selection_overlap.csv'));
analysis=summariseSurrogateHistorySelection(allDetails,allSamples,outputRoot);
experiment=struct('config',config,'outputRoot',outputRoot,'details',allDetails, ...
    'samples',allSamples,'overlap',allOverlap,'audit',audit,'analysis',analysis);
save(fullfile(outputRoot,'history_selection_results.mat'),'experiment','-v7.3');
plotSurrogateHistorySelection(experiment);
fprintf('History selection study completed: %s\n',outputRoot);
end

function [ins,BI,audit,newU,newL]=recoverMain(leaf,source,smd,runNo,seed,o)
cache=fullfile(leaf,'main_replay.mat'); newU=0; newL=0;
if isfile(cache)
    s=load(cache); ins=s.mainIns; BI=s.BI; audit=s.audit; newU=s.newMainU; newL=s.newMainL; return;
end
sourceFile=fullfile(source,sprintf('SMD%d',smd),sprintf('run%03d',runNo),'main_run.mat');
if isfile(sourceFile)
    s=load(sourceFile,'mainIns','BI','audit'); ins=s.mainIns; BI=s.BI; audit=s.audit;
    assert(audit.verified&&BI.u_dim==2&&BI.l_dim==3&&BI.UmaxFEs==o.UmaxFEs);
else
    BI=getBLOPinfo('SMD',smd,5);
    BI.UmaxFEs=o.UmaxFEs; BI.UmaxImprFEs=o.UmaxImprFEs; BI.LmaxFEs=o.LmaxFEs; BI.LmaxImprFEs=o.LmaxImprFEs;
    BI.enablePredictionCorrection=false; BI.predictionCorrection=struct('logEnabled',false);
    BI.enableIndividualPredictionCorrection=false; BI.individualPredictionCorrection=struct('mode','A0','logEnabled',false);
    BI.predictionInjection=struct('mode','A0','logEnabled',false);
    BI.predictionModelQualityDiagnostic=struct('enabled',true); BI.generationDiagnostic=struct('enabled',true);
    rng(seed,'twister'); ins=BLCMAES(BI); after=rng;
    plainBI=BI; plainBI.predictionModelQualityDiagnostic.enabled=false;
    rng(seed,'twister'); plain=BLCMAES(plainBI);
    assert(isequaln(rmfield(ins,'predictionModelQualityCapture'),plain)&&isequal(after,rng));
    audit=struct('verified',true); newU=ins.UFEs+plain.UFEs; newL=ins.LFEs+plain.LFEs;
end
mainIns=ins; newMainU=newU; newMainL=newL; %#ok<NASGU>
save(cache,'mainIns','BI','audit','newMainU','newMainL','-v7.3');
end

function [part,result,prior]=recoverBaseline(leaf,source,event,next,BI,o,smd,runNo,seed,index,endU,startU)
sourceFile=fullfile(source,sprintf('SMD%d',smd),sprintf('run%03d',runNo),sprintf('state_gen%04d.mat',event.generation));
recoveryFile=fullfile(leaf,sprintf('baseline_recovery_gen%04d.mat',event.generation));
prior=isfile(sourceFile);
if prior, s=load(sourceFile,'part','stateResult'); part=s.part; result=s.stateResult;
elseif isfile(recoveryFile), s=load(recoveryFile); part=s.part; result=s.stateResult;
else
    [part,result]=evaluateStandaloneSurrogateState(event,next,BI,o,smd,runNo,seed,index,endU,startU);
    part.total_true_archive_count=repmat(size(event.history,1),4,1);
    stateResult=result; save(recoveryFile,'part','stateResult','-v7'); %#ok<NASGU>
end
assert(all(part.seed==seed)&&all(part.generation==event.generation));
assert(isequal(result.CMA,event.CMA)&&isequal(result.nextNormalPopulation,next.normalPopulation));
end

function snapshot(root,out)
files={'BLCMAES.m','predictionModelQualityCapture.m','predictionInjectionOptions.m', ...
    'fitLocalUpperQuadratic.m','evaluateStandaloneSurrogateState.m','evaluatePredictionModelQualityState.m', ...
    'evaluatePredictionScaleDiagnosticCandidate.m','standaloneSurrogateQualityOptions.m', ...
    'predictLocalSurrogateCandidates.m','predictFixedRegionSurrogates.m','selectSurrogateHistorySamples.m', ...
    'prepareSurrogateSelectionState.m','evaluateSurrogateSelectionState.m','surrogateSelectionHoldout.m', ...
    'runSMDSurrogateHistorySelection.m','summariseSurrogateHistorySelection.m', ...
    'plotSurrogateHistorySelection.m','testSurrogateHistorySelection.m', ...
    'auditSurrogateHistorySelection.m','README_surrogate_history_selection.txt'};
for i=1:numel(files)
    target=fullfile(out,'source_snapshot',files{i}); source=fullfile(root,files{i});
    if ~isfolder(fileparts(target)), mkdir(fileparts(target)); end
    if isfile(target), assert(strcmp(fileread(source),fileread(target)),'Source changed: use a fresh directory.');
    else, copyfile(source,target); end
end
end
function restore(U,L,R)
global ulFunctionEvaluations llFunctionEvaluations;
ulFunctionEvaluations=U; llFunctionEvaluations=L; rng(R);
end
