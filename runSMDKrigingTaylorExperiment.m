function experiment=runSMDKrigingTaylorExperiment(outputRoot,numberOfRuns,problemNumbers,sourceRoot)
%RUNSMDKRIGINGTAYLOREXPERIMENT Replay 80 A0 runs, no main optimizer calls.
% runSMDKrigingTaylorExperiment                 % full 3784-state study
% runSMDKrigingTaylorExperiment([],1,1)         % SMD1 seed 1
root=fileparts(mfilename('fullpath')); addpath(root,fullfile(root,'BLEA_D'));
if nargin<2||isempty(numberOfRuns), numberOfRuns=10; end
if nargin<3||isempty(problemNumbers), problemNumbers=1:8; end
if nargin<4||isempty(sourceRoot)
    sourceRoot=fullfile(root,'results_standalone_surrogate_quality','DU2_DL3_local_ball_SMD1_2_3_4_5_6_7_8_10runs');
end
validateattributes(numberOfRuns,{'numeric'},{'scalar','integer','>=',1,'<=',10});
validateattributes(problemNumbers,{'numeric'},{'vector','integer','>=',1,'<=',8});
assert(numel(unique(problemNumbers))==numel(problemNumbers));
if nargin<1||isempty(outputRoot)
    outputRoot=fullfile(root,'results_kriging_taylor_replay',sprintf('SMD%s_%druns',strjoin(string(problemNumbers),'_'),numberOfRuns));
end
if ~isfolder(outputRoot), mkdir(outputRoot); end
assert(exist('fitrgp','file')==2,'Statistics and Machine Learning Toolbox is required.');
o=krigingTaylorOptions;
config=struct('version',1,'options',o,'numberOfRuns',numberOfRuns,'problems',problemNumbers(:)', ...
    'seedRule','(SMD-1)*10+run_no','reference','t completed population, t training samples only', ...
    'objective','minimize F=-UF','method','one exact unmodified H\g solve; no surrogate search');
f=fullfile(outputRoot,'kriging_taylor_config.mat');
if isfile(f), s=load(f,'config'); assert(isequaln(s.config,config),'Use a new output directory for changed settings.');
else, save(f,'config'); end
snapshot(root,outputRoot);
global ulFunctionEvaluations llFunctionEvaluations;
U=ulFunctionEvaluations; L=llFunctionEvaluations; R=rng;
cleanup=onCleanup(@() restore(U,L,R)); %#ok<NASGU>
allDetails=table(); audits=cell(0,11);
for smd=problemNumbers(:)'
    for runNo=1:numberOfRuns
        seed=(smd-1)*10+runNo;
        origin=fullfile(sourceRoot,sprintf('SMD%d',smd),sprintf('run%03d',runNo));
        assert(isfile(fullfile(origin,'main_run.mat')), ...
            'Missing saved A0 run. Copy the prior source result folder or pass sourceRoot: %s',origin);
        s=load(fullfile(origin,'main_run.mat'),'mainIns','BI','audit');
        main=s.mainIns; BI=s.BI;
        assert(s.audit.verified&&BI.u_dim==2&&BI.l_dim==3&&BI.UmaxFEs==o.UmaxFEs);
        events=main.predictionModelQualityCapture.events;
        eligible=find(cellfun(@(e)e.generation>=10&&e.updateApplied,events));
        eligible=eligible(eligible<numel(events)); assert(~isempty(eligible));
        leaf=fullfile(outputRoot,sprintf('SMD%d',smd),sprintf('run%03d',runNo));
        if ~isfolder(leaf), mkdir(leaf); end
        details=table(); sharedFitSeconds=0;
        for j=1:numel(eligible)
            k=eligible(j); event=events{k}; next=events{k+1};
            file=fullfile(leaf,sprintf('state_gen%04d.mat',event.generation));
            if isfile(file)
                saved=load(file,'part','trainingSeconds'); part=saved.part; trainingSeconds=saved.trainingSeconds;
            else
                oldFile=fullfile(origin,sprintf('state_gen%04d.mat',event.generation));
                assert(isfile(oldFile),'Missing baseline state: %s',oldFile);
                old=load(oldFile,'part','stateResult');
                assert(isequaln(old.stateResult.CMA,event.CMA)&&isequaln(old.stateResult.nextNormalPopulation,next.normalPopulation));
                assert(all(old.part.seed==seed)&&all(old.part.generation==event.generation));
                before=rng; a=ulFunctionEvaluations; b=llFunctionEvaluations;
                [part,state]=evaluateKrigingTaylorState(event,next,old.part,old.stateResult,BI,o,smd,runNo,seed,j,main.UFEs,events{eligible(1)}.UFE);
                assert(isequal(before,rng)&&isequaln(a,ulFunctionEvaluations)&&isequaln(b,llFunctionEvaluations));
                trainingSeconds=state.prepared.model.seconds;
                temporary=[file '.tmp.mat']; save(temporary,'part','state','trainingSeconds','-v7'); movefile(temporary,file);
            end
            details=[details;part]; sharedFitSeconds=sharedFitSeconds+trainingSeconds; %#ok<AGROW>
            if mod(j,30)==0, fprintf('SMD%d run%d: %d/%d Taylor states.\n',smd,runNo,j,numel(eligible)); end
        end
        save(fullfile(leaf,'kriging_taylor_run.mat'),'details','config','-v7.3');
        writetable(details,fullfile(leaf,'kriging_taylor_details.csv'));
        allDetails=[allDetails;details]; %#ok<AGROW>
        audits(end+1,:)={smd,runNo,seed,numel(eligible),main.UFEs,main.LFEs, ...
            true,0,sum(details.extra_UFE),sum(details.extra_LFE),sharedFitSeconds}; %#ok<AGROW>
        fprintf('Finished SMD%d run%d: %d states, private UFE=%d LFE=%d.\n',smd,runNo,numel(eligible),sum(details.extra_UFE),sum(details.extra_LFE));
    end
    writetable(allDetails,fullfile(outputRoot,'kriging_taylor_details.csv'));
end
audit=cell2table(audits,'VariableNames',{'SMD','run_no','seed','states','original_main_UFE', ...
    'original_main_LFE','main_isolation_verified','new_main_UFE','diagnostic_UFE','diagnostic_LFE','actual_shared_training_seconds'});
writetable(audit,fullfile(outputRoot,'kriging_taylor_replay_audit.csv'));
analysis=summariseKrigingTaylor(allDetails,outputRoot);
experiment=struct('config',config,'outputRoot',outputRoot,'details',allDetails,'audit',audit,'analysis',analysis);
save(fullfile(outputRoot,'kriging_taylor_results.mat'),'experiment','-v7.3');
plotKrigingTaylorResults(experiment);
fprintf('Kriging Taylor study saved: %s\n',outputRoot);
end
function snapshot(root,out)
files={'krigingTaylorOptions.m','fitOrdinaryGaussianKriging.m','ordinaryKrigingDerivatives.m', ...
    'predictKrigingTaylorOnce.m','prepareKrigingTaylorState.m','evaluateKrigingTaylorState.m', ...
    'runSMDKrigingTaylorExperiment.m','summariseKrigingTaylor.m','plotKrigingTaylorResults.m', ...
    'testKrigingTaylorExperiment.m','auditKrigingTaylorExperiment.m','README_kriging_taylor.txt', ...
    'selectSurrogateHistorySamples.m','standaloneSurrogateQualityOptions.m','evaluatePredictionModelQualityState.m', ...
    'evaluatePredictionScaleDiagnosticCandidate.m','BLEA_D/ulTestProblem.m','BLEA_D/llTestProblem.m'};
for i=1:numel(files)
    source=fullfile(root,files{i}); target=fullfile(out,'source_snapshot',files{i});
    if ~isfolder(fileparts(target)), mkdir(fileparts(target)); end
    if isfile(target), assert(strcmp(fileread(source),fileread(target)),'Source changed: choose a new result directory.');
    else, copyfile(source,target); end
end
end
function restore(U,L,R)
global ulFunctionEvaluations llFunctionEvaluations;
ulFunctionEvaluations=U; llFunctionEvaluations=L; rng(R);
end
