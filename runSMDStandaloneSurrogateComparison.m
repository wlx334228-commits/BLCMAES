function experiment=runSMDStandaloneSurrogateComparison(outputRoot,numberOfRuns,problemNumbers,totalDim,settings)
%RUNSMDSTANDALONESURROGATECOMPARISON Independent analytic-QP/RBF/GPR study.
% Defaults (2+3), SMD1--8, ten independent original A0 trajectories.
% Predictions at the end of t are compared with the original normal t+1
% population. Only states with a genuinely evaluated successor are used.
%   runSMDStandaloneSurrogateComparison
%   runSMDStandaloneSurrogateComparison([],1,1)
%   runSMDStandaloneSurrogateComparison([],10,1:8,10) % later (5+5)
root=fileparts(mfilename('fullpath')); addpath(root,fullfile(root,'BLEA_D'));
if nargin<2||isempty(numberOfRuns), numberOfRuns=10; end
if nargin<3||isempty(problemNumbers), problemNumbers=1:8; end
if nargin<4||isempty(totalDim), totalDim=5; end
if nargin<5, settings=struct(); end
options=standaloneSurrogateQualityOptions(totalDim,settings);
validateattributes(numberOfRuns,{'numeric'},{'scalar','integer','positive'});
validateattributes(problemNumbers,{'numeric'},{'vector','integer','>=',1,'<=',8});
assert(numel(unique(problemNumbers))==numel(problemNumbers));
assert(exist('fitrgp','file')==2&&license('test','Statistics_Toolbox'));
assert(exist('fmincon','file')==2&&license('test','Optimization_Toolbox'));
if nargin<1||isempty(outputRoot)
    label=sprintf('DU%d_DL%d_%s_SMD%s_%druns',options.DU,options.DL,options.regionMode, ...
        strjoin(string(problemNumbers),'_'),numberOfRuns);
    outputRoot=fullfile(root,'results_standalone_surrogate_quality',label);
end
if ~isfolder(outputRoot), mkdir(outputRoot); end
config=struct('options',options,'numberOfRuns',numberOfRuns,'problems',problemNumbers(:)', ...
    'seedRule','seed=(SMD-1)*numberOfRuns+run_no', ...
    'timing','after source t evaluation/update; compare with normal target t+1', ...
    'objective','train/search original F=-UF; QP retains analytic UF maximum', ...
    'counts','no model injection; diagnostic and isolation-check FEs are separate');
f=fullfile(outputRoot,'surrogate_quality_config.mat');
if isfile(f)
    old=load(f,'config'); assert(isequaln(old.config,config),'Choose a new directory for changed settings.');
else, save(f,'config'); end
snapshot(root,outputRoot);
global ulFunctionEvaluations llFunctionEvaluations;
U=ulFunctionEvaluations; L=llFunctionEvaluations; R=rng;
cleanup=onCleanup(@() restore(U,L,R)); %#ok<NASGU>
allDetails=table(); auditRows=cell(0,14);
for smd=problemNumbers(:)'
    for runNo=1:numberOfRuns
        seed=(smd-1)*numberOfRuns+runNo;
        leaf=fullfile(outputRoot,sprintf('SMD%d',smd),sprintf('run%03d',runNo));
        if ~isfolder(leaf), mkdir(leaf); end
        mainFile=fullfile(leaf,'main_run.mat');
        if isfile(mainFile)
            saved=load(mainFile,'mainIns','BI','audit');
            mainIns=saved.mainIns; BI=saved.BI; audit=saved.audit;
        else
            BI=getBLOPinfo('SMD',smd,totalDim);
            BI.UmaxFEs=options.UmaxFEs; BI.UmaxImprFEs=options.UmaxImprFEs;
            BI.LmaxFEs=options.LmaxFEs; BI.LmaxImprFEs=options.LmaxImprFEs;
            BI.enablePredictionCorrection=false; BI.predictionCorrection=struct('logEnabled',false);
            BI.enableIndividualPredictionCorrection=false;
            BI.individualPredictionCorrection=struct('mode','A0','logEnabled',false);
            BI.predictionInjection=struct('mode','A0','logEnabled',false);
            BI.predictionModelQualityDiagnostic=struct('enabled',true);
            BI.generationDiagnostic=struct('enabled',true);
            rng(seed,'twister'); mainIns=BLCMAES(BI); mainRng=rng;
            plainBI=BI; plainBI.predictionModelQualityDiagnostic.enabled=false;
            rng(seed,'twister'); plain=BLCMAES(plainBI); plainRng=rng;
            assert(isequaln(rmfield(mainIns,'predictionModelQualityCapture'),plain)&&isequaln(mainRng,plainRng), ...
                'Read-only capture changed the original BL-CMA-ES trajectory.');
            audit=struct('verified',true,'trajectoryEqual',true,'rngEqual',true, ...
                'validationUFE',plain.UFEs,'validationLFE',plain.LFEs);
            save(mainFile,'mainIns','BI','audit','mainRng','-v7.3');
        end
        events=mainIns.predictionModelQualityCapture.events;
        eligible=find(cellfun(@(e)e.generation>=10&&e.updateApplied,events));
        eligible=eligible(eligible<numel(events)); assert(~isempty(eligible));
        details=table(); fullArchive=zeros(0,BI.u_dim+3); j=0;
        for k=1:numel(events)
            e=events{k}; fullArchive=[fullArchive;e.history(e.history(:,1)==e.generation,:)]; %#ok<AGROW>
            if ~ismember(k,eligible), continue; end
            j=j+1;
            % Reconstruct all past evaluations only for the already-existing
            % high-dimensional all-history rule; DU=2 keeps its ten-gen window.
            if options.useAllHistory, e.history=fullArchive; end
            stateFile=fullfile(leaf,sprintf('state_gen%04d.mat',e.generation));
            if isfile(stateFile)
                saved=load(stateFile,'part'); part=saved.part;
            else
                before=rng; beforeU=ulFunctionEvaluations; beforeL=llFunctionEvaluations;
                [part,stateResult]=evaluateStandaloneSurrogateState(e,events{k+1},BI,options, ...
                    smd,runNo,seed,j,mainIns.UFEs,events{eligible(1)}.UFE);
                assert(isequal(before,rng)&&isequaln(beforeU,ulFunctionEvaluations)&&isequaln(beforeL,llFunctionEvaluations));
                part.total_true_archive_count=repmat(size(fullArchive,1),4,1);
                save(stateFile,'part','stateResult','-v7');
            end
            details=[details;part]; %#ok<AGROW>
            if mod(j,20)==0, fprintf('SMD%d run%d: %d/%d states.\n',smd,runNo,j,numel(eligible)); end
        end
        save(fullfile(leaf,'surrogate_quality_run.mat'),'details','config','-v7.3');
        writetable(details,fullfile(leaf,'surrogate_quality_details.csv'));
        allDetails=[allDetails;details]; %#ok<AGROW>
        auditRows(end+1,:)={smd,BI.u_dim,BI.l_dim,runNo,seed,mainIns.UFEs,mainIns.LFEs, ...
            abs(mainIns.UF-BI.u_fopt),abs(mainIns.LF-BI.l_fopt),audit.verified, ...
            audit.validationUFE,audit.validationLFE,sum(details.extra_UFE),sum(details.extra_LFE)}; %#ok<AGROW>
        writetable(allDetails,fullfile(outputRoot,'surrogate_quality_details.csv'));
        fprintf('Finished SMD%d run%d: %d opportunities, side UFE=%d LFE=%d.\n', ...
            smd,runNo,numel(eligible),sum(details.extra_UFE),sum(details.extra_LFE));
    end
end
audit=cell2table(auditRows,'VariableNames',{'SMD','DU','DL','run_no','seed','main_UFE','main_LFE', ...
    'final_upper_error','final_lower_error','isolation_verified','isolation_check_UFE', ...
    'isolation_check_LFE','diagnostic_UFE','diagnostic_LFE'});
writetable(audit,fullfile(outputRoot,'surrogate_quality_main_audit.csv'));
analysis=summariseStandaloneSurrogateQuality(allDetails,outputRoot);
experiment=struct('config',config,'outputRoot',outputRoot,'details',allDetails,'audit',audit,'analysis',analysis);
save(fullfile(outputRoot,'surrogate_quality_results.mat'),'experiment','-v7.3');
plotStandaloneSurrogateQuality(experiment);
fprintf('Standalone three-model prediction study saved: %s\n',outputRoot);
end

function snapshot(root,out)
files={'BLCMAES.m','predictionModelQualityCapture.m','predictionInjectionOptions.m', ...
    'fitLocalUpperQuadratic.m','evaluatePredictionScaleDiagnosticCandidate.m', ...
    'evaluatePredictionModelQualityState.m','standaloneSurrogateQualityOptions.m', ...
    'predictLocalSurrogateCandidates.m','evaluateStandaloneSurrogateState.m', ...
    'runSMDStandaloneSurrogateComparison.m','summariseStandaloneSurrogateQuality.m', ...
    'plotStandaloneSurrogateQuality.m','testStandaloneSurrogateQuality.m', ...
    'BLEA_D/ulTestProblem.m','BLEA_D/llTestProblem.m','BLEA_D/getBLOPinfo.m'};
for i=1:numel(files)
    source=fullfile(root,files{i}); target=fullfile(out,'source_snapshot',files{i});
    if ~isfolder(fileparts(target)), mkdir(fileparts(target)); end
    if isfile(target), assert(strcmp(fileread(source),fileread(target)),'Source changed: use a fresh directory.');
    else, copyfile(source,target); end
end
end
function restore(U,L,R)
global ulFunctionEvaluations llFunctionEvaluations;
ulFunctionEvaluations=U; llFunctionEvaluations=L; rng(R);
end
