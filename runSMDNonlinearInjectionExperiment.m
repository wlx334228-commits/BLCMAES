function results=runSMDNonlinearInjectionExperiment(outputRoot,nRuns,problems)
% Original A0, original QP A1, RBF/Kriging with up to one/three direct points.
root=fileparts(mfilename('fullpath')); addpath(root,fullfile(root,'BLEA_D'));
if nargin<2||isempty(nRuns), nRuns=20; end
if nargin<3||isempty(problems), problems=1:8; end
validateattributes(nRuns,{'numeric'},{'scalar','integer','>=',1,'<=',20});
validateattributes(problems,{'numeric'},{'vector','integer','>=',1,'<=',8});
assert(numel(problems)==numel(unique(problems))); problems=problems(:)';
if nargin<1||isempty(outputRoot)
    outputRoot=fullfile(root,'results_nonlinear_direct_injection', ...
        sprintf('SMD%s_%druns',strjoin(string(problems),'_'),nRuns));
end
if ~isfolder(outputRoot), mkdir(outputRoot); end
assert(exist('fitrgp','file')==2,'Kriging needs the Statistics and Machine Learning Toolbox.');
savedRng=rng; global ulFunctionEvaluations llFunctionEvaluations
oldU=ulFunctionEvaluations; oldL=llFunctionEvaluations;
cleanup=onCleanup(@() restore(savedRng,oldU,oldL)); %#ok<NASGU>
cfg=struct('id','nonlinear_direct_v1','problems',problems,'numberOfRuns',nRuns, ...
    'variants',["A0","A1","A2","A3","A4","A5"],'maxPoints',[0 1 1 1 3 3], ...
    'seed','20*(smd-1)+run','dimensions',[2 3],'K',40,'window',10,'startGeneration',10, ...
    'probeCount',200,'starts',5,'updates',30,'maxEvaluationsPerStart',90,'dedupRadius',.01);
configFile=fullfile(outputRoot,'configuration.mat');
if isfile(configFile)
    existing=load(configFile,'cfg'); assert(isequaln(cfg,existing.cfg),'Different settings in existing results directory.');
else, save(configFile,'cfg'); end
snapshot=fullfile(outputRoot,'source_snapshot');
if ~isfolder(snapshot), mkdir(snapshot); end
for file=["BLCMAES","nonlinearInjectionProblem","fitInjectionSurrogateFromArchive", ...
        "fitInjectionResponse","nonlinearInjectionResponse","generateNonlinearInjectionCandidates", ...
        "runSMDNonlinearInjectionExperiment","testNonlinearInjectionExperiment", ...
        "applyPredictionInjection","predictionInjectionOptions","finalizePredictionInjection", ...
        "fitLocalUpperPredictionModel","fitLocalUpperQuadratic","fitOrdinaryGaussianKriging", ...
        "ordinaryKrigingDerivatives","selectSurrogateHistorySamples","krigingTaylorOptions", ...
        "standaloneSurrogateQualityOptions","appendPredictionInjectionLog"]
    source=fullfile(root,file+".m"); dest=fullfile(snapshot,file+".m");
    if isfile(dest), assert(strcmp(fileread(source),fileread(dest)),'Code differs in %s. Use a fresh results directory.',file);
    else, copyfile(source,dest); end
end
check=testNonlinearInjectionExperiment; save(fullfile(outputRoot,'smoke_test.mat'),'check');
for smd=problems
    leaf=fullfile(outputRoot,sprintf('SMD%d',smd)); if ~isfolder(leaf), mkdir(leaf); end
    for r=1:nRuns
        seed=20*(smd-1)+r;
        % Rotate timing order across seeds. Run serially on this machine.
        for id=mod((0:5)+seed-1,6)
            file=fullfile(leaf,sprintf('A%d_run%03d.mat',id,r));
            if isfile(file), continue; end
            BI=nonlinearInjectionProblem(smd,seed,id); rng(seed,'twister');
            clock=tic; ins=BLCMAES(BI); seconds=toc(clock);
            meta=struct('smd',smd,'run',r,'seed',seed,'id',id,'seconds',seconds);
            log=ins.predictionInjectionLog;
            assert(isequal([log.UFE_before_sampling],[0 log(1:end-1).UFE]) && ...
                all([log.consistency_passed]) && all([log.population_size]==8) && ...
                all([log.injected_count]<=cfg.maxPoints(id+1)));
            assert(all([log.UFE]-[log.UFE_before_sampling]== ...
                8+[log.population_refinement_upper_evaluated]+[log.external_refinement_upper_evaluated]));
            tmp=[tempname(leaf) '.mat']; save(tmp,'meta','BI','ins','-v7'); movefile(tmp,file);
        end
        fprintf('SMD%d seed %d: six complete optimization runs saved (%d/%d).\n',smd,seed,r,nRuns);
    end
end
results=summariseNonlinearInjectionExperiment(outputRoot);
end
function restore(state,u,l)
global ulFunctionEvaluations llFunctionEvaluations
ulFunctionEvaluations=u; llFunctionEvaluations=l; rng(state);
end
