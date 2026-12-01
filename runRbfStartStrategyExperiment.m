function runRbfStartStrategyExperiment(out,problems,runs)
% Serial two-phase experiment, with per-run atomic checkpoints.
root=fileparts(mfilename('fullpath')); addpath(root,fullfile(root,'BLEA_D'),fullfile(root,'rbf_start_study'));
if nargin<1 || isempty(out), out=fullfile(root,'results_rbf_start_strategies','SMD1-8_20runs'); end
if nargin<2, problems=1:8; end
if nargin<3, runs=1:20; end
source=fullfile(root,'results_nonlinear_direct_injection','SMD1_2_3_4_5_6_7_8_20runs');
offline=fullfile(out,'frozen'); online=fullfile(out,'full');
for folder={offline,online}, if ~isfolder(folder{1}), mkdir(folder{1}); end; end
snapshot=fullfile(out,'source_snapshot');
if ~isfolder(snapshot), mkdir(snapshot); end
files=["BLCMAES","nonlinearInjectionProblem","generateNonlinearInjectionCandidates", ...
    "searchInjectionResponse","selectRbfDescentStarts","rbfStartCandidatePool", ...
    "fitInjectionResponse","fitInjectionSurrogateFromArchive","nonlinearInjectionResponse", ...
    "applyPredictionInjection","finalizePredictionInjection","fitLocalUpperPredictionModel", ...
    "fitLocalUpperQuadratic","predictionInjectionOptions","selectSurrogateHistorySamples", ...
    "runRbfStartStrategyExperiment","krigingTaylorOptions","standaloneSurrogateQualityOptions", ...
    "rbf_start_study/replayRbfStartRun"];
for f=files
    src=fullfile(root,f+".m"); [~,base]=fileparts(f); dest=fullfile(snapshot,base+".m");
    if isfile(dest), assert(strcmp(fileread(src),fileread(dest)),'Source changed in existing experiment');
    else, copyfile(src,dest); end
end
saved=rng; global ulFunctionEvaluations llFunctionEvaluations
u=ulFunctionEvaluations; l=llFunctionEvaluations; cleanup=onCleanup(@() restore(saved,u,l));
for smd=problems
    for r=runs
        file=fullfile(offline,sprintf('SMD%d_run%02d.mat',smd,r));
        if isfile(file), continue; end
        states=replayRbfStartRun(source,smd,r);
        tmp=[tempname(offline) '.mat']; save(tmp,'states','smd','r','-v7'); movefile(tmp,file);
    end
    fprintf('SMD%d frozen replay checked.\n',smd);
end
assert(isequaln(rng,saved) && isequaln(u,ulFunctionEvaluations) && isequaln(l,llFunctionEvaluations));
names=["A0","A1","B1","B2","B3"]; ids=[0 1 4 4 4];
for smd=problems
    for r=runs
        seed=20*(smd-1)+r;
        for j=1+mod((0:4)+seed-1,5)
            name=names(j); file=fullfile(online,sprintf('SMD%d_%s_run%02d.mat',smd,name,r));
            if isfile(file), continue; end
            BI=nonlinearInjectionProblem(smd,seed,ids(j)); BI.recordStartStudy=true;
            if j>=3, BI.rbfStartStrategy=name; end
            rng(seed,'twister'); clock=tic; ins=BLCMAES(BI); seconds=toc(clock);
            meta=struct('smd',smd,'run',r,'seed',seed,'id',ids(j),'variant',name,'seconds',seconds);
            g=ins.predictionInjectionLog;
            assert(all([g.consistency_passed]) && all([g.population_size]==8));
            assert(sum(arrayfun(@(e)sum(e.raw_LFE)+e.refinement_LFE,g))==ins.LFEs);
            assert(ins.UFEs==8*numel(g)+nnz([g.population_refinement_upper_evaluated])+nnz([g.external_refinement_upper_evaluated]));
            if j<=3
                old=load(fullfile(source,sprintf('SMD%d/A%d_run%03d.mat',smd,ids(j),r)),'ins');
                a=old.ins;
                assert(isequaln([ins.UF ins.LF ins.UFEs ins.LFEs],[a.UF a.LF a.UFEs a.LFEs]) ...
                    && isequaln(vertcat(g.population_UF),vertcat(a.predictionInjectionLog.population_UF)),'Control trajectory mismatch');
            end
            tmp=[tempname(online) '.mat']; save(tmp,'ins','meta','BI','-v7'); movefile(tmp,file);
        end
    end
    fprintf('SMD%d full optimization checked.\n',smd);
end
end
function restore(st,u,l)
global ulFunctionEvaluations llFunctionEvaluations
rng(st); ulFunctionEvaluations=u; llFunctionEvaluations=l;
end
