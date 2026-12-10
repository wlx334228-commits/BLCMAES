function out=runSMDUpperWeightStudy(problems,nRuns)
if nargin<1,problems=1:8;end
if nargin<2,nRuns=20;end
assert(all(ismember(problems,1:8)) && ismember(nRuns,1:20));
root=fileparts(mfilename('fullpath')); addpath(fullfile(root,'BLEA_D'));
old=fullfile(root,'results_rbf_training_selection','SMD1_2_3_4_5_6_7_8_20runs','full');
out=fullfile(root,'results_upper_weights',sprintf('SMD%s_%druns',strjoin(string(problems),'_'),nRuns));
if ~isfolder(out),mkdir(out);end
names=["A0","G1","G2","G3","G4"];
% Preflight on a complete previously archived trajectory before timed runs.
archive=load(fullfile(old,'SMD1_A0_run01.mat'));
BI=archive.BI;BI.upperWeightAlpha=0;rng(1,'twister');trial=BLCMAES(BI);
compareBaseline(trial,archive.ins);
for j=0:4
    BI.upperWeightAlpha=j/4;rng(1,'twister');trial=BLCMAES(BI);
    checkWeights(trial.upperRecombination,BI.dim);
end
for smd=problems
    for r=1:nRuns
        seed=(smd-1)*20+r;
        params=nonlinearInjectionProblem(smd,seed,0);params.recordStartStudy=true;
        historical=load(fullfile(old,sprintf('SMD%d_A0_run%02d.mat',smd,r)),'BI','ins','meta');
        assert(isequaln(params,historical.BI)&&historical.meta.seed==seed);
        for j=mod(seed-1+(0:4),5)
            variant=names(j+1);
            file=fullfile(out,sprintf('SMD%d_%s_run%02d.mat',smd,variant,r));
            if isfile(file),continue;end
            BI=params;BI.upperWeightAlpha=j/4;
            rng(seed,'twister');timer=tic;ins=BLCMAES(BI);elapsed=toc(timer);
            g=ins.predictionInjectionLog;
            assert(all([g.injected_count]==0) && all([g.normal_sample_count]==8) && all([g.consistency_passed]));
            checkWeights(ins.upperRecombination,BI.dim);
            if j==0,compareBaseline(ins,historical.ins);end
            meta=struct('variant',variant,'smd',smd,'run',r,'seed',seed,'id',0,'seconds',elapsed);
            tmp=[tempname(out) '.mat'];save(tmp,'ins','BI','meta','-v7');movefile(tmp,file);
        end
    end
    fprintf('Completed SMD%d, %d seeds x 5 variants\n',smd,nRuns);
end
end

function compareBaseline(current,old)
assert(isequaln(current.record,old.record) && isequaln([current.UF current.LF current.UFEs current.LFEs], ...
    [old.UF old.LF old.UFEs old.LFEs]));
fields={'upper_after_injection','joint_for_cma_update','population_UF','population_fit', ...
    'selected_parent_indices','parent_recombination_weights','cma_mean_after_update', ...
    'C_after_update','sigma_after_update','pc_before_sampling','ps_before_sampling','UFE','LFE_total','termination_reason'};
for t=1:numel(current.record)
    for k=1:numel(fields)
        name=fields{k};assert(isequaln(current.predictionInjectionLog(t).(name),old.predictionInjectionLog(t).(name)));
    end
end
end
function checkWeights(p,n)
mu=p.mu;a=p.alpha;w=log(mu+.5)-log(1:mu);w=w/sum(w);
assert(mu==4 && p.lambda==8 && all(p.weights>0) && abs(sum(p.weights)-1)<1e-14);
assert(max(abs(p.weights-((1-a)*w+a/mu)))<1e-14);
m=1/sum(p.weights.^2); c1=2/((n+1.3)^2+m); cs=(m+2)/(n+m+5);
expected=[m,(4+m/n)/(n+4+2*m/n),cs,c1,min(1-c1,2*(m-2+1/m)/((n+2)^2+m)),1+2*max(0,sqrt((m-1)/(n+1))-1)+cs];
assert(max(abs(expected-[p.mueff,p.cc,p.cs,p.c1,p.cmu,p.damps]))<1e-13);
end
