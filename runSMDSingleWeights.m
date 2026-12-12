function out=runSMDSingleWeights(mode,problems,seeds,workers)
if nargin<1,mode="early";end
if nargin<2,problems=1:8;end
if nargin<3,seeds=1:20;end
if nargin<4,workers=0;end
mode=string(mode);assert(ismember(mode,["check","early","fixed"]));
root=fileparts(mfilename('fullpath'));addpath(fullfile(root,'BLEA_D'));
out=fullfile(root,'results_single_weights',mode);if ~isfolder(out),mkdir(out);end
[R,S]=ndgrid(seeds,problems);
if mode=="check",one(root,out,mode,1,1);return;end
if workers>1
    if isempty(gcp('nocreate')),parpool('Processes',workers);end
    parfor i=1:numel(S),one(root,out,mode,S(i),R(i));end
else
    for i=1:numel(S),one(root,out,mode,S(i),R(i));end
end
end

function one(root,out,mode,s,r)
seed=20*(s-1)+r;tags=["D1","D2","H3","H4","H5","H6"];
alpha=[0 0 .25 .50 .25 .50];base=["D1","D2","D1","D1","D2","D2"];
order=1:6;if mode~="fixed",order=3:6;end
for j=circshift(order,mod(seed,numel(order)))
 v=tags(j);file=fullfile(out,sprintf('SMD%d_%s_run%02d.mat',s,v,r));
 if isfile(file)&&mode~="check",continue;end
 src=fullfile(root,'results_cooperative_rbf','SMD1_2_3_4_5_6_7_8_20runs',sprintf('SMD%d_%s_run%02d.mat',s,base(j),r));
 a=load(src,'BI','meta');BI=a.BI;
 expected=nonlinearInjectionProblem(s,seed,4);expected.recordStartStudy=true;
 expected.rbfStartStrategy="B1";expected.rbfHistorySelection='S1';
 if base(j)=="D2",expected.rbfHistorySelection='S2';end
 expected.predictionInjection.mode='K2';expected.predictionInjection.predictionInjectCount=2;
 assert(isequaln(BI,expected)&&a.meta.seed==seed&&a.meta.variant==base(j));
 BI.upperWeightAlpha=alpha(j);
 if mode=="check",BI.upperWeightAlpha=0;end
 if mode=="fixed",BI.fixedUpperBudget=true;end
 rng(seed,'twister');timer=tic;ins=BLCMAES(BI);seconds=toc(timer);
 g=ins.predictionInjectionLog;
 assert(all([g.consistency_passed])&&all([g.population_size]==8)&&all([g.injected_count]<=2));
 for t=11:numel(g)
    m=g(t-1).next_prediction_model;
    assert(isequal(m.points,g(t).upper_after_injection(g(t).injected_indices,:))&&numel(m.starts)<=5);
 end
 if mode=="check"
    prior=load(src,'ins');old=prior.ins;
    assert(isequaln(ins.record,old.record)&&isequaln([ins.UF ins.LF ins.UFEs ins.LFEs],[old.UF old.LF old.UFEs old.LFEs]));
    for t=1:numel(g)
        b=old.predictionInjectionLog(t);
        for k=["upper_after_injection","selected_parent_indices","C_after_update","cma_mean_after_update","sigma_after_update","termination_reason","population_UF"]
            assert(isequaln(g(t).(k),b.(k)));
        end
    end
    fprintf('%s alpha=0 matches %s (%d generations)\n',v,base(j),numel(g));continue
 end
 if mode=="fixed",assert(ins.UFEs==2500);end
 meta=struct('smd',s,'seed',seed,'run',r,'variant',v,'mode',mode,'seconds',seconds);
 tmp=[tempname(out) '.mat'];save(tmp,'BI','meta','ins','-v7');movefile(tmp,file);
end
end
