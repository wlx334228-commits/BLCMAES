function out=runSMDJointWeights(mode,problems,seeds,workers)
% Reuse the original D3 and G archives as the authoritative configurations.
if nargin<1, mode="early"; end
if nargin<2, problems=1:8; end
if nargin<3, seeds=1:20; end % within-problem run numbers
if nargin<4, workers=0; end
mode=string(mode);
assert(isscalar(mode) && any(mode==["check","early","fixed"]));
validateattributes(problems,{'numeric'},{'vector','integer','>=',1,'<=',8});
validateattributes(seeds,{'numeric'},{'vector','integer','>=',1,'<=',20});
root=fileparts(mfilename('fullpath')); addpath(fullfile(root,'BLEA_D'));
out=fullfile(root,'results_joint_weights',mode);
if ~isfolder(out), mkdir(out); end
if mode=="check"
    preflight(root);
    return
end
tasks=combvecLocal(problems,seeds);
if workers>1
    pool=gcp('nocreate');
    if isempty(pool), parpool('Processes',workers); end
    parfor j=1:size(tasks,1)
        oneSeed(root,out,mode,tasks(j,1),tasks(j,2));
    end
else
    for j=1:size(tasks,1)
        oneSeed(root,out,mode,tasks(j,1),tasks(j,2));
    end
end
end

function t=combvecLocal(p,r)
[R,P]=ndgrid(r,p);t=[P(:),R(:)];
end

function files=archives(root,s,r)
folder='SMD1_2_3_4_5_6_7_8_20runs';
names=["A0","G1","G2","D3"];
for v=names
    source="results_upper_weights"; if v=="D3",source="results_cooperative_rbf";end
    files.(v)=fullfile(root,source,folder,sprintf('SMD%d_%s_run%02d.mat',s,v,r));
end
end

function configs=controls(root,s,r)
files=archives(root,s,r);seed=(s-1)*20+r;
for name=["A0","G1","G2","D3"]
    a=load(files.(name),'BI','meta');
    assert(a.meta.seed==seed && string(a.meta.variant)==name && a.meta.smd==s && a.meta.run==r);
    configs.(name)=a.BI;
end
base=nonlinearInjectionProblem(s,seed,0);base.recordStartStudy=true;
for i=0:2
    tags=["A0","G1","G2"];v=tags(i+1); x=configs.(v);
    assert(x.upperWeightAlpha==i/4 && isequaln(rmfield(x,'upperWeightAlpha'),base));
end
d=nonlinearInjectionProblem(s,seed,4);d.recordStartStudy=true;
d.rbfStartStrategy="B1";d.rbfHistorySelection='S1';
d.predictionInjection.mode='K2';d.predictionInjection.predictionInjectCount=2;
d.rbfCooperation=struct('strategies',["S1","S2"],'limits',[1 1]);
assert(isequaln(d,configs.D3));
configs.H1=d;configs.H1.upperWeightAlpha=.25;configs.H2=d;configs.H2.upperWeightAlpha=.5;
end

function preflight(root)
f=archives(root,1,1);cfg=controls(root,1,1);a=load(f.D3,'ins');
BI=cfg.D3;BI.upperWeightAlpha=0;rng(1,'twister');n=BLCMAES(BI);
assert(isequaln(n.record,a.ins.record) && isequaln([n.UF n.LF n.UFEs n.LFEs],[a.ins.UF a.ins.LF a.ins.UFEs a.ins.LFEs]));
g=n.predictionInjectionLog;h=a.ins.predictionInjectionLog;
for t=1:numel(g)
    for key=["upper_after_injection","population_UF","joint_for_cma_update","selected_parent_indices", ...
            "parent_clipped_steps","cma_mean_after_update","sigma_after_update","C_after_update", ...
            "termination_reason","UFE","LFE_total"]
        assert(isequaln(g(t).(key),h(t).(key)));
    end
    if t>=10
        m=g(t).next_prediction_model;p=h(t).next_prediction_model;
        for key=["points","valuesF","componentIndex","sharedPool"]
            assert(isequaln(m.(key),p.(key)));
        end
        for k=1:numel(m.components)
            x=m.components{k};y=p.components{k};
            assert(isequaln(x.selectedSamples,y.selectedSamples) && isequaln(x.acceptedStarts,y.acceptedStarts));
        end
    end
end
% Exercise the exact budget both inside a population and after refinement.
for extra=[1,8,9]
    BI=cfg.H1;BI.fixedUpperBudget=true; BI.UmaxFEs=g(12).UFE+extra;
    rng(1,'twister');n=BLCMAES(BI);verifyRun(n,BI);
end
fprintf('D3 alpha=0 reproduced %d generations and %d/%d UFE/LFE. Budget checks passed.\n',numel(g),a.ins.UFEs,a.ins.LFEs);
end

function oneSeed(root,out,mode,s,r)
cfg=controls(root,s,r);seed=(s-1)*20+r;
if mode=="early", variants=["H1","H2"];else, variants=["A0","G1","G2","D3","H1","H2"];end
variants=circshift(variants,mod(seed-1,numel(variants)));
for v=variants
    file=fullfile(out,sprintf('SMD%d_%s_run%02d.mat',s,v,r));
    if isfile(file),continue;end
    BI=cfg.(v);
    if mode=="fixed",BI.fixedUpperBudget=true;end
    rng(seed,'twister');timer=tic;ins=BLCMAES(BI);seconds=toc(timer);
    verifyRun(ins,BI);
    meta=struct('smd',s,'run',r,'seed',seed,'variant',v,'seconds',seconds,'mode',mode);
    tmp=[tempname(out) '.mat'];save(tmp,'BI','ins','meta','-v7');movefile(tmp,file);
end
fprintf('%s SMD%d run %02d complete\n',mode,s,r);
end

function verifyRun(ins,BI)
g=ins.predictionInjectionLog;
assert(all([g.consistency_passed]) && all([g.population_size]==8) && all([g.injected_count]<=2));
u=8*numel(g)+nnz([g.population_refinement_upper_evaluated])+nnz([g.external_refinement_upper_evaluated]);
l=sum(arrayfun(@(e)sum(e.raw_LFE)+e.refinement_LFE,g));
if isfield(BI,'fixedUpperBudget')
    tail=ins.budgetTail;assert(ins.UFEs==BI.UmaxFEs);
    if ~isempty(tail)
        assert(isequal([tail.population.UFEs],u+(1:numel(tail.population))));
        l=l+(tail.population(end).LFEs-g(end).LFE_total);u=u+numel(tail.population);
    end
end
assert(u==ins.UFEs && l==ins.LFEs && all(isfinite([ins.UF ins.LF])));
for t=2:numel(g)
    if g(t).injected_count
        m=g(t-1).next_prediction_model;
        assert(isequal(m.points,g(t).upper_after_injection(g(t).injected_indices,:)) && numel(unique(m.componentIndex))==g(t).injected_count);
    end
end
end
