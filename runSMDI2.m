function out=runSMDI2(problems,runs,workers,c)
% runSMDI2(1,1) verifies the warm-up and MAT archive before the full study.
if nargin<1,problems=1:8;end
if nargin<2,runs=1:20;end
if nargin<3,workers=0;end
if nargin<4,c=i2Config();end
validateattributes(problems,{'numeric'},{'integer','vector','>=',1,'<=',8});
validateattributes(runs,{'numeric'},{'integer','vector','>=',1,'<=',20});
root=fileparts(mfilename('fullpath'));addpath(fullfile(root,'BLEA_D'));
out=fullfile(root,'results_i2');
if ~isfolder(out),mkdir(out);end
old=fullfile(root,'results_cooperative_rbf','SMD1_2_3_4_5_6_7_8_20runs');
[R,S]=ndgrid(unique(runs),unique(problems));
if workers>1
    if isempty(gcp('nocreate')),parpool('Processes',workers);end
    parfor i=1:numel(R),one(old,out,S(i),R(i),c);end
else
    for i=1:numel(R),one(old,out,S(i),R(i),c);end
end
end

function one(old,out,s,r,c)
seed=20*(s-1)+r;
for id=0:1
    src=fullfile(old,sprintf('SMD%d_A%d_run%02d.mat',s,id,r));
    ref=load(src,'BI','meta');
    expected=nonlinearInjectionProblem(s,seed,id);expected.recordStartStudy=true;
    assert(isequaln(ref.BI,expected) && ref.meta.seed==seed && ref.meta.run==r ...
        && string(ref.meta.variant)=="A"+id,'Baseline mismatch: %s',src);
    if id==0,baseline=load(src,'ins');end
end
BI=expected;BI.i2=c;
BI.predictionInjection.mode=sprintf('K%d',c.maxPoints);
BI.predictionInjection.predictionInjectCount=c.maxPoints;
BI.predictionInjection.candidatePolicy='surrogate_direct';
BI.predictionInjection.startGeneration=c.warmup;
BI.predictionInjection.sampleCount=c.maxTraining;
file=fullfile(out,sprintf('SMD%d_I2_run%02d.mat',s,r));
if isfile(file)
    previous=load(file,'BI');assert(isequaln(previous.BI,BI),'Saved I2 configuration differs.');return
end
rng(seed,'twister');timer=tic;ins=BLCMAES(BI);seconds=toc(timer);
meta=struct('smd',s,'run',r,'seed',seed,'variant',"I2",'seconds',seconds);
g=ins.predictionInjectionLog;
tree=g(end).next_prediction_model.finalTree;
assert(all([g.consistency_passed]) && all([g.population_size]==8) && all([g.injected_count]<=c.maxPoints));
assert(ins.UFEs==8*numel(g)+nnz([g.population_refinement_upper_evaluated])+nnz([g.external_refinement_upper_evaluated]));
assert(ins.LFEs==sum(arrayfun(@(e)sum(e.raw_LFE)+e.refinement_LFE,g)));
assert(numel(tree.UF)==8*numel(g) && all(tree.valid) && all(tree.region>0));
assert(isequaln(ins.record(1:c.warmup),baseline.ins.record(1:c.warmup)));
for t=1:numel(g)
    e=g(t);ids=8*(t-1)+(1:8);
    assert(isequal(tree.rank(ids),e.fitness_rank) && sum(tree.label(ids))==floor(8*c.eliteFraction));
    if e.mean_update_applied
        assert(isequal(reshape(e.fitness_rank(e.selected_parent_indices),1,[]),1:4));
    end
    if t<=c.warmup
        b=baseline.ins.predictionInjectionLog(t);
        assert(e.injected_count==0 && isequal(e.joint_for_cma_update,b.joint_for_cma_update));
    else
        m=g(t-1).next_prediction_model;
        assert(isequal(m.points,e.upper_entering_lower_search(e.injected_indices,:)));
        for k=1:numel(m.regions)
            j=1;
            while m.nodes(j).axis~=0
                a=m.nodes(j);j=a.children(1+(m.points(k,a.axis)>a.cut));
            end
            assert(j==m.regions(k));
        end
    end
end
tmp=[tempname(out) '.mat'];save(tmp,'ins','BI','meta','-v7');movefile(tmp,file);
fprintf('SMD%d/%02d: %d leaves, %d injected, %d UFE, %d LFE\n',s,r, ...
    nnz([tree.nodes.axis]==0),sum([g.injected_count]),ins.UFEs,ins.LFEs);
end
