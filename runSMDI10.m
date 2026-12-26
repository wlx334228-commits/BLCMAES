function out=runSMDI10(problems,runs,workers,c)
% runSMDI10(1,1) for smoke test. runSMDI10(1:8,1:20,4) for the full study.
if nargin<1,problems=1:8;end
if nargin<2,runs=1:20;end
if nargin<3,workers=0;end
if nargin<4,c=i7Config();end
assert(isequal(c,i7Config(2)),'I10 requires the original two-dimensional settings.');
validateattributes(problems,{'numeric'},{'integer','vector','nonempty','>=',1,'<=',8});
validateattributes(runs,{'numeric'},{'integer','vector','nonempty','>=',1,'<=',20});
validateattributes(c.maxPoints,{'numeric'},{'integer','scalar','>=',1,'<=',8});
validateattributes(c.minSamples,{'numeric'},{'integer','scalar','>=',6,'<=',c.maxTraining});
validateattributes(c.dedup,{'numeric'},{'scalar','nonnegative','finite'});
root=fileparts(mfilename('fullpath'));addpath(fullfile(root,'BLEA_D'));
out=fullfile(root,'results_i10');
old=fullfile(root,'results_cooperative_rbf','SMD1_2_3_4_5_6_7_8_20runs');
if ~isfolder(out),mkdir(out);end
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
BI=expected; BI.i10=c;
BI.predictionInjection.mode=sprintf('K%d',c.maxPoints);
BI.predictionInjection.predictionInjectCount=c.maxPoints;
BI.predictionInjection.candidatePolicy='surrogate_direct';
BI.predictionInjection.startGeneration=c.warmup;
BI.predictionInjection.sampleCount=c.maxTraining;
file=fullfile(out,sprintf('SMD%d_I10_run%02d.mat',s,r));
if isfile(file)
    previous=load(file,'BI','meta');assert(isequaln(previous.BI,BI) && previous.meta.seed==seed);
    return
end
rng(seed,'twister');timer=tic;ins=BLCMAES(BI);seconds=toc(timer);
meta=struct('smd',s,'run',r,'seed',seed,'variant',"I10",'seconds',seconds);
g=ins.predictionInjectionLog;h=g(end).next_prediction_model.finalTree;
assert(all([g.consistency_passed]) && all([g.population_size]==8) && all([g.injected_count]<=c.maxPoints));
assert(ins.UFEs==8*numel(g)+nnz([g.population_refinement_upper_evaluated])+nnz([g.external_refinement_upper_evaluated]));
assert(ins.LFEs==sum(arrayfun(@(e)sum(e.raw_LFE)+e.refinement_LFE,g)));
assert(numel(h.UF)==8*numel(g)+nnz([g.external_refinement_upper_evaluated]));
assert(all(h.valid) && all(h.region>0) && isequal(sort(vertcat(h.nodes.ids)),(1:numel(h.UF))'));
k=min(numel(g),c.warmup);
assert(isequaln(ins.record(1:k),baseline.ins.record(1:k)));
for t=1:numel(g)
    e=g(t);m=e.next_prediction_model;
    assert(m.nextActive<=2*c.maxPoints && all(m.splits(:,5:6)>=c.minSamples,'all'));
    if t>=k && ~isempty(m.leaves)
        for z=m.leaves
            b=h.nodes(z.id);
            if z.valid,assert(all(z.x>b.lb & z.x<b.ub));end
            if z.paused,assert(~z.selected && isempty(z.model) && isempty(z.decision));end
            if ~isempty(z.decision),assert(z.selected);end
        end
    end
    if t<=k
        b=baseline.ins.predictionInjectionLog(t);
        assert(e.injected_count==0 && isequal(e.joint_for_cma_update,b.joint_for_cma_update));
    else
        prev=g(t-1).next_prediction_model;
        assert(prev.nextActive==m.active && isequal(prev.points,e.upper_entering_lower_search(e.injected_indices,:)));
        for j=2:size(prev.points,1)
            assert(keepCooperativeRbfPoint(prev.points(1:j-1,:),prev.points(j,:),max(prev.scale,eps),c.dedup));
        end
    end
end
tmp=[tempname(out) '.mat'];save(tmp,'ins','BI','meta','-v7');movefile(tmp,file);
fprintf('SMD%d/%02d I10: %d points, %d UFE, %d LFE\n',s,r,sum([g.injected_count]),ins.UFEs,ins.LFEs);
end
