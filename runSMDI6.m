function out=runSMDI6(dims,problems,runs,workers)
% runSMDI6([5 10 20],1,1) runs SMD1 seed 1 at each total dimension.
% runSMDI6() runs I6 only, SMD1-8, 20 seeds each. Existing I2 data stay separate.
if nargin<1,dims=[5 10 20];end
if nargin<2,problems=1:8;end
if nargin<3,runs=1:20;end
if nargin<4,workers=0;end
assert(~isempty(dims) && all(ismember(dims,[5 10 20])));
validateattributes(problems,{'numeric'},{'integer','vector','nonempty','>=',1,'<=',8});
validateattributes(runs,{'numeric'},{'integer','vector','nonempty','>=',1,'<=',20});
root=fileparts(mfilename('fullpath'));addpath(fullfile(root,'BLEA_D'));
out=fullfile(root,'results_i6');
if ~isfolder(out),mkdir(out);end
[R,S,D]=ndgrid(unique(runs),unique(problems),unique(dims));
if workers>1
    if isempty(gcp('nocreate')),parpool('Processes',workers);end
    parfor i=1:numel(R),one(out,D(i),S(i),R(i));end
else
    for i=1:numel(R),one(out,D(i),S(i),R(i));end
end
end

function one(out,d,s,r)
seed=20*(s-1)+r;
[BI,p]=treeInjectionProblem(d,s,seed);
c=i6Config(p);
BI.i2=c; % Shared tree implementation; the saved variant is I6.
BI.predictionInjection.mode=sprintf('K%d',c.maxPoints);
BI.predictionInjection.predictionInjectCount=c.maxPoints;
BI.predictionInjection.candidatePolicy='surrogate_direct';
stem=fullfile(out,sprintf('D%d_SMD%d_run%02d_I6',d,s,r));
file=[stem '.mat'];cached=isfile(file);
if cached
    prev=load(file,'BI','meta','ins');
    assert(isequaln(prev.BI,BI) && prev.meta.seed==seed && prev.meta.variant=="I6");
    meta=prev.meta;ins=prev.ins;clear prev
else
    rng(seed,'twister');timer=tic;ins=BLCMAES(BI);
    meta=struct('smd',s,'run',r,'seed',seed,'variant',"I6",'seconds',toc(timer));
end
g=ins.predictionInjectionLog;N=numel(g);n=p.populationSize;
tree=g(end).next_prediction_model.finalTree;
assert(all([g.consistency_passed]) && all([g.population_size]==n) && all([g.injected_count]<=c.maxPoints));
assert(ins.UFEs==n*N+nnz([g.population_refinement_upper_evaluated])+nnz([g.external_refinement_upper_evaluated]));
assert(ins.LFEs==sum(arrayfun(@(e)sum(e.raw_LFE)+e.refinement_LFE,g)));
assert(numel(tree.UF)==n*N && all(tree.valid) && all(tree.region>0));
G=zeros(N,15);reasons=strings(N,1);
points=zeros(c.maxPoints*N,9);np=0;
for t=1:N
    e=g(t);m=e.next_prediction_model;idx=e.injected_indices;
    ids=(t-1)*n+(1:n);
    labels=logical(tree.label(ids));
    assert(isequal(labels,e.fitness_rank(:)<=e.tree_parent_count));
    if e.mean_update_applied
        assert(isequal(find(labels),sort(e.selected_parent_indices(:))));
    end
    assert(all(m.splits(:,5:6)>=c.minChild,'all') && all(m.splits(:,7)>=c.minParent));
    uf=ins.record(t).UF;lf=ins.record(t).LF;
    if t==N,uf=ins.UF;lf=ins.LF;end
    G(t,1:10)=[t e.UFE e.LFE_total abs(uf-BI.u_fopt) abs(lf-BI.l_fopt) ...
        e.injected_count e.mean_update_applied e.direct_parent_count nnz([m.nodes.axis]==0) size(m.splits,1)];
    if t>=c.warmup && t<N
        L=m.leaves;
        assert(all([L([L.attempted]).sampleCount]>=c.minTraining));
        G(t,11:14)=[sum([L.attempted]) sum([L.fit]) sum([L.valid]) size(m.points,1)];
        reasons(t)=strjoin(string({L.reason}),'|');
    end
    if t<=c.warmup
        assert(isempty(idx));continue
    end
    prev=g(t-1).next_prediction_model;
    assert(isequal(prev.points,e.upper_entering_lower_search(idx,:)));
    G(t,15)=nnz(prev.regions~=prev.destinationRegions);
    for h=1:numel(idx)
        slot=idx(h);src=prev.regions(h);dst=prev.destinationRegions(h);
        leaf=prev.leaves([prev.leaves.id]==src);
        assert(leaf.selected && isequal(leaf.model.x_pred,prev.points(h,:)));
        selected=NaN;
        if e.mean_update_applied,selected=ismember(slot,e.selected_parent_indices);end
        np=np+1;
        points(np,:)=[t slot src dst src~=dst leaf.model.predictedUF e.population_UF(slot) e.fitness_rank(slot) selected];
    end
end
assert(G(end,2)==ins.UFEs && G(end,3)==ins.LFEs && np==sum(G(:,6)));
if ~cached
    tmp=[tempname(out) '.mat'];save(tmp,'ins','BI','meta','-v7');movefile(tmp,file);
end
info=table(d,s,r,seed,"I6",'VariableNames',{'dimension','SMD','run','seed','variant'});
T=array2table(G,'VariableNames',{'generation','UFE','LFE','upper_error','lower_error','injected', ...
    'updated','parents','leaves','splits','attempts','fits','valid','retained','cross_leaf_injected'});
T.reasons=reasons;
writetable([info(ones(N,1),:) T],[stem '_generations.csv']);
P=array2table(points(1:np,:),'VariableNames',{'generation','slot','source_leaf','destination_leaf', ...
    'cross_leaf','predicted_UF','UF','rank','parent'});
writetable([info(ones(np,1),:) P],[stem '_points.csv']);
A=table(G(end,4),G(end,5),ins.UFEs,ins.LFEs,ins.UFEs+ins.LFEs,meta.seconds, ...
    string(g(end).termination_reason),G(end,4)<BI.u_ftol,G(end,5)<BI.l_ftol,N,np,sum(G(:,15)),sum(G(:,8)), ...
    'VariableNames',{'upper_error','lower_error','UFE','LFE','TFE','runtime_seconds','termination', ...
    'upper_ok','lower_ok','generations','injected','cross_leaf_injected','parents'});
writetable([info A],[stem '_run.csv']);
fprintf('D%d SMD%d run%02d I6: %d points (%d cross-leaf), %d UFE, %d LFE\n', ...
    d,s,r,np,sum(G(:,15)),ins.UFEs,ins.LFEs);
end
