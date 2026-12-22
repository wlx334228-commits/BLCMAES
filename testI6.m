function testI6()
% Deterministic tree tests, no objective function evaluations.
addpath(fullfile(fileparts(mfilename('fullpath')),'BLEA_D'));
dims=[5 10 20];minimum=[20 32 99];caps=[40 100 300];
before=rng;
for j=1:3
    [BI,p]=treeInjectionProblem(dims(j),1,1);
    opt=predictionInjectionOptions(BI); c=i6Config(p);
    assert(c.minTraining==minimum(j) && c.maxTraining==caps(j));
    assert(c.minChild==minimum(j) && c.minParent==2*minimum(j));
    n=p.populationSize;mu=n/2;d=p.upperDim;
    x=zeros(n,d);x(1:mu,1)=-1;x(mu+1:end,1)=1;
    e=sample(x,[ones(mu,1);zeros(mu,1)]);
    tree=[];
    first=max(c.warmup,ceil(c.minParent/n));
    for t=1:first
        [tree,m]=updateI2Tree(tree,e,zeros(1,d),t,BI.u_lb,BI.u_ub,c,opt);
        assert(tree.nodes(1).quality==.5 && tree.nodes(1).potential);
        if t<first,assert(isempty(m.splits));end
        if t>=c.warmup && t<first
            assert(m.leaves.attempted && m.leaves.sampleCount==t*n);
        end
    end
    assert(size(m.splits,1)==1 && all(m.splits(1,5:6)==mu*first));
    assert(isequal(tree.label(:)>0,repmat((1:n)'<=mu,first,1)));
    % Even after the parent qualifies, reject its only cut when one side is too small.
    x(:,1)=1;x(1,1)=-1;tree=[];
    e=sample(x,e.population_UF);
    for t=1:first
        [tree,m]=updateI2Tree(tree,e,zeros(1,d),t,BI.u_lb,BI.u_ub,c,opt);
    end
    assert(isempty(m.splits) && m.leaves.attempted && m.leaves.sampleCount==min(t*n,c.maxTraining));
end

% A strict quadratic maximum across the split: use only left-side samples
% to fit the model, then inject the maximum on the right, without projection.
[BI,p]=treeInjectionProblem(5,1,1);c=i6Config(p);
BI.i2=c; BI.predictionInjection.candidatePolicy='surrogate_direct';
BI.predictionInjection.predictionInjectCount=2;BI.predictionInjection.mode='K2';
opt=predictionInjectionOptions(BI);
goal=[.25 0];
m=crossFixture(goal,c,opt);
assert(m.valid && isequal(m.regions,2) && isequal(m.destinationRegions,3));
assert(norm(m.points-goal)<1e-9);
assert(all(m.leaves(1).model.selectedSamples(:,3)<0));
CMA=struct('xmean',zeros(1,5),'C',eye(5),'sigma',1,'B',eye(5),'D',ones(1,5), ...
    'pc',zeros(1,5),'ps',zeros(1,5),'invsqrtC',eye(5),'lambda',8,'mu',4);
state=initializePredictionInjectionState(BI,opt);
state.pending=struct('valid',true,'x_pred',m.x_pred,'source_generation',10,'model',m);
[upper,~,entry]=applyPredictionInjection(CMA,zeros(8,2),zeros(8,3),11,BI,opt,state);
assert(entry.tree_parent_count==4 && entry.injected_count==1 && isequal(upper(8,:),m.points));
assert(all(upper(1:7,:)==0,'all'));
m=crossFixture([.25 6],c,opt);
assert(~m.valid && strcmp(m.leaves(1).reason,'outside_problem'));
c.allowCrossLeaf=false;
m=crossFixture(goal,c,opt);
assert(~m.valid && strcmp(m.leaves(1).reason,'outside_leaf'));
assert(isequal(before,rng));
disp('I6 checks passed: labels, parent/child minima, cross-leaf injection, bounds and RNG.');
end

function m=crossFixture(goal,c,opt)
tree=[]; stream=RandStream('mt19937ar','Seed',91);
for t=1:10
    left=rand(stream,4,2).*[.5 .6]-[1 .3];
    x=[left; -left(:,1) -3+left(:,2)];
    e=sample(x,-sum((x-goal).^2,2));
    [tree,m]=updateI2Tree(tree,e,[0 0],t,[-5 -5],[5 5],c,opt);
end
assert(m.splits(1,2)==1);
end

function e=sample(x,uf)
n=size(x,1);[~,order]=sort(-uf);rank=zeros(n,1);rank(order)=1:n;
e=struct('joint_for_cma_update',[x zeros(n,3)],'population_UF',uf, ...
    'population_fit',uf,'fitness_rank',rank,'tree_parent_count',n/2, ...
    'source_labels',{repmat({'normal'},n,1)});
end
