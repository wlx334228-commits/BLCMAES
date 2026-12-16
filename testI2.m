function testI2()
% Deterministic two-basin fixture. Check splitting, reactivation and signs.
addpath(fullfile(fileparts(mfilename('fullpath')),'BLEA_D'));
BI=nonlinearInjectionProblem(1,1,1); opt=predictionInjectionOptions(BI);
c=i2Config();lo=[-5 -5];hi=[5 5];tree=[];
stream=RandStream('mt19937ar','Seed',991);
before=rng;
for t=1:20
    x=rand(stream,8,2)-.5;
    x(:,1)=x(:,1)+[-2;-2;-2;-2;2;2;2;2];
    if t<=10
        % Balanced labels along each within-basin axis force the known split.
        corners=[-1 -1;1 1;-1 1;1 -1]*.25;
        x=[corners-[3 0];corners+[3 0]];
    else
        x(5:8,:)=[-x(1:4,1),x(1:4,2)];
    end
    uf=-(abs(x(:,1))-2).^2-x(:,2).^2;
    if t<=10
        uf=[1;1;0;0;-ones(4,1)];
    end
    [~,idx]=sort(-uf);rank=zeros(8,1);rank(idx)=1:8;
    e=struct('joint_for_cma_update',[x zeros(8,3)],'population_UF',uf, ...
        'population_fit',uf,'fitness_rank',rank,'source_labels',{repmat({'normal'},8,1)});
    [tree,m]=updateI2Tree(tree,e,[0 0],t,lo,hi,c,opt);
    if t<10,assert(numel(tree.nodes)==1 && ~m.valid);end
    if t==10
        assert(size(m.splits,1)==1 && m.splits(1,2)==1 && abs(m.splits(1,4)-.125)<1e-12);
        assert(numel(tree.nodes)==3 && ~tree.nodes(3).potential);
        boundary=tree.nodes(1).cut;
        c.maxDepth=1; % Isolate reactivation from subsequent deeper splits.
    end
    if t>10,assert(tree.nodes(1).cut==boundary);end
end
assert(isequal(before,rng) && all([tree.nodes(2:3).potential]));

assert(size(m.points,1)==2 && numel(unique(m.regions))==2);
assert(all(abs(abs(m.points(:,1))-2)<1e-10) && all(abs(m.points(:,2))<1e-10));
% Exercise the production replacement path with two points and no real evaluation.
BI.i2=i2Config();
BI.predictionInjection.candidatePolicy='surrogate_direct';
BI.predictionInjection.predictionInjectCount=2;BI.predictionInjection.mode='K2';
opt=predictionInjectionOptions(BI);
state=initializePredictionInjectionState(BI,opt);
state.pending=struct('valid',true,'x_pred',m.x_pred,'source_generation',20,'model',m);
CMA=struct('xmean',zeros(1,5),'C',eye(5),'sigma',1,'B',eye(5),'D',ones(1,5), ...
    'pc',zeros(1,5),'ps',zeros(1,5),'invsqrtC',eye(5),'lambda',8,'mu',4);
[upper,~,entry]=applyPredictionInjection(CMA,zeros(8,2),zeros(8,3),21,BI,opt,state);
assert(entry.injected_count==2 && isequal(upper([8 7],:),m.points) && all(upper(1:6,:)==0,'all'));
assert(all(tree.region(tree.X(:,1)<=boundary)==2) && all(tree.region(tree.X(:,1)>boundary)==3));
% A pure tie in every coordinate has no legal split. Check retry cadence.
tree=[];c=i2Config();e.joint_for_cma_update(:)=0;
for t=1:11
    [tree,m]=updateI2Tree(tree,e,[0 0],t,lo,hi,c,opt);
    if t>=10,assert(tree.nodes(1).lastCheck==8*t && ~m.valid && numel(tree.nodes)==1);end
end
disp('I2 tree checks passed');
end
