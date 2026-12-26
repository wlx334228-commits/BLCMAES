function testI10()
assert(i10BestAxis([.15 .32;.08 .21]*-1)==2);
assert(i10BestAxis([100 NaN;1 2])==2);
assert(i10BestAxis([2 1;2 1.5])==2);
assert(i10BestAxis([NaN -1;-3 NaN])==1);
assert(i10BestAxis(nan(2))==0);
addpath(fullfile(fileparts(mfilename('fullpath')),'BLEA_D'));
opt=predictionInjectionOptions(nonlinearInjectionProblem(1,1,1));c=i7Config();
before=rng;stream=RandStream('mt19937ar','Seed',123);
x=rand(stream,40,2);x=[x;-x];lo=[-2 -2];hi=-lo;
e=struct('joint_for_cma_update',x,'population_UF',-sum(x.^2,2), ...
    'source_labels',{repmat({'normal'},80,1)});
[h,m]=updateI10Regions([],e,[],[0 0],10,lo,hi,c,opt);
assert(m.valid && m.trialFits==4 && numel(h.UF)==80);
% Exercise the count gate independently of the fitted stationary point.
h.UF=-sum((abs(x)-.5).^2,2);
h.nodes=h.nodes(1);h.nodes.active=true;h.nodes.ids=(1:80)';
h.nodes.axis=0;h.nodes.lastFitCount=80;
empty=struct('joint_for_cma_update',zeros(0,2),'population_UF',zeros(0,1),'source_labels',{{}});
[~,m]=updateI10Regions(h,empty,[],[0 0],11,lo,hi,c,opt);
assert(m.leaves.paused && ~m.valid && m.trialFits==0);
[~,m]=updateI10Regions(h,e,[],[0 0],12,lo,hi,c,opt);
assert(~m.leaves.paused && m.leaves.sampleCount==40);
h.UF=e.population_UF;
[q,~,ok]=i10Fit(h,(1:80)',[0 0],10,lo,hi,c,opt);
assert(ok);
[~,~,ok]=i10Fit(h,(1:80)',[0 0],10,q.x_pred,hi,c,opt);
assert(~ok && isequal(before,rng));
disp('I10 tests passed');
end
