function testI7()
% Exact cut, tie, child floor, generation delay and dedup on a known paraboloid.
c=i7Config();assert(c.minSamples==12);
X=double((1:60)'>[45 28 20]);
s=i7BalancedSplit(X,[0 0 0],-ones(1,3),ones(1,3),2*ones(1,3),12);
assert(s.axis==2 && s.left(2)==28 && s.balance(2)==.875);
s=i7BalancedSplit([X(:,2) X(:,2)],[0 0],[-1 -1],[1 1],[4 2],12);
assert(s.axis==2);
s=i7BalancedSplit(X,[0 0 0],-ones(1,3),ones(1,3),2*ones(1,3),29);
assert(~s.axis && strcmp(s.reason,'child_too_small'));
addpath(fullfile(fileparts(mfilename('fullpath')),'BLEA_D'));
opt=predictionInjectionOptions(nonlinearInjectionProblem(1,1,1));
stream=RandStream('mt19937ar','Seed',172);before=rng;h=[];
for t=1:11
    x=rand(stream,4,2);x=[x;-x];
    e=struct('population_UF',-sum(x.^2,2),'joint_for_cma_update',x, ...
        'source_labels',{repmat({'normal'},8,1)});
    [h,m]=updateI7Regions(h,e,[],[0 0],t,[-5 -5],[10 10],c,opt);
    if t<10,assert(~m.valid && m.active==1);end
    if t==10
        assert(m.active==1 && m.nextActive==2 && norm(m.points)<1e-8);
        assert(m.splits(1,2)==1 && m.splits(1,4)==80 && m.splits(1,7)==1);
    end
end
assert(m.active==2 && nnz([m.leaves.valid])==2 && size(m.points,1)==1);
assert(any(strcmp({m.leaves.splitReason},'duplicate')));
assert(isequal(before,rng));
disp('I7 balanced cuts, tie break, dedup, archive and RNG checks passed.');
end
