function testHistoricalMeanInjection
region=struct('lower',[-1,-1],'upper',[.8,1],'radius',1);
X=[1 1; .25 0; .25 0; .251 0; .9 0; NaN 0; 0 0];
[z,g,s]=selectHistoricalMeanStarts(X,[0 0],1,region);
assert(isequal(g,[2;4;7]) && isequal(z,X(g,:)));
assert(isequal(s,["outside";"used";"duplicate";"used";"outside";"nonfinite";"used"]));
[z,g]=selectHistoricalMeanStarts(X(1,:),[0 0],1,region);
assert(isempty(z) && isempty(g));
% A feasible singleton must still descend. No candidate-pool substitution on failure.
[x,y]=meshgrid(linspace(-.5,.5,8),linspace(-.5,.5,5));
train=[x(:),y(:)]; UF=-sum((train-[.1,-.1]).^2,2); region.scale=1;
ctx=struct('strategy',"historical_means",'meanHistory',[2 0;0 0]);
before=rng;
one=generateNonlinearInjectionCandidates(train,UF,[0 0],region,'rbf',1,123,ctx);
assert(numel(one.starts)==1 && isequal(one.meanStartGenerations,2));
assert(one.valid && size(one.points,1)==1 && one.surrogateEvaluations==200+one.starts.evaluations);
ctx.meanHistory=[2 0];
none=generateNonlinearInjectionCandidates(train,UF,[0 0],region,'rbf',1,123,ctx);
assert(~none.valid && isempty(none.points) && isempty(none.starts) && isequal(rng,before));
end
