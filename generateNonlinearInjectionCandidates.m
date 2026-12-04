function out=generateNonlinearInjectionCandidates(X,UF,reference,region,kind,limit,seed,context)
% One fit, one shared coarse screen, five constrained gradient descents.
% The caller supplies the physical bounds and the original S1 normalization.
% The only objective available here is the fitted surrogate.
p=krigingTaylorOptions;
d=numel(reference); radius=region.radius; scale=region.scale;
dedupRadius=.01; % one percent of the S1 sample radius in normalized coordinates
out=struct('modelType',kind,'valid',false,'fitValid',false,'reason','insufficient_samples', ...
    'x_pred',NaN(1,d),'predictedUF',NaN,'points',zeros(0,d),'valuesF',[], ...
    'fitSeconds',0,'searchSeconds',0,'surrogateEvaluations',0,'starts',[], ...
    'acceptedStarts',[],'distinctCount',0,'scale',scale,'reference',reference, ...
    'seed',seed,'mergedPairs',0,'convergedPairs',0,'dedupRadius',dedupRadius);
if size(X,1)~=p.sampleCount || ~all(isfinite([X(:);UF(:)])), return; end
if ~isfinite(scale)||scale<=p.minScaleRelative*max(1,norm(reference))
    out.reason='degenerate_coordinate_scale'; return;
end
if std(UF)<=eps(max(1,max(abs(UF)))), out.reason='degenerate_response_scale'; return; end
if nargin<8, context=struct(); end
record=isfield(context,'saveResponse') && context.saveResponse;
clock=tic; m=fitInjectionResponse(X,UF,reference,scale,kind,seed,record); out.fitSeconds=toc(clock);
if record, out.response=m; end
out.fitValid=m.valid;
if ~m.valid, out.reason=m.reason; return; end
poolClock=tic;
lo=(region.lower-reference)/scale; hi=(region.upper-reference)/scale;
if isfield(context,'sharedPool')
    pool=context.sharedPool;
else
    pool=rbfStartCandidatePool(d,lo,hi,radius,p.candidateCount,seed);
end
values=nonlinearInjectionResponse(m,pool); poolSeconds=toc(poolClock);
context.limit=limit;
out=searchInjectionResponse(out,m,region,p,pool,values,poolSeconds,context);
end
