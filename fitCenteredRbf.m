function out=fitCenteredRbf(history,mu,best,t,BI,opts)
% The original single-region fitter uses a private stream keyed by seed and t.
% Replaying that stream pairs normalized draws before region-specific rejection.
dual=BI.centerStudy=="E2";
opts.predictionInjectCount=2-dual;
opts.mode=sprintf('K%d',opts.predictionInjectCount);
if dual
    first=fitInjectionSurrogateFromArchive(history,mu,t,BI,opts);
    second=fitInjectionSurrogateFromArchive(history,best,t,BI,opts);
    models={first,second};
else
    models={fitInjectionSurrogateFromArchive(history,best,t,BI,opts)};
end
out=struct('modelType','rbf','valid',false,'fitValid',false,'reason','no_valid_endpoint', ...
    'x_pred',nan(size(mu)),'predictedUF',NaN,'points',zeros(0,numel(mu)),'valuesF',[], ...
    'fitSeconds',0,'searchSeconds',0,'surrogateEvaluations',0,'starts',[], ...
    'acceptedStarts',[],'distinctCount',0,'mergedPairs',0,'convergedPairs',0, ...
    'reference',mu,'bestCenter',best,'scale',NaN,'componentIndex',[],'componentRank',[], ...
    'components',{models});
for c=1:numel(models)
    b=models{c};
    if ~isfield(b,'points'),out.reason=b.reason;continue;end
    if c==1,out.scale=b.scale;end
    offset=numel(out.starts);
    if ~isempty(b.starts),out.starts=[out.starts,b.starts];end
    out.fitValid=out.fitValid||b.fitValid;
    for key=["fitSeconds","searchSeconds","surrogateEvaluations","mergedPairs","convergedPairs"]
        out.(key)=out.(key)+b.(key);
    end
    for j=1:size(b.points,1)
        if dual && ~isempty(out.points) && ~keepCooperativeRbfPoint(out.points,b.points(j,:),out.scale,.01)
            continue
        end
        out.points(end+1,:)=b.points(j,:);
        out.valuesF(end+1,1)=b.valuesF(j);
        out.componentIndex(end+1)=c;
        out.componentRank(end+1)=j;
        out.acceptedStarts(end+1)=offset+b.acceptedStarts(j);
    end
end
out.distinctCount=size(out.points,1);out.valid=out.distinctCount>0;
if out.valid
    out.x_pred=out.points(1,:);out.predictedUF=-out.valuesF(1);out.reason='valid';
end
end
