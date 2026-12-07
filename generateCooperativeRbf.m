function out=generateCooperativeRbf(archive,ref,lb,ub,K,seed,strategies,limits)
% One local region and random screen shared by all component models.
assert(numel(strategies)==numel(limits) && all(limits>=1 & limits==floor(limits)));
p=krigingTaylorOptions; dim=numel(ref);
out=struct('modelType','rbf','valid',false,'fitValid',false,'reason','insufficient_samples', ...
    'x_pred',nan(size(ref)),'predictedUF',NaN,'points',zeros(0,dim),'valuesF',[], ...
    'fitSeconds',0,'searchSeconds',0,'surrogateEvaluations',0,'starts',[], ...
    'acceptedStarts',[],'distinctCount',0,'mergedPairs',0,'convergedPairs',0, ...
    'reference',ref,'scale',NaN,'seed',seed,'componentIndex',[],'componentRank',[], ...
    'components',{{}},'sharedPool',[]);
X=archive(:,3:end-1);UF=archive(:,end);ids=archive(:,1:2);
clock=tic;
[~,~,base]=selectSurrogateHistorySamples(X,UF,ref,1,K,'S1',ids);
commonTime=toc(clock);
if base.selected_count<K,return;end
scale=base.physical_distance_max;out.scale=scale;
if scale<=p.minScaleRelative*max(1,norm(ref)),out.reason='degenerate_coordinate_scale';return;end
[found,poolIds]=ismember(base.pool_ids,ids,'rows');assert(all(found));
region=struct('scale',scale,'radius',1,'lower',lb,'upper',ub);
clock=tic;
pool=rbfStartCandidatePool(dim,(lb-ref)/scale,(ub-ref)/scale,1,p.candidateCount,seed);
out.sharedPool=pool;out.sharedPoolSeconds=toc(clock);
out.searchSeconds=out.sharedPoolSeconds;
context=struct('strategy',"B1",'sharedPool',pool,'saveResponse',true);
for k=1:numel(strategies)
    if strcmp(strategies(k),'S1')
        selected=base.source_indices; selectionTime=commonTime;
    else
        clock=tic;
        [~,~,sel]=selectSurrogateHistorySamples(X(poolIds,:),UF(poolIds),ref,1,K,strategies(k),ids(poolIds,:));
        selected=poolIds(sel.source_indices); selectionTime=toc(clock);
    end
    m=generateNonlinearInjectionCandidates(X(selected,:),UF(selected),ref,region,'rbf',limits(k),seed,context);
    m.selectedSamples=archive(selected,:);m.strategy=strategies(k);m.historySelectionSeconds=selectionTime;
    out.components{k}=m;offset=numel(out.starts);
    if ~isempty(m.starts),out.starts=[out.starts,m.starts];end
    out.fitValid=out.fitValid||m.fitValid;
    out.fitSeconds=out.fitSeconds+m.fitSeconds;out.searchSeconds=out.searchSeconds+m.searchSeconds;
    out.surrogateEvaluations=out.surrogateEvaluations+m.surrogateEvaluations;
    out.mergedPairs=out.mergedPairs+m.mergedPairs;out.convergedPairs=out.convergedPairs+m.convergedPairs;
    for j=1:size(m.points,1)
        if keepCooperativeRbfPoint(out.points,m.points(j,:),scale,m.dedupRadius)
            out.points(end+1,:)=m.points(j,:);out.valuesF(end+1,1)=m.valuesF(j);
            out.acceptedStarts(end+1)=offset+m.acceptedStarts(j);out.componentIndex(end+1)=k;
            out.componentRank(end+1)=j;
        end
    end
end
out.distinctCount=size(out.points,1);out.valid=out.distinctCount>0;
out.reason='no_valid_endpoint';
if out.valid
    out.x_pred=out.points(1,:);out.predictedUF=-out.valuesF(1);out.reason='valid';
end
end
