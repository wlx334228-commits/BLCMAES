function model=fitInjectionSurrogateFromArchive(history,reference,generation,BI,options)
% Adapter for the existing true-evaluation archive and pending t+1 prediction.
model=struct('modelType',options.predictionModelType,'valid',false,'reason','warmup', ...
    'x_pred',NaN(size(reference)),'selectedSamples',zeros(0,size(history,2)));
if generation<options.startGeneration, return; end
eligible=history(:,1)<=generation;
if ~options.useAllHistory
    eligible=eligible & history(:,1)>generation-options.historyGenerations;
end
archive=history(eligible,:);
if isfield(BI,'rbfCooperation')
    seed=mod(options.randomSeed+104729*generation,2^32-1);
    model=generateCooperativeRbf(archive,reference,BI.u_lb,BI.u_ub, ...
        options.sampleCount,seed,BI.rbfCooperation.strategies,BI.rbfCooperation.limits);
    return
end
strategy='S1'; study=isfield(BI,'rbfHistorySelection');
if study, strategy=BI.rbfHistorySelection; timer=tic; end
if startsWith(strategy,'F')
    assert(options.sampleCount==40 && options.historyGenerations==10);
    [X,UF,selection]=selectGenerationHistory(archive,reference,generation,strategy,options.randomSeed);
    if isempty(UF),model.reason=selection.reason;return;end
else
[X,UF,selection]=selectSurrogateHistorySamples(archive(:,3:end-1),archive(:,end), ...
    reference,1,options.sampleCount,strategy,archive(:,1:2));
if isempty(UF), model.reason='insufficient_samples'; return; end
end
scale=selection.physical_distance_max;
if study
    [found,idx]=ismember(selection.pool_ids(1:options.sampleCount,:),archive(:,1:2),'rows');
    assert(all(found));
    scale=max(vecnorm(archive(idx,3:end-1)-reference,2,2));
    commonFScale=std(archive(idx,end));
    selectionSeconds=toc(timer);
end
region=struct('scale',scale,'radius',1, ...
    'lower',BI.u_lb,'upper',BI.u_ub);
seed=options.randomSeed;
if isnan(seed), seed=0; end
context=struct();
if isfield(BI,'rbfStartStrategy') && strcmp(BI.rbfStartStrategy,'historical_means')
    assert(strcmp(options.predictionModelType,'rbf') && options.predictionInjectCount==1);
    assert(size(BI.upperMeanHistory,1)==generation && isequal(BI.upperMeanHistory(end,:),reference));
    context=struct('strategy',"historical_means",'meanHistory',BI.upperMeanHistory);
elseif isfield(BI,'rbfStartStrategy')
    current=archive(archive(:,1)==generation & archive(:,2)<=8,:);
    [~,i]=max(current(:,end)); [~,j]=max(UF);
    context=struct('strategy',BI.rbfStartStrategy,'populationBest',current(i,3:end-1), ...
        'trainingBest',X(j,:),'reference',reference,'scale',region.scale);
end
if study, context.saveResponse=true; end
model=generateNonlinearInjectionCandidates(X,UF,reference,region,options.predictionModelType, ...
    options.predictionInjectCount,mod(seed+104729*generation,2^32-1),context);
if study
    model.selection=selection;
    model.historySelectionSeconds=selectionSeconds;
    model.commonFScale=commonFScale;
end
model.selectedSamples=archive(selection.source_indices,:);
end
