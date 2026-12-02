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
[X,UF,selection]=selectSurrogateHistorySamples(archive(:,3:end-1),archive(:,end), ...
    reference,1,options.sampleCount,'S1',archive(:,1:2));
if isempty(UF), model.reason='insufficient_samples'; return; end
region=struct('scale',selection.physical_distance_max,'radius',1, ...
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
model=generateNonlinearInjectionCandidates(X,UF,reference,region,options.predictionModelType, ...
    options.predictionInjectCount,mod(seed+104729*generation,2^32-1),context);
model.selectedSamples=archive(selection.source_indices,:);
end
