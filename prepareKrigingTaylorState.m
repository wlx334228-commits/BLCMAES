function prepared=prepareKrigingTaylorState(event,BI,o,seed)
%PREPAREKRIGINGTAYLORSTATE BL adapter; no next-generation argument/data.
center=event.CMA.xmean(1:BI.u_dim); H=event.history;
clock=tic;
[X,UF,selection]=selectSurrogateHistorySamples(H(:,3:BI.u_dim+2),H(:,end), ...
    center,1,o.sampleCount,'S1',H(:,1:2));
samples=H(selection.source_indices,:); selectionSeconds=toc(clock);
scale=max(vecnorm(X-center,2,2)); if isempty(scale), scale=NaN; end
norms=struct('reference',center,'scale',scale,'FMean',mean(-UF),'FScale',std(-UF));
region=struct('reference',center,'scale',scale,'radius',1,'lower',BI.u_lb,'upper',BI.u_ub);
trainSeed=mod(seed*104729+event.generation*8191+271828,2^31-2)+1;
model=fitOrdinaryGaussianKriging(X,UF,norms,o,trainSeed);
% Current fully evaluated population, not the all-time elite or future t+1.
current=event.populationAfterRefinement; [~,best]=max([current.UF]);
refs=NaN(3,BI.u_dim); refs(1,:)=center; refs(2,:)=current(best).UX;
if ~isempty(UF), [~,index]=max(UF); refs(3,:)=X(index,:); end
predictions=cell(3,1);
for j=1:3, predictions{j}=predictKrigingTaylorOnce(model,refs(j,:),region,o); end
shared=struct('selectedSamples',samples,'mean',center,'scale',scale, ...
    'yMean',-norms.FMean,'yScale',norms.FScale,'radius',1,'candidateZ',zeros(0,BI.u_dim));
prepared=struct('model',model,'predictions',{predictions},'references',refs, ...
    'selection',selection,'selectionSeconds',selectionSeconds,'shared',shared,'region',region, ...
    'referenceGeneration',event.generation,'currentBestIndex',best,'trainSeed',trainSeed);
end
