function prepared=prepareSurrogateSelectionState(event,next,baseline,options,seed)
%PREPARESURROGATESELECTIONSTATE Freeze S1 geometry, pool and response units.
H=event.history; reference=baseline.shared.mean; scale=baseline.shared.scale;
assert(size(H,2)==5&&numel(reference)==2);
p=options; p.minScaleRelative=1e-12;
ids={'QP-Original','QP-Local','RBF-S1','RBF-S2','RBF-S3','RBF-S4', ...
    'GPR-S1','GPR-S2','GPR-S3','GPR-S4'};
models=repmat(baseline.models(1),10,1); shareds=repmat({baseline.shared},10,1);
models([1 2 3 7])=baseline.models;
for i=1:10, models(i).id=ids{i}; end
selectionRows=struct([]); selectedHistories=cell(4,1);
poolSeed=baseline.poolSeed;
selectionScale=scale;
if ~isfinite(selectionScale)||selectionScale<=0, selectionScale=1; end % failure bookkeeping only
for strategy=1:4
    clock=tic;
    [~,~,info]=selectSurrogateHistorySamples(H(:,3:4),H(:,5),reference, ...
        struct('scale',selectionScale),options.sampleCount,sprintf('S%d',strategy),H(:,1:2));
    info.selection_seconds=toc(clock);
    info.normalization_valid=isfinite(scale)&&scale>0;
    if isempty(selectionRows), selectionRows=info; else, selectionRows(end+1,1)=info; end %#ok<AGROW>
    samples=H(info.source_indices,:); selectedHistories{strategy}=samples;
    if strategy==1
        assert(isequal(samples,baseline.shared.selectedSamples),'S1 selection differs from the previous experiment.');
        continue;
    end
    region=baseline.region; region.selectedSamples=samples;
    region.normalizationScale=scale;
    region.FMean=-baseline.shared.yMean; region.FScale=baseline.shared.yScale;
    region.candidateZ=baseline.shared.candidateZ;
    region.boundaryReference=next.normalPopulation(end).UX;
    [group,shared]=predictFixedRegionSurrogates(samples(:,3:4),samples(:,5), ...
        reference,region,p,poolSeed,baseline.legacyQP);
    locations=[2+strategy,6+strategy];
    models(locations)=group(3:4);
    for j=1:2
        models(locations(j)).id=ids{locations(j)};
        shareds{locations(j)}=shared;
    end
end
prepared=struct('models',models,'modelShared',{shareds},'selection',selectionRows, ...
    'selectedHistories',{selectedHistories},'seed',seed,'poolSeed',poolSeed, ...
    'normalizationScale',scale,'reference',reference, ...
    'FMean',-baseline.shared.yMean,'FScale',baseline.shared.yScale);
end
