function options=standaloneSurrogateQualityOptions(totalDim,settings)
%STANDALONESURROGATEQUALITYOPTIONS Separate QP/RBF/GPR side experiment.
if nargin<1||isempty(totalDim), totalDim=5; end
if nargin<2, settings=struct(); end
switch totalDim
    case 5
        profile=[2 3 40 2500 350 250 25]; useAll=false; legacyRadius=Inf;
    case 10
        profile=[5 5 100 3500 500 350 35]; useAll=true; legacyRadius=10;
    case 20
        profile=[10 10 300 5000 750 500 50]; useAll=true; legacyRadius=10;
    otherwise, error('Only totalDim=5,10,20 are supported.');
end
options=struct('version',1,'totalDim',totalDim,'DU',profile(1),'DL',profile(2), ...
    'sampleCount',profile(3),'historyGenerations',10,'startGeneration',10, ...
    'useAllHistory',useAll,'UmaxFEs',profile(4),'UmaxImprFEs',profile(5), ...
    'LmaxFEs',profile(6),'LmaxImprFEs',profile(7), ...
    'maxPredictionNormalizedDistance',legacyRadius, ...
    'regionMode','local_ball','localRadius',1,'candidateCount',200, ...
    'startCount',5,'minStartSeparation',.05,'ridgeRelative',1e-6, ...
    'maxIterations',60,'maxFunctionEvaluations',250,'gpMaxIterations',60, ...
    'duplicateTolerance',1e-9,'verifyMainTrajectory',true);
editable={'regionMode','maxIterations','maxFunctionEvaluations','gpMaxIterations'};
for name=fieldnames(settings)'
    assert(ismember(name{1},editable),'Unknown or fixed experiment parameter: %s',name{1});
    options.(name{1})=settings.(name{1});
end
options.regionMode=validatestring(options.regionMode,{'local_ball','legacy_bounds'});
if strcmp(options.regionMode,'legacy_bounds'), options.localRadius=legacyRadius; end
end
