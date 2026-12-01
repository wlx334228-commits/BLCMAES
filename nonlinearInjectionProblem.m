function BI=nonlinearInjectionProblem(smd,seed,id)
% Same original budgets and termination checks as the P1 injection study.
BI=getBLOPinfo('SMD',smd,5);
BI.UmaxFEs=2500; BI.UmaxImprFEs=350; BI.LmaxFEs=250; BI.LmaxImprFEs=25;
BI.enablePredictionCorrection=false; BI.predictionCorrection=struct('logEnabled',false);
BI.enableIndividualPredictionCorrection=false;
BI.individualPredictionCorrection=struct('mode','A0','logEnabled',false);
models={'quadratic','quadratic','rbf','kriging','rbf','kriging'}; limits=[0 1 1 1 3 3];
policy='direct_plus_auxiliary'; if id>=2, policy='surrogate_direct'; end
k=limits(id+1); BI.measureSurrogateRuntime=true;
BI.predictionInjection=struct('mode',sprintf('K%d',k),'predictionInjectCount',k, ...
    'candidatePolicy',policy,'predictionModelType',models{id+1}, ...
    'sampleCount',40,'startGeneration',10,'historyGenerations',10, ...
    'logEnabled',true,'consistencyCheckEnabled',true,'randomSeed',seed);
end
