function report=testStandaloneSurrogateQuality(outputRoot)
%TESTSTANDALONESURROGATEQUALITY Direction, domain, independence and isolation.
root=fileparts(mfilename('fullpath')); addpath(root,fullfile(root,'BLEA_D'));
if nargin<1||isempty(outputRoot)
    outputRoot=fullfile(root,'results_standalone_surrogate_quality_tests',datestr(now,'yyyymmdd_HHMMSS'));
end
saved=rng; cleanup=onCleanup(@() rng(saved)); %#ok<NASGU>
options=standaloneSurrogateQualityOptions; BI=getBLOPinfo('SMD',1,5);
BI.predictionInjection=struct('sampleCount',40); p=predictionInjectionOptions(BI);
options.minScaleRelative=p.minScaleRelative;
rng(771,'twister'); X=randn(40,2)*.3; target=[.1 -.05]; UF=-sum((X-target).^2,2);
[m,shared,legacy]=fit(X,UF,zeros(1,2),BI,options,p);
assert(legacy.valid&&all([m.fitValid])&&all([m.valid]));
assert(norm(m(1).x-target)<1e-8&&isequal(m(1).x,m(2).x));
assert(size(shared.candidateZ,1)==200&&size(shared.candidateZ,2)==2);
assert(all(vecnorm(shared.candidateZ,2,2)<=1+1e-10));
for i=3:4
    assert(norm(m(i).x-target)<.15,'The predictor searched in the wrong objective direction.');
    assert(numel(m(i).startIndices)==5&&m(i).successfulStarts>0);
    assert(isequal(m(i).startZ,shared.candidateZ(m(i).startIndices,:)));
    for j=1:4, assert(all(vecnorm(m(i).startZ(j+1:end,:)-m(i).startZ(j,:),2,2)>=.05)); end
    assert(-m(i).predictedUF<=m(i).coarseBestF+1e-8);
end
assert(isfinite(m(4).predictedStd)&&m(4).gpMeanCheckError<1e-7);
% QP Hessian failure is never a trigger/gate for the other two fits.
positive=sum(X.^2,2)+.3*X(:,1);
[independent,~,q]=fit(X,positive,[0 0],BI,options,p);
assert(~q.valid&&~independent(1).valid&&all([independent(3:4).valid]));
% Keep the original ball-external prediction and do NOT project it.
outsideUF=-sum((X-[2 0]).^2,2);
[outside,~,q]=fit(X,outsideUF,[0 0],BI,options,p);
assert(q.valid&&outside(1).valid&&~outside(1).insideCommonRegion&&~outside(2).valid);
assert(norm(outside(1).x-[2 0])<1e-8&&isequal(outside(1).x,outside(2).x));
assert(all([outside(3:4).valid]));
% The data-only core cannot consume true FEs or alter the surrounding RNG.
few=fit(X(1:20,:),UF(1:20),[0 0],BI,options,p);
assert(numel(few)==4&&~any([few.valid]));
% Future dimensions use the already-existing 100/300 sample settings.
for totalDim=[10 20]
    high=standaloneSurrogateQualityOptions(totalDim);
    b=getBLOPinfo('SMD',1,totalDim);
    b.predictionInjection=struct('sampleCount',high.sampleCount,'useAllHistory',true, ...
        'maxPredictionNormalizedDistance',10);
    hp=predictionInjectionOptions(b); high.minScaleRelative=hp.minScaleRelative;
    XX=randn(high.sampleCount,high.DU)*.1;
    UU=-sum(XX.^2,2)+.05*sum(cos(10*XX),2);
    [hm,hs,hq]=fit(XX,UU,zeros(1,high.DU),b,high,hp);
    assert(hq.coefficientCount==(high.DU+1)*(high.DU+2)/2);
    assert(all([hm(1:3).fitValid])&&size(hs.candidateZ,2)==high.DU);
    if ~hm(4).fitValid
        assert(contains(hm(4).reason,'stats:')&&~isempty(hm(4).failureMessage), ...
            'A code/dimension error must not be passed off as an expected numerical GPR failure.');
    end
    assert(numel(hm(1).x)==high.DU&&hm(1).valid);
end

e=runSMDStandaloneSurrogateComparison(outputRoot,1,1);
D=e.details; assert(height(e.audit)==1&&all(e.audit.isolation_verified));
assert(all(D.target_generation==D.generation+1&D.generation>=10));
assert(all(D.history_sample_count==40));
Q=D(D.model=="QP-Original",:); local=D(D.model=="QP-Local",:);
assert(isequal(Q.generation,local.generation));
assert(all(local.prediction_valid<=Q.prediction_valid));
assert(all(local.evaluation_reused(local.evaluation_valid))&&all(local.extra_UFE==0));
assert(all(Q.extra_UFE(Q.evaluation_valid)==1));
for k=1:height(Q)
    file=fullfile(outputRoot,'SMD1','run001',sprintf('state_gen%04d.mat',Q.generation(k)));
    s=load(file,'stateResult');
    assert(isequal(s.stateResult.models(1).x,s.stateResult.models(2).x));
    assert(s.stateResult.models(1).originalQPValid==s.stateResult.legacyQP.valid);
    if local.prediction_valid(k), assert(local.inside_common_region(k)); end
end
for id=["QP-Local","RBF-Local","GPR-Local"]
    rows=D.model==id&D.prediction_valid;
    assert(any(rows)&&all(D.inside_common_region(rows)));
end
assert(height(e.analysis.summary)==4&&height(e.analysis.pairwise)==6);
again=runSMDStandaloneSurrogateComparison(outputRoot,1,1);
assert(isequaln(e.details,again.details));
report=struct('passed',true,'outputRoot',outputRoot,'mainTrajectoryUnchanged',true, ...
    'sharedSamplesAndPool',true,'independentStartup',true,'originalQPOutsidePreserved',true, ...
    'dimensionChecks',[2 5 10],'predictionOpportunities',height(Q), ...
    'diagnosticUFE',sum(D.extra_UFE),'diagnosticLFE',sum(D.extra_LFE));
save(fullfile(outputRoot,'surrogate_quality_test_report.mat'),'report'); disp(report);
end

function [models,shared,legacy]=fit(X,UF,reference,BI,options,p)
global ulFunctionEvaluations llFunctionEvaluations;
U=ulFunctionEvaluations; L=llFunctionEvaluations; before=rng;
history=[10*ones(size(UF)),(1:numel(UF))',X,UF];
legacy=fitLocalUpperQuadratic(history,reference,10,p);
samples=legacy.selectedSamples;
region=struct('lower',BI.u_lb,'upper',BI.u_ub,'radius',1, ...
    'selectedSamples',samples,'boundaryReference',reference,'qpFitSeconds',0);
[models,shared]=predictLocalSurrogateCandidates(samples(:,3:numel(reference)+2),samples(:,end), ...
    reference,region,options,123,legacy);
assert(isequal(before,rng)&&isequaln(U,ulFunctionEvaluations)&&isequaln(L,llFunctionEvaluations));
end
