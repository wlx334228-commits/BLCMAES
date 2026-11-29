function report=testSequentialQuadraticInjection(outputRoot,referenceFile)
%TESTSEQUENTIALQUADRATICINJECTION Sampling, archive, fallback and real runs.
root=fileparts(mfilename('fullpath')); addpath(root,fullfile(root,'BLEA_D'));
if nargin<1||isempty(outputRoot)
    outputRoot=fullfile(root,'results_sequential_quadratic_injection_tests', ...
        datestr(now,'yyyymmdd_HHMMSS'));
end
assert(~isfolder(outputRoot),'Choose a fresh test directory.');
if nargin<2, referenceFile=''; end
global ulFunctionEvaluations llFunctionEvaluations;
callerU=ulFunctionEvaluations; callerL=llFunctionEvaluations; callerRng=rng;
cleanup=onCleanup(@() restore(callerU,callerL,callerRng)); %#ok<NASGU>
BI=getBLOPinfo('SMD',1,5);
BI.predictionInjection=struct('mode','K2','predictionInjectCount',2, ...
    'candidatePolicy','sequential_quadratic','consistencyCheckEnabled',true);
options=predictionInjectionOptions(BI);
assert(options.usesDirectPrediction&&~options.usesAuxiliary);
CMA=struct('xmean',zeros(1,5),'sigma',.5,'C',eye(5),'B',eye(5),'D',ones(1,5));
rawUpper=reshape(linspace(-1,1,16),8,2); rawLower=zeros(8,3);
[x,y]=meshgrid(linspace(-2.5,2.5,9)); X=[x(:),y(:)];
UF=-((X(:,1)-.8).^2+2*(X(:,2)+.3).^2+.15*(X(:,1)-.8).^4);
history=[10*ones(size(UF)),(1:numel(UF))',X,UF];
model=fitLocalUpperQuadratic(history,[0 0],10,options); assert(model.valid);
state=initializePredictionInjectionState(BI,options);
assert(isempty(state.auxiliaryStream));
state.history=history;
state.pending=struct('valid',true,'x_pred',model.x_pred,'source_generation',10,'model',model);
U=ulFunctionEvaluations; L=llFunctionEvaluations; before=rng;
[upper,lower,e]=applyPredictionInjection(CMA,rawUpper,rawLower,11,BI,options,state);
assert(isequal(before,rng)&&isequaln(U,ulFunctionEvaluations)&&isequaln(L,llFunctionEvaluations));
assert(e.effective_injected_count==2&&e.normal_sample_count==6&& ...
    e.sequential_quadratic.injected&&isempty(e.auxiliary_indices));
assert(isequal(upper(1:6,:),rawUpper(1:6,:))&&isequal(lower,rawLower));
assert(isequal(upper(8,:),model.x_pred));
dist=vecnorm(history(:,3:4)-upper(8,:),2,2);
[~,order]=sortrows([dist,(1:numel(dist))'],[1 2]);
assert(isequal(e.sequential_quadratic.model.selectedSamples,history(order(1:40),:)));
assert(e.sequential_quadratic.sample_overlap<40&&e.sequential_quadratic.distance_to_P1>1e-8);

% With an exact quadratic, changing selected points/coordinates retains the
% same stationary point. The requested two-slot policy reports this openly.
exact=history; exact(:,5)=-sum((X-[.8 -.3]).^2,2);
same=state; same.history=exact;
m=fitLocalUpperQuadratic(exact,[0 0],10,options);
same.pending.model=m; same.pending.x_pred=m.x_pred;
[~,~,coincident]=applyPredictionInjection(CMA,rawUpper,rawLower,11,BI,options,same);
assert(coincident.sequential_quadratic.numerically_coincident&&coincident.injected_count==2);

% Invalid P2 restores its raw normal slot and leaves the original P1
% placement, lower initialization and global random sequence unchanged.
bad=state; bad.history(:,5)=sum(X.^2,2);
[fallbackUpper,fallbackLower,fallback]=applyPredictionInjection( ...
    CMA,rawUpper,rawLower,11,BI,options,bad);
assert(fallback.injected_count==1&&fallback.normal_sample_count==7&& ...
    strcmp(fallback.sequential_quadratic.reason,'hessian_not_negative_definite'));
firstOptions=options; firstOptions.candidatePolicy='direct_plus_auxiliary';
firstOptions.mode='K1'; firstOptions.predictionInjectCount=1;
[firstUpper,firstLower]=applyPredictionInjection( ...
    CMA,rawUpper,rawLower,11,BI,firstOptions,bad);
assert(isequal(firstUpper,fallbackUpper)&&isequal(firstLower,fallbackLower));
bad.pending.valid=false;
[normalUpper,normalLower,noP1]=applyPredictionInjection(CMA,rawUpper,rawLower,11,BI,options,bad);
assert(isequal(normalUpper,rawUpper)&&isequal(normalLower,rawLower)&&noP1.injected_count==0);
[~,~,warmup]=applyPredictionInjection(CMA,rawUpper,rawLower,10,BI,options,state);
assert(warmup.injected_count==0&&~warmup.sequential_quadratic.attempted);

% Exercise exactly the inherited upper boundary-repair rule for both slots.
bounded=state; bounded.pending.x_pred=BI.u_ub+10;
bounded.history(:,5)=-sum((X-(BI.u_ub+2)).^2,2);
[boundedUpper,~,boundary]=applyPredictionInjection( ...
    CMA,rawUpper,rawLower,11,BI,options,bounded);
lowerBounds=repmat(BI.u_lb,8,1); upperBounds=repmat(BI.u_ub,8,1);
assert(all(boundedUpper(:)>=lowerBounds(:)));
assert(all(boundedUpper(:)<=upperBounds(:)));
assert(all(boundary.direct_boundary_repaired)&& ...
    boundary.sequential_quadratic.injected&&all(boundary.sequential_quadratic.boundary_repaired));

before=rng; U=ulFunctionEvaluations; L=llFunctionEvaluations;
experiment=runSMDSequentialQuadraticInjection(outputRoot,1,[1 3]);
assert(isequal(before,rng)&&isequaln(U,ulFunctionEvaluations)&&isequaln(L,llFunctionEvaluations));
assert(height(experiment.runs)==4&&all(experiment.runs.consistency_passed));
assert(all(isfinite(experiment.runs.first_hit_UFE(experiment.runs.upper_success))));
both=experiment.runs(experiment.runs.variant=="P1P2",:);
assert(all(both.P2_injected>0));
assert(all(experiment.generations.normal_count+experiment.generations.P1_count+ ...
    experiment.generations.P2_count==8));
resumed=runSMDSequentialQuadraticInjection(outputRoot,1,[1 3]);
assert(isequaln(experiment.runs,resumed.runs)&&isequaln(experiment.summary,resumed.summary));

% A reference captured before introducing this policy can audit the entire
% unchanged K1 trajectory and RNG, rather than merely its terminal values.
regressionChecked=false;
if isfile(referenceFile)
    reference=load(referenceFile,'ins','BI','after');
    rng(1,'twister'); current=BLCMAES(reference.BI); currentRng=rng;
    assert(isequaln(current,reference.ins)&&isequaln(currentRng,reference.after));
    regressionChecked=true;
end
rng(before); ulFunctionEvaluations=U; llFunctionEvaluations=L;
report=struct('passed',true,'outputRoot',outputRoot,'fullRuns',height(experiment.runs), ...
    'P1TrajectoryRegressionChecked',regressionChecked,'sharedArchiveVerified',true, ...
    'fallbackVerified',true,'coincidentPredictionsLogged',true,'resumeVerified',true);
save(fullfile(outputRoot,'p1_p2_test_report.mat'),'report'); disp(report);
end

function restore(U,L,state)
global ulFunctionEvaluations llFunctionEvaluations;
ulFunctionEvaluations=U; llFunctionEvaluations=L; rng(state);
end
