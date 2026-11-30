function report=testKrigingTaylorExperiment(outputRoot)
%TESTKRIGINGTAYLOREXPERIMENT Native mean, finite differences, replay isolation.
root=fileparts(mfilename('fullpath')); addpath(root,fullfile(root,'BLEA_D'));
if nargin<1||isempty(outputRoot)
    outputRoot=fullfile(root,'results_kriging_taylor_tests',datestr(now,'yyyymmdd_HHMMSS'));
end
saved=rng; cleanup=onCleanup(@() rng(saved)); %#ok<NASGU>
o=krigingTaylorOptions; rng(987,'twister'); X=.6*randn(40,2);
UF=-sum((X-[.1 -.08]).^2,2)+.03*cos(2*X(:,1));
n=struct('reference',[0 0],'scale',1,'FMean',mean(-UF),'FScale',std(-UF));
before=rng; model=fitOrdinaryGaussianKriging(X,UF,n,o,1234);
assert(isequal(before,rng)&&model.valid&&model.meanCheckRelativeError<o.meanCheckTolerance);
maxGradientError=0; maxHessianError=0; maxSecondDifferenceError=0;
points=[0 0;.1 -.2;-.3 .2];
for z=points'
    z=z'; [F,g,H,Y]=ordinaryKrigingDerivatives(model,z);
    assert(abs(Y-predict(model.gp,z))<1e-6);
    h=1e-5; fd=zeros(1,2); fdH=zeros(2); second=zeros(2);
    for i=1:2
        ei=zeros(1,2); ei(i)=h;
        [plus,gp]=ordinaryKrigingDerivatives(model,z+ei);
        [minus,gm]=ordinaryKrigingDerivatives(model,z-ei);
        fd(i)=(plus-minus)/(2*h); fdH(:,i)=(gp-gm)'/(2*h);
        for j=1:2
            ej=zeros(1,2); ej(j)=1e-3; ee=zeros(1,2); ee(i)=1e-3;
            second(i,j)=(ordinaryKrigingDerivatives(model,z+ee+ej)-ordinaryKrigingDerivatives(model,z+ee-ej) ...
                -ordinaryKrigingDerivatives(model,z-ee+ej)+ordinaryKrigingDerivatives(model,z-ee-ej))/(4e-6);
        end
    end
    maxGradientError=max(maxGradientError,norm(fd-g)/max(1,norm(g)));
    maxHessianError=max(maxHessianError,norm(fdH-H,'fro')/max(1,norm(H,'fro')));
    maxSecondDifferenceError=max(maxSecondDifferenceError,norm(second-H,'fro')/max(1,norm(H,'fro')));
    assert(isfinite(F));
end
assert(maxGradientError<1e-4&&maxHessianError<1e-4&&maxSecondDifferenceError<1e-3);
region=struct('reference',[0 0],'scale',1,'radius',1,'lower',[-5 -5],'upper',[5 5]);
r=predictKrigingTaylorOnce(model,[0 0],region,o); assert(r.valid&&r.solveCount==1&&r.modelF<r.referenceF);
assert(norm(r.delta+r.H\r.g)<1e-12&&norm(r.x-(r.x0+r.delta'))<1e-12);
outside=predictKrigingTaylorOnce(model,[2 0],region,o);
assert(~outside.valid&&outside.solveCount==0&&strcmp(outside.reason,'reference_outside_common_region'));
% Synthetic Gaussian mean has a maximum at zero: Hessian is negative.
bad=model; bad.centres=[0 0]; bad.alpha=1; bad.beta=0; bad.Lambda=eye(2);
r=predictKrigingTaylorOnce(bad,[0 0],region,o);
assert(~r.valid&&r.solveCount==0&&strcmp(r.reason,'hessian_not_positive_definite'));
bad.alpha=-1; bad.Lambda=diag([1 1e12]);
r=predictKrigingTaylorOnce(bad,[0 0],region,o);
assert(~r.valid&&r.positiveDefinite&&r.solveCount==0&&strcmp(r.reason,'ill_conditioned_hessian'));
% Region rejection after the single solve, never clipping/projection.
tight=region; tight.lower=[-.001 -.001]; tight.upper=[.001 .001];
r=predictKrigingTaylorOnce(model,[0 0],tight,o);
assert(~r.valid&&r.solveCount==1&&strcmp(r.reason,'prediction_outside_bounds'));
small=region; small.radius=.001; r=predictKrigingTaylorOnce(model,[0 0],small,o);
assert(~r.valid&&r.solveCount==1&&strcmp(r.reason,'prediction_outside_local_radius'));
before=rng; e=runSMDKrigingTaylorExperiment(outputRoot,1,1);
assert(isequal(before,rng));
D=e.details; assert(height(D)==7*sum(e.audit.states)&&all(e.audit.new_main_UFE==0));
new=D(D.is_kriging_taylor,:); assert(all(new.common_candidate_count==0)&&all(new.one_step_solve_count<=1));
assert(all(new.extra_UFE<=1)&&all(new.reference_source_generation==new.generation));
assert(all(new.original_model_predicted_F(new.prediction_valid)<new.reference_predicted_F(new.prediction_valid)));
files=dir(fullfile(outputRoot,'SMD1','run001','state_gen*.mat'));
for k=1:numel(files)
    s=load(fullfile(files(k).folder,files(k).name),'state'); p=s.state.prepared;
    [~,index]=max([s.state.event.populationAfterRefinement.UF]);
    assert(isequal(p.references(2,:),s.state.event.populationAfterRefinement(index).UX));
    [~,index]=max(p.shared.selectedSamples(:,end));
    assert(isequal(p.references(3,:),p.shared.selectedSamples(index,3:4)));
end
before=rng; again=runSMDKrigingTaylorExperiment(outputRoot,1,1);
assert(isequal(before,rng)&&isequaln(e.details,again.details));
auditKrigingTaylorExperiment(outputRoot);
report=struct('passed',true,'outputRoot',outputRoot,'gradientRelativeError',maxGradientError, ...
    'HessianGradientFDRelativeError',maxHessianError,'HessianFunctionFDRelativeError',maxSecondDifferenceError, ...
    'states',sum(e.audit.states),'singleSolve',true,'mainIsolation',true,'resumeIdentical',true);
save(fullfile(outputRoot,'kriging_taylor_test_report.mat'),'report'); disp(report);
end
