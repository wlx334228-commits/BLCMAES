function [models,shared]=predictFixedRegionSurrogates(X,UF,reference,region,parameters,seed,legacyQP)
%PREDICTLOCALSURROGATECANDIDATES Generic data-only QP/RBF/GPR predictor.
% Inputs are local evaluated data, a coordinate reference, allowed region,
% bounds and model settings. No CMA state or real objective is accessed.
% RBF/GPR reuse the existing cubic-tail/Matern-5/2 definitions and optimize
% original minimization F=-UF, rather than accidentally minimizing UF.
saved=rng; cleanup=onCleanup(@() rng(saved)); %#ok<NASGU>
rng(seed,'twister'); d=numel(reference); ids={'QP','RBF','GPR'};
models=repmat(emptyModel(d),3,1);
for i=1:3, models(i).id=ids{i}; end
% Frozen to the ORIGINAL S1 state; a wider training set cannot enlarge the
% physical search ball or change the fixed physical GP noise scale.
scale=region.normalizationScale;
shared=struct('selectedSamples',region.selectedSamples,'mean',reference,'scale',scale, ...
    'yMean',-region.FMean,'yScale',region.FScale,'radius',region.radius, ...
    'candidateZ',zeros(0,d),'candidateX',zeros(0,d),'z',zeros(0,d));
if size(X,1)~=parameters.sampleCount||~isfinite(scale)|| ...
        scale<=parameters.minScaleRelative*max(1,norm(reference))
    for i=1:3, models(i).reason=legacyQP.reason; end
    models=withOriginalReference(models); return;
end
z=(X-reference)/scale; shared.z=z;
lower=(region.lower-reference)/scale; upper=(region.upper-reference)/scale;
% The original analytic QP is NOT gated by RBF/GPR response scaling.
m=models(1); m.fitValid=all(isfinite(legacyQP.coefficients));
m.fitTime=region.qpFitSeconds; m.reason=legacyQP.reason;
m.H=legacyQP.H; m.designCondition=legacyQP.designCondition;
m.fitRMSE=legacyQP.fitTrainRMSE;
if legacyQP.valid
    m.requestedX=legacyQP.x_pred; m.x=m.requestedX;
    high=m.x>region.upper; low=m.x<region.lower;
    m.x(high)=(region.boundaryReference(high)+region.upper(high))/2;
    m.x(low)=(region.boundaryReference(low)+region.lower(low))/2;
    m.boundaryRepaired=any(high|low); m.z=(m.x-reference)/scale;
    m.originalQPValid=true;
    m.predictedUF=quadraticValue(legacyQP.coefficients,m.z,legacyQP.quadraticPairs);
    m.valid=all(isfinite(m.x))&&all(m.x>=region.lower)&&all(m.x<=region.upper);
    m.insideCommonRegion=feasible(m.z,lower,upper,region.radius);
    if m.valid, m.reason='valid'; else, m.reason='invalid_analytic_prediction'; end
    m.surrogateEvaluations=1;
end
models(1)=m;
f=-UF; fMean=region.FMean; fScale=region.FScale;
if ~isfinite(fScale)||fScale<=eps(max(1,max(abs(f))))
    for i=2:3, models(i).reason='degenerate_response_scale'; end
    models=withOriginalReference(models); return;
end
y=(f-fMean)/fScale;
try
    pool=region.candidateZ;
    assert(isequal(size(pool),[parameters.candidateCount,d]));
    assert(all(vecnorm(pool,2,2)<=region.radius+1e-8)&&all(all(pool>=lower-1e-8&pool<=upper+1e-8)));
catch exception
    for i=2:3, models(i).reason='shared_pool_failed'; models(i).failureMessage=exception.message; end
    models=withOriginalReference(models); return;
end
shared.candidateZ=pool; shared.candidateX=reference+scale*pool;
for i=2:3
    m=models(i); clock=tic;
    try
        if i==2
            P=[ones(size(z,1),1),z];
            if rank(P)<d+1, error('BLCMAES:RBFTailRank','Rank-deficient RBF linear tail.'); end
            K=distances(z,z).^3; N=null(P'); projected=N'*K*N;
            lambda=parameters.ridgeRelative*max(1,norm(projected,2));
            system=(projected+projected')/2+lambda*eye(size(projected));
            w=N*(system\(N'*y)); beta=P\(y-(K+lambda*eye(size(K)))*w);
            assert(norm(P'*w)<1e-6*max(1,norm(w)));
            m.payload=struct('kind','RBF','centres',z,'weights',w,'beta',beta);
            m.regularization=lambda; m.designCondition=cond(system);
        else
            lastwarn('');
            gp=fitrgp(z,y,'KernelFunction','matern52','BasisFunction','constant', ...
                'FitMethod','exact','PredictMethod','exact','Standardize',false, ...
                'Sigma',.01,'ConstantSigma',true,'SigmaLowerBound',1e-6, ...
                'Optimizer','quasinewton','OptimizerOptions', ...
                statset('MaxIter',parameters.gpMaxIterations,'Display','off'));
            [message,id]=lastwarn; m.gpWarnings=[id ':' message];
            m.payload=struct('kind','GPR','centres',z,'alpha',gp.Alpha, ...
                'beta',gp.Beta,'parameters',gp.KernelInformation.KernelParameters,'gp',gp);
            native=predict(gp,z); cached=surrogateValue(m.payload,z);
            m.gpMeanCheckError=max(abs(native-cached));
            assert(all(isfinite(native)));
            % Large fitted length scales can cause cancellation in K*alpha.
            % Use fitrgp's own mean in that case, keeping the SAME fitted GP.
            m.nativeGPMeanFallback=m.gpMeanCheckError>1e-7*max(1,max(abs(native)));
            m.payload.nativeMeanFallback=m.nativeGPMeanFallback;
            m.regularization=gp.Sigma^2;
        end
        fitted=surrogateValue(m.payload,z);
        assert(all(isfinite(fitted)));
        m.fitRMSE=fScale*sqrt(mean((fitted-y).^2));
        m.fitValid=true; m.reason='fitted';
    catch exception
        m.reason=['fit_failed:' exception.identifier]; m.failureMessage=exception.message;
    end
    m.fitTime=toc(clock);
    if m.fitValid
        clock=tic;
        try
            m=search(m,pool,lower,upper,region.radius,parameters);
            m.coarseBestF=fMean+fScale*m.coarseNormalizedF;
            m.localBestF=fMean+fScale*m.localNormalizedF;
            if m.valid
                m.x=reference+scale*m.z; m.requestedX=m.x;
                m.predictedUF=-(fMean+fScale*m.bestNormalizedF);
                m.insideCommonRegion=feasible(m.z,lower,upper,region.radius);
                if i==3
                    [~,sd]=predict(m.payload.gp,m.z); m.predictedStd=fScale*sd;
                end
            end
        catch exception
            m.valid=false; m.reason=['optimization_failed:' exception.identifier];
            m.failureMessage=exception.message;
            m.surrogateEvaluations=NaN; % Partial unknown count must not look like zero work.
        end
        m.optimizationTime=toc(clock);
    end
    models(i)=m;
end
for i=1:3
    if models(i).valid
        models(i).duplicateHistory=any(vecnorm(z-models(i).z,2,2)<=parameters.duplicateTolerance);
        models(i).atBoundary=(isfinite(region.radius)&&abs(norm(models(i).z)-region.radius)<1e-6) ...
            ||any(abs(models(i).z-lower)<1e-6|abs(models(i).z-upper)<1e-6);
    end
end
models=withOriginalReference(models);
end

function output=withOriginalReference(models)
original=models(1); original.id='QP-Original';
local=original; local.id='QP-Local';
if local.valid && ~local.insideCommonRegion
    local.valid=false; local.reason='qp_outside_common_region';
end
rbf=models(2); rbf.id='RBF-Local'; gp=models(3); gp.id='GPR-Local';
output=[original;local;rbf;gp];
end

function m=search(m,pool,lower,upper,radius,p)
values=surrogateValue(m.payload,pool); assert(all(isfinite(values)));
[~,order]=sortrows([values,(1:numel(values))'],[1 2]);
m.coarseNormalizedF=values(order(1)); m.surrogateEvaluations=size(pool,1);
chosen=zeros(0,1);
for index=order'
    if isempty(chosen)||all(vecnorm(pool(chosen,:)-pool(index,:),2,2)>=p.minStartSeparation)
        chosen(end+1,1)=index; %#ok<AGROW>
    end
    if numel(chosen)==p.startCount, break; end
end
if numel(chosen)<p.startCount, m.reason='insufficient_spatially_distinct_starts'; return; end
m.startIndices=chosen; m.startZ=pool(chosen,:);
settings=optimoptions('fmincon','Algorithm','sqp','Display','off', ...
    'SpecifyObjectiveGradient',true,'SpecifyConstraintGradient',true, ...
    'MaxIterations',p.maxIterations,'MaxFunctionEvaluations',p.maxFunctionEvaluations, ...
    'OptimalityTolerance',1e-7,'StepTolerance',1e-9,'ConstraintTolerance',1e-9);
m.exitFlags=zeros(p.startCount,1); m.optimizerFunctionCounts=zeros(p.startCount,1);
m.optimizerSolutions=NaN(p.startCount,size(pool,2)); best=Inf; bestZ=[];
for j=1:p.startCount
    [candidate,value,flag,output]=fmincon(@(x)objective(m.payload,x), ...
        m.startZ(j,:)',[],[],[],[],lower',upper',@(x)constraint(x,radius),settings);
    m.exitFlags(j)=flag; m.optimizerFunctionCounts(j)=output.funcCount;
    m.optimizerSolutions(j,:)=candidate(:)';
    if flag>0&&isfinite(value)&&feasible(candidate(:)',lower,upper,radius)
        m.successfulStarts=m.successfulStarts+1;
        if value<best, best=value; bestZ=candidate(:)'; end
    end
end
m.surrogateEvaluations=m.surrogateEvaluations+sum(m.optimizerFunctionCounts);
if isempty(bestZ), m.reason='no_converged_valid_multistart'; return; end
m.localNormalizedF=best; m.bestNormalizedF=best; m.z=bestZ;
if m.coarseNormalizedF<best
    m.coarseRetained=true; m.bestNormalizedF=m.coarseNormalizedF; m.z=pool(order(1),:);
end
m.valid=true; m.reason='valid';
end

function [value,gradient]=objective(payload,x)
[value,g]=surrogateValue(payload,x(:)'); gradient=g(:);
end
function [value,gradient]=surrogateValue(p,z)
r=distances(z,p.centres);
switch p.kind
    case 'RBF'
        value=r.^3*p.weights+[ones(size(z,1),1),z]*p.beta;
        if nargout>1, gradient=3*sum(p.weights.*r'.*(z-p.centres),1)+p.beta(2:end)'; end
    case 'GPR'
        c=sqrt(5)/p.parameters(1); variance=p.parameters(2)^2;
        kernel=variance*(1+c*r+c^2*r.^2/3).*exp(-c*r);
        value=kernel*p.alpha+p.beta;
        if isfield(p,'nativeMeanFallback')&&p.nativeMeanFallback, value=predict(p.gp,z); end
        if nargout>1
            factor=-variance*c^2/3*(1+c*r').*exp(-c*r').*p.alpha;
            gradient=sum(factor.*(z-p.centres),1);
        end
end
end
function r=distances(a,b)
r=vecnorm(reshape(a,[],1,size(a,2))-reshape(b,1,[],size(b,2)),2,3);
end
function value=quadraticValue(a,z,pairs)
value=[1,z,z(pairs(:,1)).*z(pairs(:,2))]*a;
end
function pool=commonPool(d,lower,upper,radius,n,seed)
stream=RandStream('mt19937ar','Seed',seed); pool=zeros(n,d); count=0;
for attempt=1:2000
    if isfinite(radius)
        direction=randn(stream,256,d); direction=direction./max(vecnorm(direction,2,2),realmin);
        Z=radius*rand(stream,256,1).^(1/d).*direction;
    else, Z=lower+(upper-lower).*rand(stream,256,d); end
    valid=all(Z>=lower&Z<=upper,2); Z=Z(valid,:); take=min(size(Z,1),n-count);
    pool(count+(1:take),:)=Z(1:take,:); count=count+take;
    if count==n, return; end
end
error('BLCMAES:CommonPool','Cannot generate 200 feasible common locations.');
end
function good=feasible(z,lower,upper,radius)
good=all(isfinite(z))&&all(z>=lower-1e-8)&&all(z<=upper+1e-8)&&norm(z)<=radius+1e-8;
end
function [c,ceq,gc,gceq]=constraint(z,radius)
ceq=[]; gceq=[];
if isfinite(radius), c=sum(z.^2)-radius^2; gc=2*z(:);
else, c=[]; gc=zeros(numel(z),0); end
end
function m=emptyModel(d)
m=struct('id','','fitValid',false,'valid',false,'reason','not_fitted','failureMessage','', ...
    'x',NaN(1,d),'requestedX',NaN(1,d),'z',NaN(1,d),'predictedUF',NaN,'predictedStd',NaN, ...
    'fitTime',0,'optimizationTime',0,'fitRMSE',NaN,'designCondition',NaN,'regularization',0, ...
    'H',NaN(d),'payload',struct(),'startIndices',zeros(0,1),'startZ',zeros(0,d), ...
    'exitFlags',zeros(0,1),'optimizerFunctionCounts',zeros(0,1),'successfulStarts',0, ...
    'optimizerSolutions',zeros(0,d),'surrogateEvaluations',0,'duplicateHistory',false, ...
    'duplicateEarlierModel',false,'duplicateOptimizerSolutions',0,'boundaryRepaired',false, ...
    'atBoundary',false,'insideCommonRegion',false,'gpMeanCheckError',NaN,'gpWarnings','', ...
    'originalQPValid',false,'coarseNormalizedF',NaN,'localNormalizedF',NaN,'bestNormalizedF',NaN, ...
    'coarseBestF',NaN,'localBestF',NaN,'coarseRetained',false,'nativeGPMeanFallback',false);
end
