function model=fitOrdinaryGaussianKriging(X,UF,norms,o,seed)
%FITORDINARYGAUSSIANKRIGING Data-only constant-mean Gaussian Kriging.
% fitrgp squaredexponential parameters are [length scale; signal std].
% A fixed .01 response-normalized nugget is retained from the prior GPR.
saved=rng; cleanup=onCleanup(@() rng(saved)); %#ok<NASGU>
rng(seed,'twister'); d=size(X,2); clock=tic;
model=struct('valid',false,'reason','not_fitted','message','', ...
    'centres',zeros(0,d),'trainingX',X,'Lambda',NaN(d),'alpha',zeros(0,1),'beta',NaN, ...
    'FMean',norms.FMean,'FScale',norms.FScale,'gp',[], ...
    'parameters',NaN(2,1),'noiseSigma',o.noiseSigma,'warnings','', ...
    'seconds',0,'fitRMSE',NaN,'trainingCondition',NaN, ...
    'meanCheckError',NaN,'meanCheckRelativeError',NaN,'seed',seed);
if size(X,1)~=o.sampleCount||any(~isfinite([X(:);UF(:)]))
    model.reason='insufficient_or_nonfinite_samples'; model.seconds=toc(clock); return;
end
if ~isfinite(norms.scale)||norms.scale<=o.minScaleRelative*max(1,norm(norms.reference))
    model.reason='degenerate_coordinate_scale'; model.seconds=toc(clock); return;
end
if ~isfinite(norms.FScale)||norms.FScale<=eps(max(1,max(abs(UF))))
    model.reason='degenerate_response_scale'; model.seconds=toc(clock); return;
end
try
    Z=(X-norms.reference)/norms.scale; y=(-UF(:)-norms.FMean)/norms.FScale;
    lastwarn('');
    gp=fitrgp(Z,y,'KernelFunction',o.kernel,'BasisFunction',o.meanFunction, ...
        'FitMethod','exact','PredictMethod','exact','Standardize',false, ...
        'Sigma',o.noiseSigma,'ConstantSigma',true,'SigmaLowerBound',1e-6, ...
        'Optimizer','quasinewton','OptimizerOptions',statset('MaxIter',o.gpMaxIterations,'Display','off'));
    [message,id]=lastwarn; model.warnings=[id ':' message];
    phi=gp.KernelInformation.KernelParameters;
    assert(numel(phi)==2&&all(isfinite(phi))&&all(phi>0));
    model.gp=gp; model.parameters=phi; model.noiseSigma=gp.Sigma;
    model.centres=Z; model.Lambda=eye(d)/phi(1)^2;
    model.alpha=phi(2)^2*gp.Alpha; model.beta=gp.Beta; model.valid=true;
    assert(all(isfinite([model.alpha;model.beta]))&&isscalar(model.beta));
    [custom,~,~,normalizedCustom]=ordinaryKrigingDerivatives(model,Z);
    normalizedNative=predict(gp,Z); native=norms.FMean+norms.FScale*normalizedNative;
    % Check in standardized response units so tiny late-run F scales cannot
    % conceal a wrong signal variance, trend, kernel or Alpha convention.
    model.meanCheckError=max(abs(custom-native));
    model.meanCheckRelativeError=max(abs(normalizedCustom-normalizedNative))/max(1,max(abs(normalizedNative)));
    if model.meanCheckRelativeError>o.meanCheckTolerance
        model.valid=false; model.reason='native_predict_mismatch';
    else, model.reason='fitted'; end
    distances=reshape(Z,[],1,d)-reshape(Z,1,[],d);
    K=phi(2)^2*exp(-.5*sum(distances.^2,3)/phi(1)^2)+gp.Sigma^2*eye(size(Z,1));
    model.trainingCondition=cond(K);
    model.fitRMSE=sqrt(mean((custom+UF(:)).^2));
catch exception
    model.valid=false; model.reason=['fit_failed:' exception.identifier]; model.message=exception.message;
end
model.seconds=toc(clock);
end
