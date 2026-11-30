function result=predictKrigingTaylorOnce(model,x0,region,o)
%PREDICTKRIGINGTAYLORONCE Exactly one unmodified solve: delta=-(H\g).
% Data-only. No optimizer, random candidates, Hessian repair or projection.
d=numel(x0); clock=tic;
result=struct('valid',false,'reason','model_unavailable','message','', ...
    'x0',x0(:)','z0',NaN(1,d),'referenceInside',false,'referenceF',NaN, ...
    'g',NaN(d,1),'H',NaN(d),'gradientNorm',NaN, ...
    'minEigenvalue',NaN,'maxEigenvalue',NaN,'condition',NaN,'positiveDefinite',false, ...
    'delta',NaN(d,1),'x',NaN(1,d),'z',NaN(1,d), ...
    'normalizedMoveDistance',NaN,'physicalMoveDistance',NaN,'taylorF',NaN, ...
    'modelF',NaN,'taylorMinusModelF',NaN,'predictedImprovement',NaN, ...
    'candidateGradientNorm',NaN,'candidateMeanCheckError',NaN, ...
    'referenceMeanCheckError',NaN,'distanceToCenter',NaN,'nearestTrainingDistance',NaN, ...
    'nearestTrainingNormalizedDistance',NaN,'duplicateExact',false,'duplicateNear',false, ...
    'derivativeSeconds',0,'solveSeconds',0,'checkSeconds',0,'seconds',0,'solveCount',0,'modelCalls',0,'nativePredictCalls',0);
if ~model.valid, result.reason=model.reason; result.message=model.message; result.seconds=toc(clock); return; end
result.z0=(result.x0-region.reference)/region.scale;
result.referenceInside=feasible(result.x0,result.z0,region,o);
if ~result.referenceInside
    result.reason='reference_outside_common_region'; result.seconds=toc(clock); return;
end
t=tic; [F,g,H,Y0]=ordinaryKrigingDerivatives(model,result.z0); result.modelCalls=1;
result.referenceF=F; result.g=g(:); result.H=H; result.gradientNorm=norm(g);
result.derivativeSeconds=toc(t);
if any(~isfinite([F;g(:);H(:)]))
    result.reason='nonfinite_derivatives'; result.seconds=toc(clock); return;
end
eigenvalues=eig(H); result.minEigenvalue=min(eigenvalues); result.maxEigenvalue=max(eigenvalues);
[~,flag]=chol(H); result.positiveDefinite=flag==0&&all(eigenvalues>0);
result.condition=cond(H);
if ~result.positiveDefinite
    result.reason='hessian_not_positive_definite'; result.seconds=toc(clock); return;
end
if ~isfinite(result.condition)||result.condition>o.hessianConditionMax
    result.reason='ill_conditioned_hessian'; result.seconds=toc(clock); return;
end
t=tic; result.delta=-(H\g(:)); result.solveCount=1; result.solveSeconds=toc(t);
result.z=result.z0+result.delta'; result.x=region.reference+region.scale*result.z;
result.normalizedMoveDistance=norm(result.delta); result.physicalMoveDistance=region.scale*norm(result.delta);
result.distanceToCenter=norm(result.x-region.reference);
result.taylorF=F+g*result.delta+.5*result.delta'*H*result.delta;
if any(~isfinite([result.delta;result.x(:)]))
    result.reason='nonfinite_step'; result.seconds=toc(clock); return;
end
if any(result.x<region.lower)||any(result.x>region.upper)
    result.reason='prediction_outside_bounds'; result.seconds=toc(clock); return;
end
if norm(result.z)>region.radius+o.feasibilityTolerance
    result.reason='prediction_outside_local_radius'; result.seconds=toc(clock); return;
end
t=tic; [predicted,predGradient,~,Y1]=ordinaryKrigingDerivatives(model,result.z); result.modelCalls=2;
result.derivativeSeconds=result.derivativeSeconds+toc(t); t=tic;
result.modelF=predicted; result.candidateGradientNorm=norm(predGradient);
result.taylorMinusModelF=result.taylorF-predicted; result.predictedImprovement=F-predicted;
native0=predict(model.gp,result.z0); native1=predict(model.gp,result.z);
result.nativePredictCalls=2;
result.referenceMeanCheckError=abs(Y0-native0)/max(1,abs(native0));
result.candidateMeanCheckError=abs(Y1-native1)/max(1,abs(native1));
result.checkSeconds=toc(t);
if any(~isfinite([predicted,predGradient]))
    result.reason='nonfinite_prediction';
elseif max(result.referenceMeanCheckError,result.candidateMeanCheckError)>o.meanCheckTolerance
    result.reason='native_predict_mismatch';
elseif ~(predicted<F)
    result.reason='no_original_model_improvement';
else
    result.valid=true; result.reason='valid';
end
distances=vecnorm((model.trainingX-result.x)/region.scale,2,2);
result.nearestTrainingNormalizedDistance=min(distances);
result.nearestTrainingDistance=region.scale*min(distances);
result.duplicateExact=any(all(model.trainingX==result.x,2));
result.duplicateNear=min(distances)<=o.nearDuplicateTolerance;
result.seconds=toc(clock);
end
function yes=feasible(x,z,r,o)
yes=all(isfinite([x,z]))&&all(x>=r.lower)&&all(x<=r.upper)&&norm(z)<=r.radius+o.feasibilityTolerance;
end
