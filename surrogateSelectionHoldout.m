function metrics=surrogateSelectionHoldout(model,legacy,X,UF,reference,scale,FMean,FScale)
%SURROGATESELECTIONHOLDOUT Predict-only validation AFTER point optimization.
% X/UF are the next original normal population, never supplied to fitting.
metrics=struct('validation_count',0,'validation_RMSE',NaN,'validation_MAE',NaN, ...
    'validation_normalized_RMSE',NaN,'validation_Spearman',NaN, ...
    'validation_local_count',0,'validation_local_RMSE',NaN, ...
    'validation_quality_count',0,'validation_quality_RMSE',NaN, ...
    'validation_quality_Spearman',NaN);
if ~model.fitValid, return; end
z=(X-reference)/scale; observed=-UF(:);
try
    if startsWith(model.id,'QP')
        pairs=legacy.quadraticPairs;
        predicted=-[ones(size(z,1),1),z,z(:,pairs(:,1)).*z(:,pairs(:,2))]*legacy.coefficients;
    else
        p=model.payload;
        r=vecnorm(reshape(z,[],1,2)-reshape(p.centres,1,[],2),2,3);
        if strcmp(p.kind,'RBF')
            y=r.^3*p.weights+[ones(size(z,1),1),z]*p.beta;
        elseif p.nativeMeanFallback
            y=predict(p.gp,z);
        else
            c=sqrt(5)/p.parameters(1); variance=p.parameters(2)^2;
            y=variance*(1+c*r+c^2*r.^2/3).*exp(-c*r)*p.alpha+p.beta;
        end
        predicted=FMean+FScale*y;
    end
catch
    return; % Failure remains missing, never a zero validation error.
end
valid=isfinite(predicted)&isfinite(observed); error=predicted(valid)-observed(valid);
metrics.validation_count=sum(valid);
if ~any(valid), return; end
metrics.validation_RMSE=sqrt(mean(error.^2)); metrics.validation_MAE=mean(abs(error));
metrics.validation_normalized_RMSE=metrics.validation_RMSE/FScale;
metrics.validation_Spearman=spearman(predicted(valid),observed(valid));
local=valid&vecnorm(z,2,2)<=1+1e-8; metrics.validation_local_count=sum(local);
if any(local), metrics.validation_local_RMSE=sqrt(mean((predicted(local)-observed(local)).^2)); end
[~,order]=sort(observed); quality=false(size(valid)); quality(order(1:ceil(numel(order)/2)))=true;
quality=quality&valid; metrics.validation_quality_count=sum(quality);
if any(quality)
    metrics.validation_quality_RMSE=sqrt(mean((predicted(quality)-observed(quality)).^2));
    metrics.validation_quality_Spearman=spearman(predicted(quality),observed(quality));
end
end
function value=spearman(a,b)
value=NaN;
if numel(a)>=3&&range(a)>0&&range(b)>0
    value=corr(a,b,'Type','Spearman','Rows','complete');
end
end
