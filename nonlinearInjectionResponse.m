function [value,gradient]=nonlinearInjectionResponse(model,Z)
% Standardized F=-UF, derivative with respect to normalized coordinates.
% For a gradient request Z is one row. The coarse screen is vectorized.
if nargout>1, assert(size(Z,1)==1); end
d=size(Z,2);
offset=reshape(Z,[],1,d)-reshape(model.centres,1,[],d);
r2=sum(offset.^2,3);
switch model.kind
    case 'rbf'
        r=sqrt(r2);
        value=(r2.*r)*model.weights+[ones(size(Z,1),1),Z]*model.beta;
        if nargout>1
            gradient=3*(r.*model.weights')*(Z-model.centres)+model.beta(2:end)';
        end
    case 'kriging'
        % fitOrdinaryGaussianKriging uses one isotropic fitted length scale
        % and alpha already includes the fitted signal variance.
        kernel=exp(-0.5*model.Lambda(1,1)*r2);
        value=kernel*model.alpha+model.beta;
        if nargout>1
            gradient=-(kernel.*model.alpha')*((Z-model.centres)*model.Lambda);
        end
end
end
