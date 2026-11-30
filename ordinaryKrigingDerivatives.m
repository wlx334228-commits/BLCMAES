function [F,G,H,Y]=ordinaryKrigingDerivatives(model,Z)
%ORDINARYKRIGINGDERIVATIVES Exact Gaussian mean and z-coordinate derivatives.
% y(z)=beta+sum(alpha_i exp(-.5*d_i*Lambda*d_i')); alpha includes sigma_f^2.
% Return original F units. G and H differentiate with respect to normalized z.
assert(model.valid&&size(Z,2)==size(model.centres,2));
d=size(Z,2); F=NaN(size(Z,1),1); G=NaN(size(Z)); H=NaN(d,d,size(Z,1)); Y=F;
for j=1:size(Z,1)
    D=Z(j,:)-model.centres; V=D*model.Lambda;
    k=exp(-.5*sum(V.*D,2)); w=model.alpha.*k;
    Y(j)=model.beta+sum(w); F(j)=model.FMean+model.FScale*Y(j);
    G(j,:)=-model.FScale*sum(w.*V,1);
    h=model.FScale*(V'*(w.*V)-sum(w)*model.Lambda);
    H(:,:,j)=(h+h')/2;
end
end
