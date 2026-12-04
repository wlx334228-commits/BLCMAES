function model=fitInjectionResponse(X,UF,reference,scale,kind,seed,record)
o=krigingTaylorOptions;
F=-UF(:); norms=struct('reference',reference,'scale',scale,'FMean',mean(F),'FScale',std(F));
if strcmp(kind,'kriging')
    model=fitOrdinaryGaussianKriging(X,UF,norms,o,seed); model.kind=kind; return
end
assert(strcmp(kind,'rbf'));
Z=(X-reference)/scale; y=(F-norms.FMean)/norms.FScale;
model=struct('kind',kind,'valid',false,'reason','rbf_rank_deficient', ...
    'centres',Z,'FMean',norms.FMean,'FScale',norms.FScale);
P=[ones(size(Z,1),1),Z];
if rank(P)<size(P,2), return; end
offset=reshape(Z,[],1,size(Z,2))-reshape(Z,1,[],size(Z,2));
K=sum(offset.^2,3).^(3/2); N=null(P'); projected=N'*K*N;
lambda=o.ridgeRelative*max(1,norm(projected,2));
system=(projected+projected')/2+lambda*eye(size(projected));
if nargin>=7 && record, model.condition=cond(system); end
model.weights=N*(system\(N'*y));
model.beta=P\(y-(K+lambda*eye(size(K)))*model.weights);
model.valid=all(isfinite([model.weights;model.beta])) && ...
    norm(P'*model.weights)<1e-6*max(1,norm(model.weights));
if model.valid, model.reason='fitted'; else, model.reason='rbf_unstable_fit'; end
end
