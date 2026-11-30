function [selectedX,selectedUF,info]=selectSurrogateHistorySamples(X,UF,reference,metric,K,strategy,ids)
%SELECTSURROGATEHISTORYSAMPLES Generic, deterministic S1--S4 selection.
% No optimizer state, objective calls or random draws. IDs identify actual
% evaluation records (equal coordinates may legitimately have different IDs).
validateattributes(K,{'numeric'},{'scalar','integer','positive'});
strategy=validatestring(upper(char(strategy)),{'S1','S2','S3','S4'});
assert(size(X,1)==numel(UF)&&size(X,2)==numel(reference)); UF=UF(:);
if nargin<7||isempty(ids), ids=(1:size(X,1))'; end
assert(size(ids,1)==size(X,1));
if isnumeric(metric)&&isscalar(metric), transform=eye(size(X,2))/metric;
elseif isstruct(metric)&&isfield(metric,'scale'), transform=eye(size(X,2))/metric.scale;
else, transform=metric; end
assert(isequal(size(transform),[size(X,2),size(X,2)])&&all(isfinite(transform(:))));
assert(rank(transform)==size(X,2));
valid=all(isfinite(X),2)&isfinite(UF)&all(isfinite(ids),2);
source=find(valid); [~,uniqueRows]=unique(ids(source,:),'rows','stable');
removedDuplicates=numel(source)-numel(uniqueRows); source=source(uniqueRows);
Z=(X(source,:)-reference)*transform;
distance=vecnorm(Z,2,2); [~,order]=sortrows([distance,(1:numel(source))'],[1 2]);
pool=source(order(1:min(3*K,numel(source)))); poolZ=(X(pool,:)-reference)*transform;
info=struct('strategy',strategy,'reason','insufficient_samples','valid_archive_count',numel(source), ...
    'pool_count',numel(pool),'K',K,'selected_count',0,'duplicate_IDs_removed',removedDuplicates, ...
    'source_indices',zeros(0,1),'sample_ids',zeros(0,size(ids,2)),'pool_ids',ids(pool,:), ...
    'near_count',0,'quality_count',0,'diversity_count',0, ...
    'distance_mean',NaN,'distance_max',NaN,'pairwise_distance_mean',NaN, ...
    'nearest_neighbor_distance_mean',NaN,'nearest_neighbor_distance_min',NaN, ...
    'physical_distance_mean',NaN,'physical_distance_max',NaN, ...
    'UF_best',NaN,'UF_median',NaN,'UF_variance',NaN);
selectedX=zeros(0,size(X,2)); selectedUF=zeros(0,1);
if numel(pool)<K, return; end
switch strategy
    case 'S1', counts=[K 0 0]; chosen=(1:K)';
    case 'S2', counts=[1 0 K-1]; chosen=1;
    case 'S3', split=apportion(K,[.5 .5]); counts=[split(1) 0 split(2)]; chosen=(1:counts(1))';
    case 'S4'
        counts=apportion(K,[.4 .3 .3]); chosen=(1:counts(1))';
        remaining=setdiff((1:numel(pool))',chosen,'stable');
        [~,best]=sortrows([-UF(pool(remaining)),remaining],[1 2]);
        chosen=[chosen;remaining(best(1:counts(2)))];
end
if isempty(chosen), chosen=1; end
nearest=Inf(numel(pool),1);
for i=chosen'
    nearest=min(nearest,sum((poolZ-poolZ(i,:)).^2,2));
end
nearest(chosen)=-Inf;
while numel(chosen)<K
    [~,index]=max(nearest); chosen(end+1,1)=index; %#ok<AGROW>
    nearest=min(nearest,sum((poolZ-poolZ(index,:)).^2,2)); nearest(chosen)=-Inf;
end
selected=pool(chosen); assert(numel(unique(selected))==K);
selectedX=X(selected,:); selectedUF=UF(selected); z=(selectedX-reference)*transform;
radius=vecnorm(z,2,2); physical=vecnorm(selectedX-reference,2,2);
pairwise=vecnorm(reshape(z,[],1,size(z,2))-reshape(z,1,[],size(z,2)),2,3);
upperTriangle=triu(true(K),1); pairValues=pairwise(upperTriangle); pairwise(1:K+1:end)=Inf;
info.reason='selected'; info.selected_count=K; info.source_indices=selected;
info.sample_ids=ids(selected,:); info.near_count=counts(1); info.quality_count=counts(2); info.diversity_count=counts(3);
info.distance_mean=mean(radius); info.distance_max=max(radius);
if K>1
    info.pairwise_distance_mean=mean(pairValues);
    info.nearest_neighbor_distance_mean=mean(min(pairwise,[],2));
    info.nearest_neighbor_distance_min=min(pairwise(:));
end
info.physical_distance_mean=mean(physical); info.physical_distance_max=max(physical);
info.UF_best=max(selectedUF); info.UF_median=median(selectedUF); info.UF_variance=var(selectedUF,1);
end

function counts=apportion(K,proportions)
raw=K*proportions; counts=floor(raw);
[~,order]=sortrows([-(raw-counts)',(1:numel(raw))'],[1 2]);
counts(order(1:K-sum(counts)))=counts(order(1:K-sum(counts)))+1;
assert(sum(counts)==K);
end
