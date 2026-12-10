function [X,UF,info]=selectGenerationHistory(A,ref,t,strategy,seed)
% Rows: generation, population slot, coordinates, post-refinement UF.
% Preserve S1's full reference pool (including separately evaluated elites).
assert(ismember(string(strategy),["F1","F2","F3","F4"]) && all(A(:,1)<=t));
[~,~,info]=selectSurrogateHistorySamples(A(:,3:end-1),A(:,end),ref,1,40,'S1',A(:,1:2));
info.strategy=strategy;info.selected_count=0;info.source_indices=[];info.sample_ids=[];
X=[];UF=[];ids=[];info.reason='incomplete_generation';
if strcmp(strategy,'F2')
    info.drawSeed=mod(2654435761+seed*1000003+t*65537,2^32-1);
    stream=RandStream('mt19937ar','Seed',info.drawSeed);
end
for g=t-9+5*strcmp(strategy,'F1'):t
    I=find(A(:,1)==g & A(:,2)<=8);
    [slots,j]=sort(A(I,2));I=I(j);
    if ~isequal(slots,(1:8)') || any(~isfinite(A(I,:)),'all'),return;end
    switch strategy
        case 'F1', take=I;
        case 'F2', take=I(randperm(stream,8,4));
        otherwise
            [~,ord]=sortrows([-A(I,end),slots],[1 2]);
            ranks=1:4;if strcmp(strategy,'F4'),ranks=[1 3 5 8];end
            take=I(ord(ranks));
    end
    ids=[ids;take(:)]; %#ok<AGROW>
end
X=A(ids,3:end-1);UF=A(ids,end);info.sample_ids=A(ids,1:2);
assert(size(unique(info.sample_ids,'rows'),1)==40);
info.source_indices=ids;info.selected_count=40;info.reason='selected';
info.near_count=0;info.quality_count=40*ismember(string(strategy),["F3","F4"]);
D=vecnorm(X-ref,2,2);info.distance_mean=mean(D);info.distance_max=max(D);
info.physical_distance_mean=mean(D);info.physical_distance_max=max(D);
P=pdist(X);info.pairwise_distance_mean=mean(P);D=squareform(P);D(1:41:end)=Inf;
info.nearest_neighbor_distance_mean=mean(min(D));info.nearest_neighbor_distance_min=min(P);
info.UF_best=max(UF);info.UF_median=median(UF);info.UF_variance=var(UF,1);
end
