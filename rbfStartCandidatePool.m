function pool=rbfStartCandidatePool(d,lo,hi,radius,n,seed)
stream=RandStream('mt19937ar','Seed',seed); pool=zeros(n,d); count=0;
for attempt=1:2000
    direction=randn(stream,256,d); direction=direction./max(vecnorm(direction,2,2),realmin);
    z=radius*rand(stream,256,1).^(1/d).*direction;
    z=z(all(z>=lo & z<=hi,2),:); take=min(n-count,size(z,1));
    pool(count+(1:take),:)=z(1:take,:); count=count+take;
    if count==n, return; end
end
pool=pool(1:count,:);
end

