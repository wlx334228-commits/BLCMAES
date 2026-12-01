function [starts,sources,knowledge]=selectRbfDescentStarts(pool,values,order,p,context,lo,hi,radius)
% All geometry uses the fixed S1 input normalization. F is minimized.
strategy="B1"; if isfield(context,'strategy'), strategy=string(context.strategy); end
order=order(isfinite(values(order)));
starts=zeros(0,size(pool,2)); sources=strings(0,1);
knowledge=strings(1,3); knowledge(:)="not_applicable";
if strategy=="B2"
    subset=order(1:min(100,numel(order)));
    if isempty(subset), return; end
    for j=1:min(p.startCount,numel(subset))
        if j==1, k=1;
        else
            distance=inf(numel(subset),1);
            for h=1:size(starts,1)
                distance=min(distance,vecnorm(pool(subset,:)-starts(h,:),2,2));
            end
            [spread,k]=max(distance); if spread==0, break; end
        end
        starts(end+1,:)=pool(subset(k),:); sources(end+1)="top_half_maximin";
        subset(k)=[];
    end
    return
elseif strategy=="B3"
    priority=([context.reference;context.populationBest;context.trainingBest]-context.reference)/context.scale;
    labels=["center","population_best","training_best"];
    for j=1:3
        z=priority(j,:);
        if any(~isfinite(z)) || any(z<lo | z>hi) || norm(z)>radius
            knowledge(j)="outside";
        elseif any(vecnorm(starts-z,2,2)<p.minStartSeparation)
            knowledge(j)="duplicate";
        else
            starts(end+1,:)=z; sources(end+1)=labels(j); knowledge(j)="used";
        end
    end
else
    assert(strategy=="B1");
end
for i=order(:)'
    if all(vecnorm(starts-pool(i,:),2,2)>=p.minStartSeparation)
        starts(end+1,:)=pool(i,:); sources(end+1)="pool_quality";
        if size(starts,1)==p.startCount, break; end
    end
end
end
