function [z,generations,status]=selectHistoricalMeanStarts(means,reference,scale,region)
% Indices are source generations in chronological order. No projection or near-merge.
zAll=(means-reference)/scale;
finite=all(isfinite(zAll),2);
inside=finite & all(means>=region.lower & means<=region.upper,2) & ...
    vecnorm(zAll,2,2)<=region.radius;
status=repmat("outside",size(means,1),1);
status(~finite)="nonfinite";
candidates=find(inside);
[~,first]=unique(means(candidates,:),'rows','stable');
generations=candidates(first);
status(candidates)="duplicate";
status(generations)="used";
z=zAll(generations,:);
end
