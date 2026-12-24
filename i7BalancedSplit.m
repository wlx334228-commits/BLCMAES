function s=i7BalancedSplit(X,x,lo,hi,domainWidth,minSamples)
% Scores use the ENTIRE region archive. Points on the cut belong to the left.
n=size(X,1);
left=sum(X<=x,1);right=n-left;
score=min(left,right)./max(max(left,right),1);
s=struct('axis',0,'cut',NaN,'left',left,'right',right,'balance',score,'reason','outside_or_on_region');
if any(~isfinite(x) | x<=lo | x>=hi),return;end
if n<2*minSamples,s.reason='too_few_to_split';return;end
valid=find(min(left,right)>=minSamples);
if isempty(valid),s.reason='child_too_small';return;end
width=(hi-lo)./domainWidth;
[~,order]=sortrows([-score(valid)' -width(valid)' valid(:)],[1 2 3]);
s.axis=valid(order(1));s.cut=x(s.axis);s.reason='split';
end
