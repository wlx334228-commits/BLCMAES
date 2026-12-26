function axis=i10BestAxis(uf)
% Invalid child predictions are NaN. Prefer two valid children to one.
n=sum(isfinite(uf),2);
eligible=find(n>0);
axis=0;
if isempty(eligible),return;end
scores=[-n -max(uf,[],2,'omitnan') -mean(uf,2,'omitnan') (1:size(uf,1))'];
[~,order]=sortrows(scores(eligible,:),1:4);
axis=eligible(order(1));
end
