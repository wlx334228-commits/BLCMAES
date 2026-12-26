function s=i10QualitySplit(h,b,x,center,t,c,opt)
% Trial models never mutate history, lastFitCount or the injection queue.
d=numel(x);idx=b.ids;
left=sum(h.X(idx,:)<=x,1);right=numel(idx)-left;
s=struct('left',left,'right',right,'balance',min(left,right)./max(left,right), ...
    'axis',0,'cut',NaN,'reason','child_too_small','fitted',0, ...
    'pred',nan(d,2,d),'uf',nan(d,2),'valid',false(d,2), ...
    'why',repmat("insufficient_pair",d,2));
for j=1:d
    if min(left(j),right(j))<c.minSamples,continue;end
    mask=h.X(idx,j)<=x(j);
    for k=1:2
        lo=b.lb;hi=b.ub;
        if k==1,hi(j)=x(j);ids=idx(mask);
        else,lo(j)=x(j);ids=idx(~mask);end
        [q,why,ok]=i10Fit(h,ids,center,t,lo,hi,c,opt);
        s.pred(j,k,:)=q.x_pred;s.uf(j,k)=q.predictedUF;
        s.valid(j,k)=ok;s.why(j,k)=string(why);s.fitted=s.fitted+1;
    end
end
scores=s.uf;scores(~s.valid)=NaN;
s.axis=i10BestAxis(scores);
if s.axis
    s.cut=x(s.axis);s.reason='split';
elseif s.fitted>0
    s.reason='no_valid_child';
end
end
