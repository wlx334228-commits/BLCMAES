function [h,m]=updateI7Regions(h,e,extra,center,t,lb,ub,c,opt)
% No true evaluator or random draws. Every evaluated individual goes to one leaf.
d=numel(center);
if isempty(h)
    h.nodes=node(1,0,lb,ub,[],0);
    h.X=zeros(0,d);h.UF=[];h.generation=[];h.slot=[];h.source={};h.region=[];h.valid=[];
end
n=numel(e.population_UF);
x=e.joint_for_cma_update(:,1:d);uf=e.population_UF(:);src=e.source_labels(:);
% A1 keeps the final population label and an external elite only if re-evaluated.
if ~isempty(extra)
    x(end+1,:)=extra.UX;uf(end+1,1)=extra.UF;src{end+1,1}='external_refinement';
end
ids=numel(h.UF)+(1:numel(uf))';
h.X(ids,:)=x;h.UF(ids,1)=uf;h.generation(ids,1)=t;
h.slot(ids,1)=(1:numel(uf))';h.source(ids,1)=src;h.region(ids,1)=0;
h.valid(ids,1)=all(isfinite(x) & x>=lb & x<=ub,2) & isfinite(uf);
a=h.nodes;
for k=ids(h.valid(ids)==1)'
    j=1;
    while a(j).axis>0
        a(j).count=a(j).count+1;
        j=a(j).children(1+(h.X(k,a(j).axis)>a(j).cut));
    end
    a(j).ids(end+1,1)=k;a(j).count=a(j).count+1;h.region(k)=j;
end
% Freeze the source leaves so children cannot fit in their creation round.
active=find([a.active]);cap=2*c.maxPoints;
m=struct('valid',false,'reason','warmup','x_pred',nan(1,d),'predictedUF',NaN, ...
    'points',zeros(0,d),'regions',[],'center',center,'scale',NaN,'leaves',[], ...
    'splits',zeros(0,7),'active',numel(active),'nextActive',numel(active),'fitSeconds',0);
if t<c.warmup,h.nodes=a;return;end
dist=sort(vecnorm(h.X(h.valid==1,:)-center,2,2));
if ~isempty(dist),m.scale=dist(min(c.maxTraining,end));end
opt.useAllHistory=true;
r=struct('id',0,'count',0,'sampleCount',0,'fit',false,'valid',false,'selected',false, ...
    'reason','insufficient_samples','splitReason','invalid_prediction','decision',[], ...
    'model',[],'x',nan(1,d),'uf',NaN,'paused',false);
L=repmat(r,1,numel(active));
for i=1:numel(active)
    j=active(i);idx=a(j).ids;L(i).id=j;L(i).count=numel(idx);
    if numel(idx)<c.minSamples,continue;end
    opt.sampleCount=min(c.maxTraining,numel(idx));
    clock=tic;
    q=fitLocalUpperQuadratic([h.generation(idx) h.slot(idx) h.X(idx,:) h.UF(idx)],center,t,opt);
    m.fitSeconds=m.fitSeconds+toc(clock);
    L(i).model=q;L(i).sampleCount=size(q.selectedSamples,1);
    L(i).fit=all(isfinite(q.coefficients));L(i).reason=q.reason;
    L(i).x=q.x_pred;L(i).uf=q.predictedUF;
    if ~q.valid,continue;end
    if ~isfinite(q.predictedUF)
        L(i).reason='nonfinite_prediction';
    elseif any(q.x_pred<lb | q.x_pred>ub)
        L(i).reason='outside_problem';
    else
        L(i).valid=true;L(i).reason='valid';
    end
end
% A1 returns UF directly in physical objective units, larger is better.
valid=find([L.valid]);
order=[];
if ~isempty(valid),[~,order]=sortrows([-[L(valid).uf]' valid(:)],[1 2]);end
chosen=[];
for i=reshape(valid(order),1,[])
    if ~keepCooperativeRbfPoint(m.points,L(i).x,max(m.scale,eps),c.dedup)
        L(i).splitReason='duplicate';
    elseif numel(chosen)>=c.maxPoints
        L(i).splitReason='prediction_capacity';
    else
        L(i).selected=true;chosen(end+1)=i;
        m.points(end+1,:)=L(i).x;m.regions(end+1)=L(i).id;
    end
    if ~L(i).selected && numel(valid)>c.maxPoints
        a(L(i).id).active=false;L(i).paused=true;
    end
end
% Invalid or unsplittable leaves still consume capacity. Paused leaves continue
% receiving observations; no reactivation heuristic is used in this version.
remaining=cap-nnz([a.active]);
for i=chosen
    j=L(i).id;b=a(j);
    s=i7BalancedSplit(h.X(b.ids,:),L(i).x,b.lb,b.ub,ub-lb,c.minSamples);
    L(i).decision=s;L(i).splitReason=s.reason;
    if ~s.axis,continue;end
    if remaining==0,L(i).splitReason='active_capacity';continue;end
    remaining=remaining-1;
    kids=numel(a)+(1:2);a(j).axis=s.axis;a(j).cut=s.cut;
    a(j).active=false;a(j).children=kids;a(j).ids=[];
    isLeft=h.X(b.ids,s.axis)<=s.cut;
    for side=1:2
        lo=b.lb;hi=b.ub;
        if side==1,hi(s.axis)=s.cut;subset=b.ids(isLeft);
        else,lo(s.axis)=s.cut;subset=b.ids(~isLeft);end
        a(kids(side))=node(kids(side),j,lo,hi,subset,t);
        h.region(subset)=kids(side);
    end
    m.splits(end+1,:)=[j s.axis s.cut b.count nnz(isLeft) nnz(~isLeft) s.balance(s.axis)];
end
m.leaves=L;m.nextActive=nnz([a.active]);h.nodes=a;
assert(m.nextActive<=cap && m.nextActive==m.active-nnz([L.paused])+size(m.splits,1));
m.reason='no_valid_prediction';
if ~isempty(chosen)
    m.valid=true;m.reason='valid';m.x_pred=m.points(1,:);m.predictedUF=L(chosen(1)).uf;
end
end

function a=node(id,parent,lb,ub,ids,t)
a=struct('id',id,'parent',parent,'children',[0 0],'lb',lb,'ub',ub,'ids',ids(:), ...
    'count',numel(ids),'active',true,'axis',0,'cut',NaN,'created',t);
end
