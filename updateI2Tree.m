function [tree,m]=updateI2Tree(tree,e,center,t,lb,ub,c,opt)
% Append one row per evaluated population member. IDs index the persistent archive.
timer=tic;
dim=numel(center);
if isempty(tree)
    tree.nodes=newNode(1,0,0,lb,ub,[],0);
    tree.X=zeros(0,dim); tree.L=zeros(0,size(e.joint_for_cma_update,2)-dim);
    tree.UF=[]; tree.fit=[]; tree.generation=[]; tree.slot=[]; tree.rank=[];
    tree.label=[]; tree.source={}; tree.region=[]; tree.valid=[];
end
n=numel(e.population_UF);
allowCrossLeaf=isfield(c,'allowCrossLeaf') && c.allowCrossLeaf;
ids=numel(tree.UF)+(1:n)';
tree.X(ids,:)=e.joint_for_cma_update(:,1:dim);
tree.L(ids,:)=e.joint_for_cma_update(:,dim+1:end);
tree.UF(ids,1)=e.population_UF;
tree.fit(ids,1)=e.population_fit;
tree.rank(ids,1)=e.fitness_rank;
if isfield(c,'useParentLabels') && c.useParentLabels
    % Same post-refinement fitness order as updateCMAES, including ties.
    % The last generation is ranked too but its model is never injected.
    assert(e.tree_parent_count/n==c.minQuality,'Mismatched parent fraction and quality threshold.');
    tree.label(ids,1)=e.fitness_rank<=e.tree_parent_count;
else
    tree.label(ids,1)=e.fitness_rank<=floor(n*c.eliteFraction);
end
tree.generation(ids,1)=t;
tree.slot(ids,1)=(1:n)';
tree.source(ids,1)=e.source_labels(:);
tree.valid(ids,1)=all(isfinite(e.joint_for_cma_update),2) & isfinite(e.population_UF(:)) & ...
    isfinite(e.population_fit(:)) & all(tree.X(ids,:)>=lb & tree.X(ids,:)<=ub,2);
tree.region(ids,1)=0;
for k=ids(tree.valid(ids)==1)'
    j=1;
    while true
        tree.nodes(j).ids(end+1,1)=k;
        if tree.nodes(j).axis==0,break;end
        j=tree.nodes(j).children(1+(tree.X(k,tree.nodes(j).axis)>tree.nodes(j).cut));
    end
    tree.region(k)=j;
end
nodes=tree.nodes;
for j=1:numel(nodes)
    nodes(j)=refresh(nodes(j),tree,t,c);
end
leaves=find([nodes.axis]==0);
leafCount=numel(leaves);
splits=zeros(0,7);
if t>=c.warmup
    for j=leaves
        a=nodes(j); count=numel(a.ids);
        if leafCount>=c.maxLeaves || a.depth>=c.maxDepth || count<c.minParent || ...
                (j~=1 && ~a.potential) || ...
                ((j~=1 || a.lastCheck>0) && count-a.lastCheck<c.checkEvery)
            continue
        end
        nodes(j).lastCheck=count;
        [axis,cut,gain]=bestSplit(tree.X(a.ids,:),tree.label(a.ids),c.minChild);
        nodes(j).lastGain=gain;
        if axis==0 || gain<c.minGain,continue;end
        isLeft=tree.X(a.ids,axis)<=cut;
        children=numel(nodes)+(1:2);
        nodes(j).axis=axis; nodes(j).cut=cut; nodes(j).children=children;
        for side=1:2
            lo=a.lb;hi=a.ub;
            if side==1,hi(axis)=cut;subset=a.ids(isLeft);
            else,lo(axis)=cut;subset=a.ids(~isLeft);end
            child=newNode(children(side),j,a.depth+1,lo,hi,subset,t);
            nodes(child.id)=refresh(child,tree,t,c);
            tree.region(subset)=child.id;
        end
        leafCount=leafCount+1;
        splits(end+1,:)=[j axis cut gain nnz(isLeft) nnz(~isLeft) count];
    end
end
tree.nodes=nodes;
snapshot=rmfield(nodes,'ids');
m=struct('valid',false,'reason','warmup','x_pred',nan(1,dim),'predictedUF',NaN, ...
    'points',zeros(0,dim),'regions',[],'nodes',snapshot,'splits',splits,'center',center, ...
    'treeSeconds',toc(timer),'fitSeconds',0,'leaves',[],'scale',NaN);
if allowCrossLeaf,m.destinationRegions=[];end
if t<c.warmup,return;end
% Same common scalar as A1's nearest-neighbour coordinates for cross-leaf distances.
dist=sort(vecnorm(tree.X(logical(tree.valid),:)-center,2,2));
if ~isempty(dist),m.scale=dist(min(c.maxTraining,end));end
leaves=find([nodes.axis]==0);
[~,order]=sortrows([-[nodes(leaves).quality]' -[nodes(leaves).recent]' leaves'],[1 2 3]);
opt.useAllHistory=true;
m.reason='no_valid_region';
for j=leaves(order(:)')
    a=nodes(j);
    r=struct('id',j,'reason','insufficient_recent','attempted',false,'fit',false, ...
        'valid',false,'selected',false,'fitSeconds',0,'model',[],'sampleCount',0);
    if a.recent<c.minRecent
        r.reason='insufficient_recent';
    elseif ~a.potential
        r.reason='low_recent_quality';
    elseif a.count<c.minTraining
        r.reason='insufficient_training';
    else
        r.attempted=true;
        idx=a.ids;
        train=[tree.generation(idx),tree.slot(idx),tree.X(idx,:),tree.UF(idx)];
        opt.sampleCount=min(c.maxTraining,a.count);
        clock=tic;
        q=fitLocalUpperQuadratic(train,center,t,opt);
        r.fitSeconds=toc(clock);
        m.fitSeconds=m.fitSeconds+r.fitSeconds;
        r.sampleCount=size(q.selectedSamples,1);
        r.fit=all(isfinite(q.coefficients));
        r.model=q; r.reason=q.reason;
        % A1 maximizes UF. Its chol(-H) checks positive definiteness for F=-UF.
        if q.valid
            x=q.x_pred;
            if ~isfinite(q.predictedUF)
                r.reason='nonfinite_prediction_value';
            elseif any(x<lb | x>ub)
                r.reason='outside_problem';
            elseif ~allowCrossLeaf && route(nodes,x)~=j
                r.reason='outside_leaf';
            else
                r.valid=true;
                if size(m.points,1)>=c.maxPoints
                    r.reason='injection_limit';
                elseif ~keepCooperativeRbfPoint(m.points,x,m.scale,c.dedup)
                    r.reason='duplicate';
                else
                    m.points(end+1,:)=x;
                    m.regions(end+1)=j;
                    % Use the source generation's partition for both IDs.
                    if allowCrossLeaf
                        m.destinationRegions(end+1)=route(nodes,x);
                    end
                    r.selected=true;
                    if ~m.valid
                        m.valid=true;m.reason='valid';m.x_pred=x;m.predictedUF=q.predictedUF;
                    end
                end
            end
        end
    end
    m.leaves=[m.leaves r];
end
end

function a=newNode(id,parent,depth,lb,ub,ids,t)
a=struct('id',id,'parent',parent,'children',[0 0],'depth',depth,'lb',lb,'ub',ub, ...
    'ids',ids(:),'count',numel(ids),'recent',0,'positive',0,'quality',NaN, ...
    'potential',false,'axis',0,'cut',NaN,'lastCheck',numel(ids),'lastGain',NaN,'created',t);
end

function a=refresh(a,tree,t,c)
a.count=numel(a.ids);
recent=a.ids(tree.generation(a.ids)>t-c.window);
a.recent=numel(recent);a.positive=sum(tree.label(recent));
a.quality=a.positive/max(a.recent,1);
if ~a.recent,a.quality=NaN;end
a.potential=a.recent>=c.minRecent && a.quality>=c.minQuality;
end

function [axis,cut,gain]=bestSplit(X,y,minChild)
% Cumulative class counts evaluate every distinct admissible boundary.
axis=0;cut=NaN;gain=-Inf;
n=numel(y);total=sum(y);gini=@(p)2*p.*(1-p);
for j=1:size(X,2)
    [z,order]=sort(X(:,j));
    k=find(z(1:end-1)<z(2:end));
    k=k(k>=minChild & n-k>=minChild);
    if isempty(k),continue;end
    cumulative=cumsum(y(order));left=cumulative(k);
    scores=gini(total/n)-(k.*gini(left./k)+(n-k).*gini((total-left)./(n-k)))/n;
    [value,i]=max(scores);
    if value>gain
        gain=value;axis=j;h=k(i);
        cut=z(h)+(z(h+1)-z(h))/2;
        if cut==z(h+1),cut=z(h);end
    end
end
end

function j=route(nodes,x)
j=1;
while nodes(j).axis~=0
    j=nodes(j).children(1+(x(nodes(j).axis)>nodes(j).cut));
end
end
