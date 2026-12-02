function out=searchInjectionResponse(out,m,region,p,pool,values,poolSeconds,context)
% Apply the same descent, acceptance, merge and retention to every start policy.
reference=out.reference; scale=out.scale; radius=region.radius;
limit=context.limit; detailed=isfield(context,'strategy'); dedupRadius=out.dedupRadius;
lo=(region.lower-reference)/scale; hi=(region.upper-reference)/scale;
clock=tic;
if size(pool,1)<p.candidateCount
    out.reason='insufficient_feasible_pool'; out.searchSeconds=poolSeconds+toc(clock); return;
end
if detailed, selectionClock=tic; end
out.surrogateEvaluations=numel(values);
[~,order]=sort(values);
requiredStarts=p.startCount;
if detailed && strcmp(context.strategy,'historical_means')
    [locations,gen,status]=selectHistoricalMeanStarts(context.meanHistory,reference,scale,region);
    out.meanStartGenerations=gen;
    out.meanStartStatus=status;
    requiredStarts=1;
    source=repmat("historical_mean",numel(gen),1);
else
    [locations,source,knowledge]=selectRbfDescentStarts(pool,values,order,p,context,lo,hi,radius);
    if detailed, out.knowledge=knowledge; end
end
if detailed
    out.poolSeconds=poolSeconds;
    out.selectionSeconds=toc(selectionClock); out.descentSeconds=0;
end
if size(locations,1)<requiredStarts
    out.reason='insufficient_distinct_starts'; out.searchSeconds=poolSeconds+toc(clock); return
end
for j=1:size(locations,1)
    if detailed, descentClock=tic; end
    s=descend(m,locations(j,:),lo,hi,radius,detailed);
    if detailed
        s.seconds=toc(descentClock); out.descentSeconds=out.descentSeconds+s.seconds;
        s.source=source(j); s.poolRank=1+nnz(values<s.startValue);
        [distance,match]=min(vecnorm(pool-s.start,2,2));
        if distance==0, s.poolRank=find(order==match,1); end
    end
    physical=reference+scale*s.z;
    % Approximate endpoints must improve their start and match or beat
    % the best of the original 200 coarse candidates.
    s.acceptable=(s.converged || (s.approximate && s.value<s.startValue && ...
        s.value<=values(order(1)))) && all(isfinite(physical)) && ...
        all(physical>=region.lower & physical<=region.upper) && norm(s.z)<=radius+1e-12;
    if j==1, starts=s; else, starts(j)=s; end %#ok<AGROW>
end
out.starts=starts;
out.surrogateEvaluations=out.surrogateEvaluations+sum([starts.evaluations]);
conv=find([starts.converged]); out.convergedPairs=numel(conv)*(numel(conv)-1)/2;
for j=2:numel(conv)
    out.mergedPairs=out.mergedPairs+sum(vecnorm(vertcat(starts(conv(1:j-1)).z)-starts(conv(j)).z,2,2)<=dedupRadius);
end
ids=find([starts.acceptable]); [~,idx]=sort([starts(ids).value]); uniqueIds=[];
for i=ids(idx)
    if isempty(uniqueIds)||all(vecnorm(vertcat(starts(uniqueIds).z)-starts(i).z,2,2)>dedupRadius)
        uniqueIds(end+1)=i; %#ok<AGROW>
    end
end
out.distinctCount=numel(uniqueIds);
out.acceptedStarts=uniqueIds(1:min(limit,numel(uniqueIds)));
if isempty(uniqueIds)
    out.reason='no_valid_distinct_endpoint';
else
    selected=starts(out.acceptedStarts);
    out.points=reference+scale*vertcat(selected.z);
    out.valuesF=m.FMean+m.FScale*[selected.value]';
    out.x_pred=out.points(1,:); out.predictedUF=-out.valuesF(1);
    out.valid=true; out.reason='valid';
end
out.searchSeconds=poolSeconds+toc(clock);
end

function s=descend(m,z,lo,hi,radius,detailed)
% Projected gradient and Armijo backtracking on a feasible line segment.
% A small move alone never certifies first-order stationarity.
cap=90; maxUpdates=30; gradTol=1e-5; moveTol=1e-9;
[value,g]=nonlinearInjectionResponse(m,z); evals=1; updates=0;
s=struct('start',z,'startValue',value,'z',z,'value',value,'updates',0,'evaluations',0, ...
    'reason','','converged',false,'approximate',false,'boundary',false, ...
    'projectedGradient',NaN,'acceptable',false);
if detailed
    path=zeros(maxUpdates+1,numel(z)); path(1,:)=z;
    trials=zeros(cap,numel(z)+3); trials(1,:)=[z,value,0,1];
end
while true
    if ~all(isfinite([value,g])), s.reason='nonfinite'; break; end
    step=project(z-g,lo,hi,radius)-z; s.projectedGradient=norm(step);
    if s.projectedGradient<=gradTol, s.reason='stationary'; s.converged=true; break; end
    if updates>=maxUpdates, s.reason='iteration_limit'; s.approximate=true; break; end
    if evals>=cap, s.reason='evaluation_limit'; s.approximate=true; break; end
    slope=dot(g,step); rate=1; accepted=false;
    while evals<cap && rate*norm(step)>moveTol
        candidate=z+rate*step;
        [v,trialGradient]=nonlinearInjectionResponse(m,candidate); evals=evals+1;
        if detailed, trials(evals,:)=[candidate,v,rate,0]; end
        if isfinite(v) && all(isfinite(trialGradient)) && v<=value+1e-4*rate*slope && v<value
            z=candidate; value=v; g=trialGradient; updates=updates+1; accepted=true;
            if detailed, path(updates+1,:)=z; trials(evals,end)=1; end
            break
        end
        rate=rate/2;
    end
    if ~accepted
        if evals>=cap, s.reason='evaluation_limit'; s.approximate=true;
        else, s.reason='step_or_line_search_stalled'; end
        break
    end
end
if detailed, s.path=path(1:updates+1,:); s.trials=trials(1:evals,:); end
s.z=z; s.value=value; s.updates=updates; s.evaluations=evals;
s.boundary=norm(z)>=radius-1e-6 || any(z<=lo+1e-6 | z>=hi-1e-6);
end

function x=project(y,lo,hi,radius)
% Exact Euclidean projection onto the intersection of a box and l2 ball:
% x=clip(t*y,lo,hi), t in [0,1], chosen to satisfy the active ball.
x=min(hi,max(lo,y)); if norm(x)<=radius, return; end
radial=y*(radius/norm(y));
if all(radial>=lo & radial<=hi), x=radial; return; end
a=0; b=1;
for i=1:50
    t=(a+b)/2;
    if norm(min(hi,max(lo,t*y)))<=radius, a=t; else, b=t; end
end
x=min(hi,max(lo,a*y));
end
