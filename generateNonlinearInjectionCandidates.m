function out=generateNonlinearInjectionCandidates(X,UF,reference,region,kind,limit,seed)
% One fit, one shared coarse screen, five constrained gradient descents.
% The caller supplies the physical bounds and the original S1 normalization.
% The only objective available here is the fitted surrogate.
p=krigingTaylorOptions;
d=numel(reference); radius=region.radius; scale=region.scale;
dedupRadius=.01; % one percent of the S1 sample radius in normalized coordinates
out=struct('modelType',kind,'valid',false,'fitValid',false,'reason','insufficient_samples', ...
    'x_pred',NaN(1,d),'predictedUF',NaN,'points',zeros(0,d),'valuesF',[], ...
    'fitSeconds',0,'searchSeconds',0,'surrogateEvaluations',0,'starts',[], ...
    'acceptedStarts',[],'distinctCount',0,'scale',scale,'reference',reference, ...
    'seed',seed,'mergedPairs',0,'convergedPairs',0,'dedupRadius',dedupRadius);
if size(X,1)~=p.sampleCount || ~all(isfinite([X(:);UF(:)])), return; end
if ~isfinite(scale)||scale<=p.minScaleRelative*max(1,norm(reference))
    out.reason='degenerate_coordinate_scale'; return;
end
if std(UF)<=eps(max(1,max(abs(UF)))), out.reason='degenerate_response_scale'; return; end
clock=tic; m=fitInjectionResponse(X,UF,reference,scale,kind,seed); out.fitSeconds=toc(clock);
out.fitValid=m.valid;
if ~m.valid, out.reason=m.reason; return; end
lo=(region.lower-reference)/scale; hi=(region.upper-reference)/scale;
clock=tic; pool=makePool(d,lo,hi,radius,p.candidateCount,seed);
if size(pool,1)<p.candidateCount
    out.reason='insufficient_feasible_pool'; out.searchSeconds=toc(clock); return;
end
values=nonlinearInjectionResponse(m,pool); out.surrogateEvaluations=numel(values);
[~,order]=sort(values); chosen=[];
for i=order(:)'
    if isfinite(values(i)) && all(vecnorm(pool(chosen,:)-pool(i,:),2,2)>=p.minStartSeparation)
        chosen(end+1)=i; %#ok<AGROW>
        if numel(chosen)==p.startCount, break; end
    end
end
if numel(chosen)<p.startCount
    out.reason='insufficient_distinct_starts'; out.searchSeconds=toc(clock); return
end
for j=1:numel(chosen)
    s=descend(m,pool(chosen(j),:),lo,hi,radius);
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
out.searchSeconds=toc(clock);
end

function pool=makePool(d,lo,hi,radius,n,seed)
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

function s=descend(m,z,lo,hi,radius)
% Projected gradient and Armijo backtracking on a feasible line segment.
% A small move alone never certifies first-order stationarity.
cap=90; maxUpdates=30; gradTol=1e-5; moveTol=1e-9;
[value,g]=nonlinearInjectionResponse(m,z); evals=1; updates=0;
s=struct('start',z,'startValue',value,'z',z,'value',value,'updates',0,'evaluations',0, ...
    'reason','','converged',false,'approximate',false,'boundary',false, ...
    'projectedGradient',NaN,'acceptable',false);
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
        if isfinite(v) && all(isfinite(trialGradient)) && v<=value+1e-4*rate*slope && v<value
            z=candidate; value=v; g=trialGradient; updates=updates+1; accepted=true; break
        end
        rate=rate/2;
    end
    if ~accepted
        if evals>=cap, s.reason='evaluation_limit'; s.approximate=true;
        else, s.reason='step_or_line_search_stalled'; end
        break
    end
end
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
