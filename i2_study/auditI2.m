function auditI2()
% Replay saved assignments without running either objective or the optimizer.
root=fullfile(fileparts(fileparts(mfilename('fullpath'))),'results_i2');
audit=zeros(160,8);
for seed=1:160
    s=ceil(seed/20);r=seed-20*(s-1);
    a=load(fullfile(root,sprintf('SMD%d_I2_run%02d.mat',s,r)));
    g=a.ins.predictionInjectionLog;h=g(end).next_prediction_model.finalTree;
    c=a.BI.i2;N=numel(g);ids=zeros(N*4*c.maxTraining,7);row=0;
    models=0;splitCount=0;incorrect=0;
    assigned=zeros(8*N,1);
    for t=1:N
        m=g(t).next_prediction_model;
        n=8*t;nodeIDs=ones(n,1);
        [~,ord]=sort(g(t).population_fit,'descend');
        assert(isequal(g(t).fitness_rank(ord),(1:8)'));
        for b=m.nodes
            ix=find(nodeIDs==b.id);
            assert(numel(ix)==b.count);
            recent=ix(h.generation(ix)>t-c.window);
            assert(numel(recent)==b.recent && sum(h.label(recent))==b.positive);
            if b.axis~=0
                isLeft=h.X(ix,b.axis)<=b.cut;
                nodeIDs(ix(isLeft))=b.children(1);nodeIDs(ix(~isLeft))=b.children(2);
                if m.nodes(b.children(1)).created==t
                    splitCount=splitCount+1;
                    gain=bestGain(h.X(ix,:),h.label(ix),c.minChild);
                    assert(abs(gain-b.lastGain)<1e-12 && gain>=c.minGain);
                    assert(min(sum(isLeft),sum(~isLeft))>=c.minChild);
                end
            end
        end
        assigned(n-7:n)=nodeIDs(n-7:n);
        if t<c.warmup,continue;end
        for leaf=m.leaves
            b=m.nodes(leaf.id);
            active=b.recent>=c.minRecent && b.positive>=c.minQuality*b.recent && b.count>=c.minTraining;
            assert(active==leaf.attempted);
            if ~active,continue;end
            models=models+1;
            ix=find(nodeIDs==b.id);
            [~,order]=sort(sqrt(sum((h.X(ix,:)-m.center).^2,2)));
            k=min(numel(ix),c.maxTraining);chosen=ix(order(1:k));
            expected=[h.generation(chosen) h.slot(chosen) h.X(chosen,:) h.UF(chosen)];
            assert(isequal(expected,leaf.model.selectedSamples));
            ids(row+(1:k),:)=[repmat([s r seed t b.id],k,1) expected(:,1:2)];
            row=row+k;
        end
        if t==N,continue;end
        e=g(t+1);
        assert(isequal(e.upper_entering_lower_search(e.injected_indices,:),m.points));
        for j=1:numel(m.regions)
            leaf=m.leaves([m.leaves.id]==m.regions(j));
            assert(leaf.selected && leaf.valid && all(eig(-leaf.model.H)>0));
            slot=e.injected_indices(j);
            incorrect=incorrect+any(h.X(n+slot,:)~=m.points(j,:));
        end
    end
    assert(incorrect==0 && isequal(nodeIDs,h.region));
    folder=fullfile(root,'tables',sprintf('SMD%d_run%02d',s,r));
    writetable(array2table(ids(1:row,:),'VariableNames',{'SMD','run','seed','generation','leaf','sample_generation','slot'}),fullfile(folder,'training_ids.csv'));
    writetable(table(h.generation,h.slot,assigned,'VariableNames',{'generation','slot','leaf_after_update'}),fullfile(folder,'region_membership.csv'));
    audit(seed,:)=[s r seed N models splitCount sum([g.injected_count]) incorrect];
end
writetable(array2table(audit,'VariableNames',{'SMD','run','seed','generations','models','splits','injected','coordinate_mismatches'}),fullfile(root,'audit.csv'));
disp(sum(audit(:,4:end),1));
end

function gain=bestGain(X,y,minChild)
% Independent check via within-child means rather than the training code's cumulative sums.
n=numel(y);gain=-Inf;
for j=1:size(X,2)
    [z,order]=sort(X(:,j));labels=y(order);
    for k=minChild:n-minChild
        if z(k)==z(k+1),continue;end
        score=2*k*(n-k)/n^2*(mean(labels(1:k))-mean(labels(k+1:end)))^2;
        gain=max(gain,score);
    end
end
end
