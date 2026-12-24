function auditI7()
% Independent replay of partitions, selection and model provenance. No evaluations.
root=fileparts(fileparts(mfilename('fullpath')));
out=fullfile(root,'results_i7');
counts=zeros(160,6);
for s=1:8
    for r=1:20
        a=load(fullfile(out,sprintf('SMD%d_I7_run%02d.mat',s,r)),'ins','BI','meta');
        c=a.BI.i7;g=a.ins.predictionInjectionLog;h=g(end).next_prediction_model.finalTree;
        lo=a.BI.u_lb;hi=a.BI.u_ub;span=hi-lo;
        ids=ones(size(h.UF));active=1;last=1;
        nm=0;np=0;nb=0;
        for t=c.warmup:numel(g)
            m=g(t).next_prediction_model;L=m.leaves;
            assert(isequal(active(:),[L.id]'));
            for z=L
                rows=find(ids==z.id & h.generation<=t & h.valid);
                assert(numel(rows)==z.count);
                [~,ix]=sort(vecnorm(h.X(rows,:)-m.center,2,2));
                obs=rows(ix(1:z.sampleCount));
                assert(isequal(sortrows([h.generation(obs) h.slot(obs)]),sortrows(z.model.selectedSamples(:,1:2))));
            end
            eligible=L([L.valid]);sel=[];points=zeros(0,2);
            [~,ord]=sort([eligible.uf],'descend');
            for ix=ord(:)'
                z=eligible(ix);
                if any(vecnorm(points-z.x,2,2)<=c.dedup*max(m.scale,eps)),continue;end
                points(end+1,:)=z.x;sel(end+1)=z.id;
                if numel(sel)==c.maxPoints,break;end
            end
            assert(isequal(sel,m.regions) && isequal(points,m.points));
            if t<numel(g)
                next=g(t+1);
                assert(isequal(next.upper_entering_lower_search(next.injected_indices,:),points));
                nm=nm+numel(L);np=np+size(points,1);nb=nb+size(m.splits,1);
            end
            active=setdiff(active,[L([L.paused]).id]);
            for i=1:size(m.splits,1)
                b=m.splits(i,:);j=b(1);x=L([L.id]==j).x;region=h.nodes(j);
                assert(all(x>region.lb & x<region.ub) && ismember(j,sel));
                rows=find(ids==j & h.generation<=t & h.valid);
                left=sum(h.X(rows,:)<=x,1);small=min(left,numel(rows)-left);
                axes=find(small==max(small));
                widths=(region.ub-region.lb)./span;
                [~,k]=max(widths(axes));dim=axes(k);
                assert(b(2)==dim && b(3)==x(dim) && b(4)==numel(rows) && b(5)==left(dim));
                assert(small(dim)>=c.minSamples && b(7)==small(dim)/(numel(rows)-small(dim)));
                kids=last+(1:2);last=last+2;
                assert(isequal(region.children,kids));
                ix=find(ids==j);
                ids(ix)=kids(1)+(h.X(ix,dim)>b(3));
                active=sort([reshape(setdiff(active,j),1,[]) kids]);
            end
            assert(numel(active)==m.nextActive && m.nextActive<=2*c.maxPoints);
        end
        assert(isequal(ids,h.region));
        counts(a.meta.seed,:)=[s r numel(g)-c.warmup nm np nb];
    end
end
writetable(array2table(counts,'VariableNames',{'SMD','run','rounds','models','injected','splits'}),fullfile(out,'audit.csv'));
disp(sum(counts(:,3:end),1));
end
