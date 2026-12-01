function verifyRbfStartStudy(out)
% Check the executed choices and paths on the first seed of each problem.
checks=0;
for smd=1:8
    a=load(fullfile(out,'frozen',sprintf('SMD%d_run01.mat',smd)));
    for t=1:numel(a.states)
        s=a.states{t}; [~,order]=sort(s.values); remain=order(1:100);
        z=vertcat(s.B2.starts.start);
        assert(isequal(z(1,:),s.pool(order(1),:)));
        for j=2:5
            remain(ismember(s.pool(remain,:),z(1:j-1,:),'rows'))=[];
            dist=min(pdist2(s.pool(remain,:),z(1:j-1,:)),[],2);
            [~,k]=max(dist); assert(isequal(s.pool(remain(k),:),z(j,:)));
        end
        z=vertcat(s.B3.starts.start); assert(all(pdist(z)>=.05));
        assert(all(z(1,:)==0) && s.B3.starts(1).source=="center");
        for name=["B1","B2","B3"]
            m=s.(name);
            for j=1:5
                g=m.starts(j); accepted=g.trials(logical(g.trials(:,end)),1:2);
                assert(isequal(accepted,g.path) && size(accepted,1)==g.updates+1 && ...
                    size(g.trials,1)==g.evaluations && isequal(g.z,g.path(end,:)));
            end
        end
        checks=checks+1;
    end
end
save(fullfile(out,'geometry_and_trace_audit.mat'),'checks');
fprintf('%d independent geometry and trajectory checks passed.\n',checks)
end
