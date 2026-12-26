function exportI10()
% Export measured results only. Models on terminal generations are not opportunities.
root=fileparts(fileparts(mfilename('fullpath')));out=fullfile(root,'results_i10');
old=fullfile(root,'results_cooperative_rbf','SMD1_2_3_4_5_6_7_8_20runs');
R=cell(640,1);A=cell(160,1);G=A;M=A;P=A;B=A;V=A;
names=["A0","A1","I7","I10"];
for s=1:8
    for r=1:20
        seed=(s-1)*20+r;
        for v=1:4
            dir=old;if v==3,dir=fullfile(root,'results_i7');elseif v==4,dir=out;end
            f=fullfile(dir,sprintf('SMD%d_%s_run%02d.mat',s,names(v),r));
            a=load(f,'ins','BI','meta');ins=a.ins;g=ins.predictionInjectionLog;BI=a.BI;
            assert(a.meta.seed==seed && a.meta.variant==names(v) && a.meta.run==r);
            u=abs(ins.UF-BI.u_fopt);l=abs(ins.LF-BI.l_fopt);
            R{(seed-1)*4+v}=table(s,r,seed,names(v),u,l,ins.UFEs,ins.LFEs,ins.UFEs+ins.LFEs, ...
                a.meta.seconds,string(g(end).termination_reason),'VariableNames', ...
                {'SMD','run','seed','variant','upper_error','lower_error','UFE','LFE','TFE','seconds','termination'});
        end
        h=g(end).next_prediction_model.finalTree;
        n=numel(g);C=BI.i10;K=C.maxPoints;
        T=array2table([h.generation h.slot h.X h.UF h.region h.valid], ...
            'VariableNames',{'generation','slot','x1','x2','UF','final_region','valid'});
        T.source=h.source;A{seed}=identify(T,s,r,seed);
        gen=zeros(n,19);vc=zeros(n*2*K,19);messages=strings(n*2*K,2);vi=0;models=zeros(n*2*K,22);points=zeros(K*n,15);splits=zeros(K*n,8);
        why=strings(n*2*K,2);li=0;pi=0;ni=0;
        for t=1:n
            e=g(t);m=e.next_prediction_model;
            ue=abs(ins.record(t).UF-BI.u_fopt);le=abs(ins.record(t).LF-BI.l_fopt);
            if t==n,ue=u;le=l;end
            fit=0;valid=0;dups=0;paused=0;
            if t>=C.warmup
                L=m.leaves;fit=nnz([L.fit]);valid=nnz([L.valid]);
                dups=nnz(strcmp({L.splitReason},'duplicate'));paused=nnz([L.paused]);
                assert(numel(L)==m.active);
                for z=L
                    region=h.nodes(z.id);
                    assert(region.created<t && (region.axis==0 || h.nodes(region.children(1)).created>=t));
                    cond=NaN;rk=NaN;side=nan(1,6);
                    if ~isempty(z.model)
                        cond=z.model.designCondition;rk=z.model.designRank;
                        train=z.model.selectedSamples;
                        assert(all(train(:,1)<=t) && all(train(:,3:4)>=region.lb & train(:,3:4)<=region.ub,'all'));
                    end
                    if ~isempty(z.decision)
                        w=z.decision;side=[w.left w.right w.balance];
                        for j=1:2
                            vi=vi+1;
                            vc(vi,:)=[t z.id j z.x(j) w.left(j) w.right(j) ...
                                reshape(w.pred(j,1,:),1,2) w.uf(j,1) w.valid(j,1) ...
                                reshape(w.pred(j,2,:),1,2) w.uf(j,2) w.valid(j,2) ...
                                w.axis w.axis==j region.children t<n];
                            messages(vi,:)=w.why(j,:);
                            if w.axis==0,vc(vi,17:18)=0;end
                        end
                    end
                    li=li+1;
                    models(li,:)=[t z.id z.count z.sampleCount z.fit z.valid z.selected z.paused ...
                        z.x z.uf cond rk m.scale side t<n region.created];
                    why(li,:)=[string(z.reason) string(z.splitReason)];
                end
                for b=m.splits'
                    ni=ni+1;splits(ni,:)=[t b'];
                end
            end
            gen(t,:)=[t e.UFE e.LFE_total ue le m.active m.nextActive size(m.splits,1) ...
                fit valid dups paused size(m.points,1) e.injected_count m.fitSeconds t<n m.trialFits m.trialSeconds m.active-paused];
            for j=1:e.injected_count
                prev=g(t-1).next_prediction_model;slot=e.injected_indices(j);
                z=prev.leaves([prev.leaves.id]==prev.regions(j));
                assert(z.selected && isequal(z.x,e.upper_entering_lower_search(slot,:)));
                parent=NaN;weight=NaN;
                if e.mean_update_applied
                    pos=find(e.selected_parent_indices==slot);parent=double(~isempty(pos));weight=0;
                    if parent,weight=e.parent_recombination_weights(pos);end
                end
                pi=pi+1;
                points(pi,:)=[t j z.id slot z.x z.uf e.upper_objective_after_true_evaluation(slot) ...
                    e.population_UF(slot) e.post_LF(slot) e.post_RF(slot) e.fitness_rank(slot) parent weight e.injected_count];
            end
        end
        U=array2table(vc(1:vi,:),'VariableNames',{'generation','region','axis','cut','left','right', ...
            'lx1','lx2','left_UF','left_valid','rx1','rx2','right_UF','right_valid', ...
            'chosen_axis','selected','child1','child2','has_next'});
        U.left_reason=messages(1:vi,1);U.right_reason=messages(1:vi,2);
        V{seed}=identify(U,s,r,seed);
        G{seed}=identify(array2table(gen,'VariableNames',{'generation','UFE','LFE','upper_error','lower_error', ...
            'active','next_active','splits','fitted','valid','duplicates','paused','chosen_next','injected','fit_seconds','has_next','trial_fits','trial_seconds','awake'}),s,r,seed);
        T=array2table(models(1:li,:),'VariableNames',{'generation','region','available','trained','fit','valid', ...
            'chosen','paused','x1','x2','pred_UF','condition','design_rank','scale','left1','left2','right1','right2', ...
            'balance1','balance2','has_next','created'});
        T.reason=why(1:li,1);T.split_reason=why(1:li,2);M{seed}=identify(T,s,r,seed);
        P{seed}=identify(array2table(points(1:pi,:),'VariableNames',{'generation','priority','region','slot','x1','x2','pred_UF', ...
            'raw_UF','UF','LF','RF','rank','parent','weight','injected'}),s,r,seed);
        B{seed}=identify(array2table(splits(1:ni,:),'VariableNames', ...
            {'generation','region','axis','cut','total','left','right','balance'}),s,r,seed);
    end
    fprintf('Exported SMD%d\n',s);
end
sets={R,A,G,M,P,B,V};labels={'runs','archive','generations','models','points','splits','trials'};
for i=1:numel(sets)
    list=sets{i};writetable(vertcat(list{:}),fullfile(out,[labels{i} '.csv']));
end
save(fullfile(out,'study.mat'),'R','A','G','M','P','B','V','C','-v7.3');
end

function x=identify(x,s,r,seed)
x=addvars(x,repmat(s,height(x),1),repmat(r,height(x),1),repmat(seed,height(x),1), ...
    'Before',1,'NewVariableNames',{'SMD','run','seed'});
end
