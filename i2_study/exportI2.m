function exportI2(problems,runs)
% Per-source-generation model records and per-evaluation-generation outcomes.
if nargin<1,problems=1:8;end
if nargin<2,runs=1:20;end
root=fileparts(fileparts(mfilename('fullpath')));
out=fullfile(root,'results_i2');
old=fullfile(root,'results_cooperative_rbf','SMD1_2_3_4_5_6_7_8_20runs');
for s=problems
    for r=runs
        dest=fullfile(out,'tables',sprintf('SMD%d_run%02d',s,r));
        if ~isfolder(dest),mkdir(dest);end
        runRows=cell(3,1);curves=cell(3,1);
        for v=1:3
            names=["A0" "A1" "I2"];tag=names(v);
            folder=old;if v==3,folder=out;end
            file=fullfile(folder,sprintf('SMD%d_%s_run%02d.mat',s,tag,r));
            a=load(file);ins=a.ins;g=ins.predictionInjectionLog;BI=a.BI;n=numel(g);
            assert(a.meta.seed==20*(s-1)+r && a.meta.variant==tag);
            u=abs(ins.UF-BI.u_fopt);l=abs(ins.LF-BI.l_fopt);
            runRows{v}=table(s,r,a.meta.seed,tag,u,l,ins.UFEs,ins.LFEs,ins.UFEs+ins.LFEs, ...
                a.meta.seconds,string(g(end).termination_reason),u<BI.u_ftol,l<BI.l_ftol, ...
                string(erase(file,[root filesep])),'VariableNames', ...
                {'SMD','run','seed','variant','upper_error','lower_error','UFE','LFE','TFE', ...
                'seconds','termination','upper_success','lower_success','mat_file'});
            ue=abs([ins.record(1:n).UF]'-BI.u_fopt);le=abs([ins.record(1:n).LF]'-BI.l_fopt);
            ue(end)=u;le(end)=l;
            curves{v}=table(repmat(tag,n,1),(1:n)',[g.UFE]',[g.LFE_total]',ue,le, ...
                'VariableNames',{'variant','generation','UFE','LFE','upper_error','lower_error'});
        end
        % The I2 tree retains the final leaf assignment and the original generation.
        h=g(end).next_prediction_model.finalTree;
        A=array2table([h.generation h.slot h.X h.L h.UF h.fit h.rank h.label h.region h.valid], ...
            'VariableNames',{'generation','slot','x1','x2','l1','l2','l3','UF','fitness','rank','label','final_leaf','valid'});
        A.source=h.source;
        N=zeros(7*n,17);L=cell(4*n,11);P=zeros(n*2,16);G=zeros(n,15);B=zeros(0,8);
        ni=0;li=0;pi=0;
        for t=1:n
            e=g(t);m=e.next_prediction_model;
            if ~isempty(m.splits),B=[B;repmat(t,size(m.splits,1),1) m.splits];end
            for a=m.nodes
                ni=ni+1;
                N(ni,:)=[t a.id a.parent a.depth a.lb a.ub a.count a.recent a.positive a.quality ...
                    a.potential a.axis a.cut a.lastCheck a.created];
            end
            k=0;ok=0;valid=0;
            for a=m.leaves
                x=[NaN NaN];uf=NaN;
                if a.attempted,x=a.model.x_pred;uf=a.model.predictedUF;end
                li=li+1;L(li,:)={t,a.id,a.sampleCount,a.attempted,a.fit,a.valid,a.selected,a.reason,x(1),x(2),uf};
                k=k+a.attempted;ok=ok+a.fit;valid=valid+a.valid;
            end
            distance=NaN;
            if e.injected_count==2
                distance=norm(diff(e.upper_entering_lower_search(e.injected_indices,:),1,1));
            end
            G(t,:)=[t max([m.nodes.depth]) nnz([m.nodes.axis]==0) size(m.splits,1) k ok valid ...
                size(m.points,1) e.injected_count distance m.treeSeconds m.fitSeconds t<n m.center];
            for j=1:e.injected_count
                prev=g(t-1).next_prediction_model;slot=e.injected_indices(j);
                parent=NaN;weight=NaN;
                if e.mean_update_applied
                    pos=find(e.selected_parent_indices==slot);parent=double(~isempty(pos));weight=0;
                    if parent,weight=e.parent_recombination_weights(pos);end
                end
                id=prev.regions(j);leaf=prev.leaves([prev.leaves.id]==id);
                pi=pi+1;P(pi,:)=[t j id slot prev.points(j,:) leaf.model.predictedUF ...
                    e.upper_objective_after_true_evaluation(slot) e.population_UF(slot) ...
                    e.post_LF(slot) e.post_RF(slot) e.fitness_rank(slot) parent weight ...
                    prev.nodes(id).quality e.injected_count];
            end
        end
        writetable(A,fullfile(dest,'archive.csv'));
        writetable(array2table(G,'VariableNames',{'generation','depth','leaves','splits','attempted','fitted', ...
            'valid','chosen_next','injected','pair_distance','tree_seconds','fit_seconds','has_next','mean1','mean2'}),fullfile(dest,'generations.csv'));
        writetable(array2table(N(1:ni,:),'VariableNames',{'generation','id','parent','depth','lb1','lb2','ub1','ub2', ...
            'count','recent','positive','quality','potential','axis','cut','last_check','created'}),fullfile(dest,'nodes.csv'));
        writetable(cell2table(L(1:li,:),'VariableNames',{'generation','id','samples','attempted','fitted','valid', ...
            'chosen','reason','x1','x2','pred_UF'}),fullfile(dest,'models.csv'));
        writetable(array2table(B,'VariableNames',{'generation','id','axis','cut','gain','left','right','total'}),fullfile(dest,'splits.csv'));
        writetable(array2table(P(1:pi,:),'VariableNames',{'generation','priority','id','slot','x1','x2','pred_UF', ...
            'raw_UF','UF','LF','RF','rank','parent','weight','quality','injected'}),fullfile(dest,'points.csv'));
        writetable(vertcat(curves{:}),fullfile(dest,'convergence.csv'));
        writetable(vertcat(runRows{:}),fullfile(dest,'runs.csv'));
    end
    fprintf('Exported SMD%d\n',s);
end
end
