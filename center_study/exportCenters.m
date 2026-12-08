function exportCenters(out,problems,nRuns)
if nargin<1,out='results_rbf_centers/full';problems=1:8;nRuns=20;end
addpath('BLEA_D')
folder='SMD1_2_3_4_5_6_7_8_20runs';
old=fullfile('results_cooperative_rbf',folder);
multi=fullfile('results_cooperative_rbf_multipoint',folder);
for smd=problems
 runs={};gens={};centers={};models={};points={};paths={};
 for r=1:nRuns
    seed=(smd-1)*20+r;
    for v=["A0","A1","C1","C2","D1","D3","D4"]
        loc=old;if v=="D4",loc=multi;end
        b=load(fullfile(loc,sprintf('SMD%d_%s_run%02d.mat',smd,v,r)),'BI','meta');
        id=4;if v=="A0",id=0;elseif v=="A1",id=1;end
        expected=nonlinearInjectionProblem(smd,seed,id);expected.recordStartStudy=true;
        if id==4,expected.rbfStartStrategy="B1";expected.rbfHistorySelection='S1';end
        if v=="C2",expected.rbfHistorySelection='S2';end
        if startsWith(v,"D")
            cap=2;if v=="D4",cap=6;end
            expected.predictionInjection.mode=sprintf('K%d',cap);expected.predictionInjection.predictionInjectCount=cap;
            if v~="D1",expected.rbfCooperation=struct('strategies',["S1","S2"],'limits',[cap/2 cap/2]);end
        end
        assert(isequaln(expected,b.BI)&&b.meta.seed==seed&&b.meta.variant==v);
    end
    for v=["E1","E2"]
        a=load(fullfile(out,sprintf('SMD%d_%s_run%02d.mat',smd,v,r)));
        [R,G]=collectNonlinearInjectionRun(a.ins,a.BI,a.meta);
        R.variant(:)=v;G.variant(:)=v;R.TFE=R.UFE+R.LFE;G.TFE=G.UFE+G.LFE;
        runs{end+1}=R;gens{end+1}=G;
        g=a.ins.predictionInjectionLog;
        H=[];
        for i=1:numel(g)
            e=g(i);H=[H;repmat(i,8,1),(1:8)',e.joint_for_cma_update(:,1:2),e.population_UF];
            if e.external_refinement_upper_evaluated,H(end+1,:)=[i,9,e.external_refinement_joint(1:2),e.external_refinement_UF];end
        end
        for t=10:numel(g)-1
            p=g(t).next_prediction_model;e=g(t+1);mu=p.reference;best=p.bestCenter;
            progress=(g(t).UFE-g(10).UFE)/(g(end).UFE-g(10).UFE);
            stage=["early","middle","late"];stage=stage(1+(progress>=1/3)+(progress>=2/3));
            key={smd,r,v,t,stage};q=p.components{end};bm=q.scale;
            if v=="E2"
                m=p.components{1};rm=m.scale;
                overlap=mean(ismember(m.selectedSamples(:,1:2),q.selectedSamples(:,1:2),'rows'));
                iou=areaRatio(mu,rm,best,bm,a.BI.u_lb,a.BI.u_ub);
            else
                % Geometry only, without fitting a second model.
                A=H(H(:,1)>t-10 & H(:,1)<=t,:);
                [~,~,sel]=selectSurrogateHistorySamples(A(:,3:4),A(:,5),mu,1,40,'S1',A(:,1:2));
                rm=sel.physical_distance_max;
                overlap=mean(ismember(sel.sample_ids,q.selectedSamples(:,1:2),'rows'));
                iou=areaRatio(mu,rm,best,bm,a.BI.u_lb,a.BI.u_ub);
            end
            gap=NaN;insideM=NaN;insideB=NaN;dup=NaN;
            if v=="E2" && m.valid && q.valid
                gap=norm(m.points-q.points)/rm;insideM=norm(q.points-mu)<=rm;insideB=norm(m.points-best)<=bm;
                dup=double(gap<=.01);assert(e.injected_count==2-dup);
            end
            centers(end+1,:)=[key,{mu(1),mu(2),best(1),best(2),g(t).generation_best_index,norm(best-mu), ...
                rm,bm,bm/rm,norm(best-mu)/rm,overlap,iou,gap,insideM,insideB,dup,e.injected_count,progress}];
            assert(isequal(p.points,e.upper_after_injection(e.injected_indices,:)));
            for c=1:numel(p.components)
                b=p.components{c};source="best";if v=="E2"&&c==1,source="mean";end
                models(end+1,:)=[key,{source,b.fitValid,string(b.reason),b.scale,string(jsonencode(b.selectedSamples)), ...
                    b.distinctCount,size(b.points,1),nnz(p.componentIndex==c),string(jsonencode(b.points)),string(jsonencode(b.valuesF)), ...
                    b.historySelectionSeconds,b.fitSeconds,b.searchSeconds,b.surrogateEvaluations}];
                for j=1:numel(b.starts)
                    z=b.starts(j);
                    paths(end+1,:)=[key,{source,j,string(z.reason),z.updates,z.evaluations,string(jsonencode(z.path))}];
                end
                for j=find(p.componentIndex==c)
                    slot=e.injected_indices(j);x=p.points(j,:);uf=e.upper_objective_after_true_evaluation(slot);
                    parent=NaN;weight=NaN;
                    if e.mean_update_applied
                        k=find(e.selected_parent_indices==slot);parent=double(~isempty(k));weight=0;
                        if parent,weight=e.parent_recombination_weights(k);end
                    end
                    points(end+1,:)=[key,{source,p.componentRank(j),t+1,slot,x(1),x(2),norm(x-b.reference),norm(x-mu), ...
                        p.valuesF(j),uf,e.raw_LF(slot),e.raw_RF(slot),e.raw_LFE(slot),e.population_UF(slot), ...
                        e.post_LF(slot),e.post_RF(slot),p.valuesF(j)+uf,abs(p.valuesF(j)+uf),e.fitness_rank(slot), ...
                        parent,double(e.generation_best_index==slot),weight}];
                end
            end
        end
    end
 end
 key={'SMD','run_no','variant','source_generation','stage'};
 write(out,smd,'runs',vertcat(runs{:}));write(out,smd,'generations',vertcat(gens{:}));
 write(out,smd,'centers',cell2table(centers,'VariableNames',[key,{'mx','my','bx','by','best_slot','distance','mean_radius','best_radius','radius_ratio','relative_distance','overlap','iou','point_gap','best_in_mean','mean_in_best','duplicate','injected','progress'}]));
 write(out,smd,'models',cell2table(models,'VariableNames',[key,{'source','fit_valid','reason','radius','training_gen_slot_x_y_UF','distinct','outputs','injected','points','predicted_F','selection_seconds','fit_seconds','search_seconds','evaluations'}]));
 write(out,smd,'paths',cell2table(paths,'VariableNames',[key,{'source','start','termination','updates','evaluations','path_z'}]));
 write(out,smd,'points',cell2table(points,'VariableNames',[key,{'source','model_rank','generation','slot','x','y','distance_center','distance_mean','predicted_F','UF','LF','RF','LFE','post_UF','post_LF','post_RF','error_F','abs_error_F','rank','parent','winner','weight'}]));
 fprintf('Export SMD%d OK\n',smd);
end
end
function write(out,smd,name,T)
writetable(T,fullfile(out,sprintf('%s_SMD%d.csv',name,smd)));
end
function ratio=areaRatio(a,r,b,s,lb,ub)
% Integrate vertical slices of both disks clipped by the decision box.
if r<=0||s<=0,ratio=NaN;return;end
b=(b-a)/r;s=s/r;lb=(lb-a)/r;ub=(ub-a)/r;
x=linspace(max(lb(1),min(-1,b(1)-s)),min(ub(1),max(1,b(1)+s)),2049);
h=sqrt(max(0,1-x.^2));k=sqrt(max(0,s^2-(x-b(1)).^2));
l1=max(lb(2),-h);u1=min(ub(2),h);l2=max(lb(2),b(2)-k);u2=min(ub(2),b(2)+k);
inter=max(0,min(u1,u2)-max(l1,l2));
ratio=trapz(inter)/trapz(max(0,u1-l1)+max(0,u2-l2)-inter);
end
