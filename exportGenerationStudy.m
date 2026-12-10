function exportGenerationStudy(out,problems,nRuns)
if nargin<2,problems=1:8;end
if nargin<3,nRuns=20;end
root=fileparts(mfilename('fullpath')); src=fullfile(root,'results_rbf_start_strategies','SMD1-8_20runs','full');
variants=["C1","C2","F1","F2","F3","F4"];
for smd=problems
 for r=1:nRuns
    fo=fullfile(out,'frozen');fu=fullfile(out,'full');
    old=load(fullfile(src,sprintf('SMD%d_B1_run%02d.mat',smd,r)),'ins');
    snap=load(fullfile(fo,sprintf('SMD%d_run%02d.mat',smd,r)));
    control=load(fullfile(fu,sprintf('SMD%d_C1_run%02d.mat',smd,r)),'ins');
    assert(isequaln(control.ins.record,old.ins.record));
    g=control.ins.predictionInjectionLog;
    states={};pairs={};
    for j=1:numel(snap.states)
        t=j+9; M=snap.states{j}; allX=cellfun(@(m)m.selectedSamples(:,3:4),M,'UniformOutput',false);
        train=vertcat(allX{:});
        for k=1:6
            m=M{k}; [v,~,~]=describe(m,train,g,t);
            states(end+1,:)=[{smd,r,t,variants(k)},v]; %#ok<AGROW>
            for h=k+1:6
                other=M{h}; d=pdist2(m.points,other.points)/m.scale;
                closest=NaN;prop=NaN;first=NaN;
                if ~isempty(d)
                    closest=min(d,[],'all');prop=mean(d(:)<=.01);first=d(1,1);
                end
                overlap=sum(ismember(m.selectedSamples(:,1:2),other.selectedSamples(:,1:2),'rows'))/40;
                pairs(end+1,:)={smd,r,t,variants(k),variants(h),overlap,first,closest,prop,string(jsonencode(d))};
            end
        end
    end
    emit(fo,'models',smd,r,states,modelNames());emit(fo,'pairs',smd,r,pairs, ...
        {'SMD','run','source_generation','strategy1','strategy2','overlap_fraction','p1_distance','closest','duplicate_pair_rate','distances'});
    states={};runs={};G={};C={};I={};
    for name=["A0","A1",variants]
        a=load(fullfile(fu,sprintf('SMD%d_%s_run%02d.mat',smd,name,r)));
        [rr,gg,cc]=collectNonlinearInjectionRun(a.ins,a.BI,a.meta);
        rr.variant(:)=name;rr.TFE=rr.UFE+rr.LFE;gg.variant(:)=name;gg.TFE=gg.UFE+gg.LFE;
        runs{end+1}=rr;G{end+1}=gg;
        g=a.ins.predictionInjectionLog;
        raw=zeros(numel(g)*8,15);
        for ti=1:numel(g)
            e=g(ti); w=nan(8,1);rank=zeros(8,1);
            rank(e.injected_indices)=1:e.injected_count;
            if e.mean_update_applied
                w=zeros(8,1);w(e.selected_parent_indices)=e.parent_recombination_weights(:);
                assert(abs(sum(w)-1)<1e-12);
            end
            raw(8*(ti-1)+(1:8),:)=[repmat(ti,8,1),(1:8)',rank,e.upper_after_injection,e.upper_objective_after_true_evaluation(:),e.raw_LF(:),e.raw_RF(:),e.raw_LFE(:),e.population_UF(:),e.post_LF(:),e.post_RF(:),e.fitness_rank(:),w,double((1:8)'==e.refinement_target)];
        end
        tab=array2table(raw,'VariableNames',{'generation','slot','model_rank','x1','x2','raw_UF','raw_LF','raw_RF','raw_LFE','post_UF','post_LF','post_RF','fitness_rank','weight','refined'});
        tab.SMD=repmat(smd,height(tab),1);tab.run_no=repmat(r,height(tab),1);tab.variant=repmat(name,height(tab),1);I{end+1}=tab;
        if ~isempty(cc)
            cc.variant(:)=name;
            for i=1:height(cc)
                t=cc.generation(i); e=g(t);slot=cc.slot(i);j=cc.model_rank(i);
                cc.weight(i)=raw(8*(t-1)+slot,14); cc.stage(i)=min(3,1+floor(3*(g(t-1).UFE-g(10).UFE)/max(1,g(end).UFE-g(10).UFE)));cc.raw_LF(i)=e.raw_LF(slot);cc.raw_RF(i)=e.raw_RF(slot);cc.post_LF(i)=e.post_LF(slot);
                cc.conditional_lower_gap(i)=NaN;cc.signed_error_F(i)=cc.predicted_F(i)+cc.true_UF(i);
                cc.standard_abs_error(i)=NaN; cc.nearest_train(i)=NaN;cc.outside_hull(i)=NaN;
                cc.beats_P1(i)=NaN;cc.rescues_P1(i)=NaN;cc.distance_P1(i)=NaN;cc.angle_P1(i)=NaN;
                if ismember(name,variants)
                    m=g(t-1).next_prediction_model;z=(m.points-m.reference)/m.scale;Z=m.response.centres;
                    cc.standard_abs_error(i)=abs(cc.signed_error_F(i))/m.commonFScale;
                    cc.nearest_train(i)=min(vecnorm(Z-z(j,:),2,2));
                    h=convhull(Z); cc.outside_hull(i)=~inpolygon(z(j,1),z(j,2),Z(h,1),Z(h,2));
                    if j>1
                        slot1=e.injected_indices(1);cc.beats_P1(i)=cc.true_UF(i)>e.upper_objective_after_true_evaluation(slot1);
                        if e.mean_update_applied,cc.rescues_P1(i)=cc.selected_parent(i)&&~ismember(slot1,e.selected_parent_indices);end
                        cc.distance_P1(i)=norm(z(j,:)-z(1,:));v=m.points-e.cma_mean_before_sampling(1:2);
                        denom=norm(v(j,:))*norm(v(1,:));
                        if denom>0,cc.angle_P1(i)=acosd(max(-1,min(1,dot(v(j,:),v(1,:))/denom)));end
                    end
                end
            end
            C{end+1}=cc;
        end
        if ismember(name,variants)
            for t=10:numel(g)-1
                m=g(t).next_prediction_model;
                v=describe(m,m.selectedSamples(:,3:4),g,t);
                states(end+1,:)=[{smd,r,t,name},v];
            end
        end
    end
    emit(fu,'models',smd,r,states,modelNames());
    for item={{'runs',runs},{'generations',G},{'injected',C},{'individuals',I}}
        v=item{1};a=v{2};write(vertcat(a{:}),fu,v{1},smd,r);
    end
 end
 fprintf('SMD%d exported\n',smd);
end
end
function names=modelNames
names={'SMD','run','source_generation','variant','stage','pool','selected','ids','norm_dist_mean','norm_dist_max', ...
    'pair_mean','nearest_mean','area','duplicate_fraction','duplicate_UF_range_max','UF_best','UF_median','UF_variance', ...
    'train_LF','train_RF','fit_ok','condition','train_RMSE','validation_n','MAE','RMSE','MAE_common_scale','spearman', ...
    'precap_distinct','retained','converged','duplicate_rate','outside_rate','nearest_train','select_sec','fit_sec','gd_sec', ...
    'predicted_F','validation_slots','validation_true_F','validation_predicted_F','train_UF','rank_in_generation','age','dist_radius','train_outside','old_dist','old_outside','radius','center','points','start_sec','reason','common_scale','validation_xy'};
end
function [v,x,y]=describe(m,exclude,g,t)
sel=m.selection;X=m.selectedSamples(:,3:4);uf=m.selectedSamples(:,5);
ids=m.selectedSamples(:,1:2);LF=nan(40,1);RF=LF;
ranks=nan(40,1);
for i=1:40
    slot=ids(i,2);e=g(ids(i,1));
    if slot<=8
        assert(uf(i)==e.population_UF(slot));pop=e.population_UF(:);
        ranks(i)=1+nnz(pop>uf(i))+nnz(pop(1:slot-1)==uf(i));
        LF(i)=e.post_LF(slot);RF(i)=e.post_RF(slot);
    elseif isfield(e,'external_LF'),LF(i)=e.external_LF;RF(i)=e.external_RF;end
end
[~,~,group]=unique(X,'rows');duplicateSpread=max(accumarray(group,uf,[],@(u)max(u)-min(u)));
next=g(t+1);slots=find(strcmp(next.source_labels,'normal'));
slots=slots(~ismember(next.upper_after_injection(slots,:),exclude,'rows'));
x=next.upper_after_injection(slots,:);y=-next.upper_objective_after_true_evaluation(slots);
stage=min(3,1+floor(3*(g(t).UFE-g(10).UFE)/max(1,g(end).UFE-g(10).UFE)));
hullArea=NaN;condN=NaN;tr=NaN;mae=NaN;rmse=NaN;rho=NaN;pred=nan(size(y));outside=NaN;nearest=NaN;dup=NaN;gd=0;
if m.fitValid
    f=m.response; Z=f.centres; condN=f.condition;
    [h,hullArea]=convhull(Z);tr=sqrt(mean((f.FMean+f.FScale*nonlinearInjectionResponse(f,Z)+uf).^2));
    if ~isempty(y)
        pred=f.FMean+f.FScale*nonlinearInjectionResponse(f,(x-m.reference)/m.scale);
        mae=mean(abs(pred-y));rmse=sqrt(mean((pred-y).^2));
        if numel(y)>=3 && range(pred)>0 && range(y)>0,rho=corr(pred,y,'type','Spearman');end
    end
    if ~isempty(m.points)
        z=(m.points-m.reference)/m.scale;outside=mean(~inpolygon(z(:,1),z(:,2),Z(h,1),Z(h,2)));
        nearest=mean(min(pdist2(z,Z),[],2));
    end
end
conv=0;
if isfield(m,'historySelectionSeconds'),historyTime=m.historySelectionSeconds;
else,historyTime=m.selectionSeconds;end % First study archives used this field for history selection.
if ~isempty(m.starts)
    dup=mean(pdist(vertcat(m.starts.z))<=.01);gd=m.descentSeconds;conv=sum([m.starts.converged]);
end
age=t-ids(:,1);dist=vecnorm(X-m.reference,2,2)/m.scale;early=age>=5;
startTime=NaN;if isfield(m,'historySelectionSeconds')&&isfield(m,'selectionSeconds'),startTime=m.selectionSeconds;end
v={stage,sel.pool_count,sel.selected_count,string(jsonencode(ids)),sel.distance_mean/m.scale,sel.distance_max/m.scale, ...
    sel.pairwise_distance_mean/m.scale,sel.nearest_neighbor_distance_mean/m.scale,hullArea,1-numel(unique(group))/40, ...
    duplicateSpread,max(uf),median(uf),var(uf,1),string(jsonencode(LF)),string(jsonencode(RF)),m.fitValid,condN,tr,numel(y), ...
    mae,rmse,mae/m.commonFScale,rho,m.distinctCount,size(m.points,1),conv,dup,outside,nearest,historyTime,m.fitSeconds,gd, ...
    string(jsonencode(m.valuesF)),string(jsonencode(slots)),string(jsonencode(y)),string(jsonencode(pred)), ...
    string(jsonencode(uf)),string(jsonencode(ranks)),string(jsonencode(age)),string(jsonencode(dist)),mean(dist>1+1e-12), ...
    mean(dist(early)),mean(dist(early)>1+1e-12),m.scale,string(jsonencode(m.reference)),string(jsonencode(m.points)),startTime,string(m.reason),m.commonFScale,string(jsonencode(x))};
end
function emit(folder,name,smd,r,rows,names)
write(cell2table(rows,'VariableNames',names),folder,name,smd,r)
end
function write(T,folder,name,smd,r)
file=fullfile(folder,sprintf('%s_SMD%d.csv',name,smd));
if r==1,writetable(T,file);else,writetable(T,file,'WriteMode','append','WriteVariableNames',false);end
end
