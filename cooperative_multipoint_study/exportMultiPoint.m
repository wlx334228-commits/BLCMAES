function exportMultiPoint(out,problems,nRuns)
% Offline only. Model t is used at t+1; the last fitted model has no outcomes.
if nargin<2,problems=1:8;end
if nargin<3,nRuns=20;end
root=fileparts(fileparts(mfilename('fullpath')));addpath(root,fullfile(root,'BLEA_D'));
old=fullfile(root,'results_cooperative_rbf','SMD1_2_3_4_5_6_7_8_20runs');
controls=readtable(fullfile(old,'runs.csv'),'TextType','string');
for smd=problems
    R=cell(nRuns,1);GEN=R;POP=R;MODEL=R;DESC=R;PAIRS=R;
    for r=1:nRuns
        a=load(fullfile(out,sprintf('SMD%d_D4_run%02d.mat',smd,r)));
        verifyControls(old,controls,a);
        [R{r},G]=collectNonlinearInjectionRun(a.ins,a.BI,a.meta);
        R{r}.variant(:)="D4";R{r}.TFE=R{r}.UFE+R{r}.LFE;G.variant(:)="D4";
        for count=4:6
            n=nnz(G.eligible_injection & G.injected==count);
            R{r}.(sprintf('inject%d_generations',count))=n;
            R{r}.(sprintf('inject%d_rate',count))=n/R{r}.eligible_generations;
        end
        g=a.ins.predictionInjectionLog;n=height(G);individuals=cell(n,1);models={};descents={};pairs={};
        G.TFE=G.UFE+G.LFE;G.stage=repmat("warmup",n,1);G.progress=nan(n,1);
        G.pre_merge=zeros(n,1);G.cross_removed=zeros(n,1);G.c1_outputs=zeros(n,1);G.c2_outputs=zeros(n,1);
        G.pred_parent_weight=nan(n,1);G.pred_step_x=nan(n,1);G.pred_step_y=nan(n,1);
        G.normal_step_x=nan(n,1);G.normal_step_y=nan(n,1);G.normal_best_raw_UF=nan(n,1);
        for t=1:n
            e=g(t);idx=e.injected_indices; labels=repmat("normal",8,1);
            mId=zeros(8,1);rank=zeros(8,1);pred=nan(8,1);coords=e.upper_after_injection;
            uf=e.upper_objective_after_true_evaluation(:);G.normal_best_raw_UF(t)=max(uf(setdiff(1:8,idx)));
            if t>10
                p=g(t-1).next_prediction_model;
                f=(g(t-1).UFE-g(10).UFE)/(g(end).UFE-g(10).UFE);G.progress(t)=f;
                stages=["early","middle","late"];G.stage(t)=stages(1+(f>=1/3)+(f>=2/3));
                counts=[0 0];for c=1:numel(p.components),counts(c)=size(p.components{c}.points,1);end
                G.c1_outputs(t)=counts(1);G.c2_outputs(t)=counts(2);
                G.pre_merge(t)=sum(counts);G.cross_removed(t)=sum(counts)-numel(idx);
                for j=1:numel(idx)
                    slot=idx(j);c=p.componentIndex(j);k=p.componentRank(j);
                    letters=["P","Q"];labels(slot)=letters(c)+k;pred(slot)=p.valuesF(j);mId(slot)=c;rank(slot)=k;
                    for h=1:j-1
                        slot2=idx(h);d=coords(slot,:)-p.reference;v=coords(slot2,:)-p.reference;
                        den=norm(v)*norm(d);angle=NaN;if den>0,angle=acosd(max(-1,min(1,dot(d,v)/den)));end
                        distance=norm(coords(slot,:)-coords(slot2,:))/p.scale;
                        pairs(end+1,:)={smd,r,t,G.stage(t),labels(slot2),labels(slot),distance,angle}; %#ok<AGROW>
                    end
                end
            end
            parent=nan(8,1);weights=parent;step=nan(8,2);
            if e.mean_update_applied
                parent=double(ismember((1:8)',e.selected_parent_indices));
                weights=zeros(8,1);weights(e.selected_parent_indices)=e.parent_recombination_weights(:);
                assert(abs(sum(weights)-1)<1e-12);
                step=zeros(8,2);step(e.selected_parent_indices,:)=e.sigma_before_sampling*e.parent_clipped_steps(:,1:2).*e.parent_recombination_weights(:);
                assert(norm(sum(step,1)-(e.cma_mean_after_update(1:2)-e.cma_mean_before_sampling(1:2)))<1e-10);
                G.pred_parent_weight(t)=sum(weights(idx));v=sum(step(idx,:),1);w=sum(step(mId==0,:),1);
                G.pred_step_x(t)=v(1);G.pred_step_y(t)=v(2);G.normal_step_x(t)=w(1);G.normal_step_y(t)=w(2);
            end
            individuals{t}=table(repmat(smd,8,1),repmat(r,8,1),repmat(a.meta.seed,8,1),repmat(t,8,1),repmat(G.stage(t),8,1), ...
                (1:8)',labels,mId,rank,coords(:,1),coords(:,2),pred,uf,e.raw_LF(:),e.raw_RF(:),e.raw_LFE(:), ...
                e.population_UF(:),e.post_LF(:),e.post_RF(:),double((1:8)'==e.refinement_target), ...
                e.fitness_rank(:),double((1:8)'==e.generation_best_index),parent,weights,step(:,1),step(:,2), ...
                'VariableNames',{'SMD','run_no','seed','generation','stage','slot','point','component','within_model_rank','x1','x2','predicted_F','raw_UF','raw_LF','raw_RF','raw_LFE','post_UF','post_LF','post_RF','refinement_target','fitness_rank','generation_best','parent','weight','mean_step_x','mean_step_y'});
            if t<10,continue;end
            p=e.next_prediction_model;
            for c=1:2
                if numel(p.components)<c
                    models(end+1,:)={smd,r,t,t<n,c,false,string(p.reason),0,0,0,0,0,0,0,0,0,"[]","[]","[]","[]",0}; %#ok<AGROW>
                    continue
                end
                b=p.components{c};st=b.starts; pre=0;if ~isempty(st),pre=nnz([st.acceptable]);end
                models(end+1,:)={smd,r,t,t<n,c,b.fitValid,string(b.reason),pre,b.distinctCount,size(b.points,1), ...
                    nnz(p.componentIndex==c),b.historySelectionSeconds,b.fitSeconds,fieldOrZero(b,'selectionSeconds'), ...
                    fieldOrZero(b,'descentSeconds'),b.surrogateEvaluations,string(jsonencode(b.selectedSamples)), ...
                    string(jsonencode(b.points)),string(jsonencode(b.valuesF)),string(jsonencode(p.componentRank(p.componentIndex==c))),p.scale}; %#ok<AGROW>
                for j=1:numel(st)
                    s=st(j);
                    descents(end+1,:)={smd,r,t,c,j,s.reason,s.converged,s.acceptable,s.updates,s.evaluations,s.seconds, ...
                        s.startValue,s.value,s.projectedGradient,string(jsonencode(s.path))}; %#ok<AGROW>
                end
            end
        end
        GEN{r}=G;POP{r}=vertcat(individuals{:});
        MODEL{r}=cell2table(models,'VariableNames',{'SMD','run_no','source_generation','used_next','component','fit_valid','reason','pre_dedup','distinct','component_outputs','kept_after_merge','history_selection_seconds','fit_seconds','start_selection_seconds','descent_seconds','surrogate_evaluations','training_gen_slot_x1_x2_UF','outputs_x','outputs_F','kept_ranks','radius'});
        DESC{r}=cell2table(descents,'VariableNames',{'SMD','run_no','source_generation','component','start_no','reason','converged','passed_filter','updates','evaluations','seconds','start_standard_F','end_standard_F','projected_gradient','accepted_path_z'});
        PAIRS{r}=cell2table(pairs,'VariableNames',{'SMD','run_no','generation','stage','point_1','point_2','normalized_distance','angle_deg'});
    end
    tables={R,GEN,POP,MODEL,DESC,PAIRS};names=["runs","generations","individuals","models","descent","distances"];
    for j=1:numel(names)
        parts=tables{j};writetable(vertcat(parts{:}),fullfile(out,sprintf('%s_SMD%d.csv',names(j),smd)));
    end
    fprintf('Exported SMD%d and verified %d original control configurations.\n',smd,7*nRuns);
end
end
function v=fieldOrZero(s,name)
v=0;if isfield(s,name),v=s.(name);end
end
function verifyControls(old,T,a)
smd=a.meta.smd;r=a.meta.run;seed=a.meta.seed;
names=["A0","A1","C1","C2","D1","D2","D3"];ids=[0 1 4 4 4 4 4];
for j=1:7
    name=names(j);b=load(fullfile(old,sprintf('SMD%d_%s_run%02d.mat',smd,name,r)),'meta','BI');
    expected=nonlinearInjectionProblem(smd,seed,ids(j));expected.recordStartStudy=true;
    if j>=3
        expected.rbfStartStrategy="B1";expected.rbfHistorySelection='S1';
        if ismember(j,[4 6]),expected.rbfHistorySelection='S2';end
    end
    if j>=5, expected.predictionInjection.mode='K2';expected.predictionInjection.predictionInjectCount=2;end
    if j==7,expected.rbfCooperation=struct('strategies',["S1","S2"],'limits',[1 1]);end
    row=T(T.variant==name & T.SMD==smd & T.run_no==r,:);
    assert(isequaln(b.BI,expected) && b.meta.seed==seed && b.meta.variant==name && height(row)==1 && row.seed==seed && ...
        abs(row.runtime_seconds-b.meta.seconds)<1e-10 && row.UFE+row.LFE==row.TFE);
end
end
