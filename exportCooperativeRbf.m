function exportCooperativeRbf(out,problems,nRuns)
if nargin<2,problems=1:8;end
if nargin<3,nRuns=20;end
names=["A0","A1","C1","C2","D1","D2","D3"];
for smd=problems
 tables=cell(0,1);
 for r=1:nRuns
  for v=names
    a=load(fullfile(out,sprintf('SMD%d_%s_run%02d.mat',smd,v,r)));
    [R,G]=collectNonlinearInjectionRun(a.ins,a.BI,a.meta);
    R.variant(:)=v;G.variant(:)=v;R.TFE=R.UFE+R.LFE;
    g=a.ins.predictionInjectionLog;n=numel(g);I=cell(n,1);models={};
    G.c1_valid=nan(n,1);G.c2_valid=nan(n,1);G.overlap=nan(n,1);G.pair_distance=nan(n,1);G.angle_degrees=nan(n,1);
    G.c1_parent=nan(n,1);G.c2_parent=nan(n,1);G.c1_UF=nan(n,1);G.c2_UF=nan(n,1);
    for t=1:n
        e=g(t); idx=e.injected_indices; uf=e.upper_objective_after_true_evaluation(:);
        pred=nan(8,1);origin=repmat("normal",8,1);prior=[];
        if t>10,prior=g(t-1).next_prediction_model;end
        if ~isempty(idx)
            if v=="A1"
                origin(idx)="QP";pred(idx)=-e.predicted_UF_by_model;
            else
                assert(isequal(prior.points,e.upper_after_injection(idx,:)));
                pred(idx)=prior.valuesF;
                if v=="D3",origin(idx)="C"+prior.componentIndex(:);
                elseif any(v==["D2","C2"]),origin(idx)="C2";else,origin(idx)="C1";end
            end
        end
        parent=double(ismember((1:8)',e.selected_parent_indices));weight=zeros(8,1);
        if e.mean_update_applied,weight(e.selected_parent_indices)=e.parent_recombination_weights(:);
        else,parent(:)=NaN;weight(:)=NaN;end
        % Raw fitness uses the first true evaluation at the injected coordinates.
        ranks=1+sum(uf'>uf,2);
        pop=table(repmat(smd,8,1),repmat(r,8,1),repmat(v,8,1),repmat(t,8,1),(1:8)', ...
            origin,e.upper_after_injection(:,1),e.upper_after_injection(:,2),uf,e.raw_LF(:),e.raw_RF(:), ...
            e.population_UF(:),e.post_LF(:),e.post_RF(:),e.raw_LFE(:),ranks,e.fitness_rank(:),parent,weight, ...
            pred,pred+uf,abs(pred+uf),nan(8,1),'VariableNames',{'SMD','run_no','variant','generation','slot','source', ...
            'x1','x2','raw_UF','raw_LF','raw_RF','post_UF','post_LF','post_RF','raw_LFE','raw_rank','selection_rank','parent', ...
            'weight','predicted_F','signed_error_F','abs_error_F','conditional_lower_error'});
        I{t}=pop;
        if v=="D3" && t>10
            for k=1:2
                slot=find(origin=="C"+k,1);
                key="c"+k;
                ok=numel(prior.components)>=k && prior.components{k}.valid;
                G.(key+"_valid")(t)=ok;
                if ~isempty(slot)
                    G.(key+"_parent")(t)=parent(slot);G.(key+"_UF")(t)=uf(slot);
                end
            end
            if numel(prior.components)==2
                b=prior.components{1};c=prior.components{2};
                G.overlap(t)=mean(ismember(b.selectedSamples(:,1:2),c.selectedSamples(:,1:2),'rows'));
                if b.valid && c.valid
                    d=b.points(1,:)-prior.reference;f=c.points(1,:)-prior.reference;
                    G.pair_distance(t)=norm(b.points(1,:)-c.points(1,:))/prior.scale;
                    den=norm(d)*norm(f);if den>0,G.angle_degrees(t)=acosd(max(-1,min(1,dot(d,f)/den)));end
                end
            end
        end
        if t>=10 && any(v==["C1","C2","D1","D2","D3"])
            m=e.next_prediction_model;
            if v=="D3",ml=m.components;else,ml={m};end
            for k=1:numel(ml)
                b=ml{k};
                if v=="D3",originId="C"+k;elseif any(v==["C2","D2"]),originId="C2";else,originId="C1";end
                histTime=NaN;if isfield(b,'historySelectionSeconds'),histTime=b.historySelectionSeconds;end
                starts=[];ends=[];if ~isempty(b.starts),starts=vertcat(b.starts.start);ends=vertcat(b.starts.z);end
                models(end+1,:)={smd,r,v,t,t<n,originId,b.fitValid,b.valid,string(b.reason), ...
                    string(jsonencode(b.selectedSamples)),string(jsonencode(starts)),string(jsonencode(ends)), ...
                    string(jsonencode(b.points)),string(jsonencode(b.valuesF)),b.scale,string(jsonencode(b.reference)), ...
                    histTime,b.fitSeconds,b.searchSeconds,b.surrogateEvaluations}; %#ok<AGROW>
            end
        end
    end
    if ~isempty(models)
        M=cell2table(models,'VariableNames',{'SMD','run_no','variant','source_generation','reached_next','source','fit_valid','valid','reason','training_records_gen_slot_x1_x2_UF','starts_z','ends_z','retained_x','retained_F','radius','reference','selection_seconds','fit_seconds','search_seconds','surrogate_evaluations'});
        write(M,out,smd,'models',r==1 && v=="C1");
    end
    write(G,out,smd,'generations',r==1 && v=="A0");
    write(vertcat(I{:}),out,smd,'individuals',r==1 && v=="A0");
    tables{end+1}=R;
  end
 end
 write(vertcat(tables{:}),out,smd,'runs',true);
 fprintf('Exported SMD%d\n',smd);
end
end
function write(T,out,smd,name,first)
file=fullfile(out,sprintf('%s_SMD%d.csv',name,smd));
if first,writetable(T,file);else,writetable(T,file,'WriteMode','append','WriteVariableNames',false);end
end
