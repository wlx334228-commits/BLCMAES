function auditTrainingSelection(out,problems,nRuns)
% Read-only verification against the archived B1 runs. No optimization calls.
if nargin<2,problems=1:8;end
if nargin<3,nRuns=20;end
root=fileparts(fileparts(mfilename('fullpath')));
old=fullfile(root,'results_rbf_start_strategies','SMD1-8_20runs','full');
dest=fullfile(out,'analysis'); if ~isfolder(dest),mkdir(dest);end
p=krigingTaylorOptions; audit=[];
for smd=problems
 rows={}; extras=zeros(0,7); totals=zeros(1,5);
 for r=1:nRuns
    fr=load(fullfile(out,'frozen',sprintf('SMD%d_run%02d.mat',smd,r)));
    a=load(fullfile(old,sprintf('SMD%d_B1_run%02d.mat',smd,r)),'ins','BI');
    gl=a.ins.predictionInjectionLog; assert(numel(fr.states)==numel(gl)-10)
    for t=10:numel(gl)-1
        ref=gl(t).next_prediction_model; M=fr.states{t-9};
        assert(isequal(M{1}.selectedSamples,ref.selectedSamples) && isequal(M{1}.points,ref.points) && ...
            isequal(M{1}.valuesF,ref.valuesF) && isequal(vertcat(M{1}.starts.z),vertcat(ref.starts.z)) && ...
            isequal(vertcat(M{1}.starts.start),vertcat(ref.starts.start)));
        lo=(a.BI.u_lb-ref.reference)/ref.scale; hi=(a.BI.u_ub-ref.reference)/ref.scale;
        pool=rbfStartCandidatePool(2,lo,hi,1,200,ref.seed);
        for k=1:4
            m=M{k}; ids=m.selectedSamples(:,1:2);
            assert(size(unique(ids,'rows'),1)==40 && all(ids(:,1)<=t) && all(ids(:,1)>t-10));
            assert(isequal(m.reference,ref.reference)&&m.scale==ref.scale&&m.seed==ref.seed && ...
                isequal(m.selection.pool_ids,M{1}.selection.pool_ids));
            val=nonlinearInjectionResponse(m.response,pool);[~,order]=sort(val);
            starts=selectRbfDescentStarts(pool,val,order,p,struct('strategy',"B1"),lo,hi,1);
            assert(isequal(starts,vertcat(m.starts.start)) && size(starts,1)==5);
            for s=m.starts
                assert(s.updates<=30 && s.evaluations<=90 && isequal(s.path(end,:),s.z));
            end
            totals(2)=totals(2)+1;
        end
        totals(1)=totals(1)+1;
    end
    for v=["A0","A1","C1","C2","C3","C4"]
        src=load(fullfile(out,'full',sprintf('SMD%d_%s_run%02d.mat',smd,v,r)));
        ins=src.ins; g=ins.predictionInjectionLog; n=numel(g);
        assert(src.meta.seed==20*(smd-1)+r && string(src.meta.variant)==v && src.BI.u_dim==2 && src.BI.l_dim==3);
        assert(all([g.consistency_passed]) && all([g.population_size]==8) && ...
            sum(arrayfun(@(e)sum(e.raw_LFE)+e.refinement_LFE,g))==ins.LFEs && ...
            ins.UFEs==8*n+nnz([g.population_refinement_upper_evaluated])+nnz([g.external_refinement_upper_evaluated]));
        if ismember(v,["A0","A1","C1"])
            if v=="C1",b=a;else,b=load(fullfile(old,sprintf('SMD%d_%s_run%02d.mat',smd,v,r)),'ins');end
            bg=b.ins.predictionInjectionLog;
            assert(isequaln(ins.record,b.ins.record)&&isequaln(ins.LFEs,b.ins.LFEs) && ...
                isequaln(ins.UFEs,b.ins.UFEs) && isequaln(vertcat(g.population_UF),vertcat(bg.population_UF)));
            totals(4)=totals(4)+1;
        end
        data=nan(8*n,16);
        for t=1:n
            e=g(t); k=numel(e.injected_indices);rank=zeros(8,1);rank(e.injected_indices)=1:k;
            if startsWith(v,"C") && k
                assert(isequal(e.upper_after_injection(e.injected_indices,:),g(t-1).next_prediction_model.points));
            end
            idx=8*(t-1)+(1:8); post=double(e.post_RF(:));
            parent=ismember((1:8)',e.selected_parent_indices);parent=double(parent);
            if ~e.mean_update_applied,parent(:)=NaN;end
            extra=zeros(8,1);
            if e.refinement_target>0,extra(e.refinement_target)=e.refinement_LFE;end
            data(idx,:)=[repmat(t,8,1),(1:8)',rank,e.upper_objective_after_true_evaluation(:),e.raw_LF(:), ...
                double(e.raw_RF(:)),e.population_UF(:),e.post_LF(:),post,e.raw_LFE(:),extra,...
                e.fitness_rank(:),parent,e.upper_after_injection(:,1:2),nan(8,1)];
            if startsWith(v,"C") && e.external_refinement_upper_evaluated
                extras(end+1,:)=[smd,r,str2double(extractAfter(v,1)),t,e.external_refinement_UF,e.external_LF,e.external_RF]; %#ok<AGROW>
            end
        end
        D=array2table(data,'VariableNames',{'generation','slot','prediction_rank','raw_UF','raw_LF','raw_RF','post_UF','post_LF','post_RF','raw_LFE','refinement_LFE_for_slot','fitness_rank','selected_parent','x1','x2','conditional_lower_gap'});
        D.variant=repmat(v,height(D),1);D.SMD=repmat(smd,height(D),1);D.run_no=repmat(r,height(D),1);
        rows{end+1}=D; totals(3)=totals(3)+1;totals(5)=totals(5)+height(D);
    end
 end
 audit(end+1,:)=[smd,totals]; %#ok<AGROW>
 writetable(vertcat(rows{:}),fullfile(dest,sprintf('individuals_SMD%d.csv',smd)));
 writetable(array2table(extras,'VariableNames',{'SMD','run_no','strategy','generation','UF','LF','RF'}),fullfile(dest,sprintf('external_refinements_SMD%d.csv',smd)));
 fprintf('SMD%d audited: %d frozen states, %d full runs.\n',smd,totals(1),totals(3));
end
T=array2table(audit,'VariableNames',{'SMD','frozen_states','verified_model_searches','complete_runs','verified_old_controls','true_population_records'});
writetable(T,fullfile(dest,'verification.csv'));
end
