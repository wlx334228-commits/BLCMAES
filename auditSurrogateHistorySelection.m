function audit=auditSurrogateHistorySelection(outputRoot,sourceRoot)
%AUDITSURROGATEHISTORYSELECTION Check saved states against the prior study.
root=fileparts(mfilename('fullpath'));
if nargin<1||isempty(outputRoot)
    outputRoot=fullfile(root,'results_surrogate_history_selection','SMD1_2_3_4_5_6_7_8_10runs');
end
if nargin<2||isempty(sourceRoot)
    sourceRoot=fullfile(root,'results_standalone_surrogate_quality','DU2_DL3_local_ball_SMD1_2_3_4_5_6_7_8_10runs');
end
saved=rng; cleanup=onCleanup(@() rng(saved)); %#ok<NASGU>
s=load(fullfile(outputRoot,'history_selection_results.mat'),'experiment'); e=s.experiment;
states=0; controls=0; checks=0; actualU=0; actualL=0;
rows={'true_UF','true_LF','x_pred','rank','potential_parent','better_than_normal_best', ...
    'better_than_normal_median','lower_precision_passed','main_UFE','main_LFE','seed','generation'};
for runIndex=1:height(e.audit)
    smd=e.audit.SMD(runIndex); runNo=e.audit.run_no(runIndex);
    leaf=fullfile(outputRoot,sprintf('SMD%d',smd),sprintf('run%03d',runNo));
    sourceLeaf=fullfile(sourceRoot,sprintf('SMD%d',smd),sprintf('run%03d',runNo));
    a=load(fullfile(leaf,'main_replay.mat'),'mainIns','audit');
    assert(a.audit.verified);
    if isfile(fullfile(sourceLeaf,'main_run.mat'))
        b=load(fullfile(sourceLeaf,'main_run.mat'),'mainIns'); assert(isequaln(a.mainIns,b.mainIns));
    end
    files=dir(fullfile(leaf,'state_gen*.mat'));
    for k=1:numel(files)
        s=load(fullfile(leaf,files(k).name),'part','stateResult','sampleTable','overlapTable');
        p=s.stateResult.prepared; D=s.part;
        assert(height(D)==10&&numel(unique(D.model))==10);
        assert(all(D.training_sample_count==40)&&all(D.target_generation==D.generation+1));
        assert(all(D.search_radius_normalized==1)&&all(D.common_candidate_count==200));
        for strategy=1:4
            info=p.selection(strategy); H=p.selectedHistories{strategy};
            assert(size(H,1)==40&&size(unique(info.sample_ids,'rows'),1)==40);
            assert(all(ismember(info.sample_ids,info.pool_ids,'rows')));
            assert(all(H(:,1)<=D.generation(1)&H(:,1)>=D.generation(1)-9));
            assert(isequal(p.modelShared{2+strategy},p.modelShared{6+strategy}));
            shared=p.modelShared{2+strategy};
            assert(isequal(shared.candidateZ,p.modelShared{3}.candidateZ));
            assert(shared.scale==p.normalizationScale&&shared.yScale==p.FScale&&shared.yMean==-p.FMean);
            for index=[2+strategy 6+strategy]
                m=p.models(index);
                if m.fitValid
                    assert(isequal(m.payload.centres,(H(:,3:4)-p.reference)/p.normalizationScale));
                end
                if m.valid
                    assert(m.insideCommonRegion&&D.evaluation_valid(index));
                    assert(norm((m.x-p.reference)/p.normalizationScale)<=1+1e-8);
                    assert(numel(m.startIndices)==5&&isequal(m.startZ,shared.candidateZ(m.startIndices,:)));
                    for j=1:4, assert(all(vecnorm(m.startZ(j+1:end,:)-m.startZ(j,:),2,2)>=.05-1e-12)); end
                end
            end
            checks=checks+1;
        end
        sourceFile=fullfile(sourceLeaf,files(k).name);
        if isfile(sourceFile)
            b=load(sourceFile,'part','stateResult');
            assert(isequal(b.stateResult.shared.candidateZ,p.modelShared{3}.candidateZ));
            assert(isequal(b.stateResult.shared.selectedSamples,p.selectedHistories{1}));
            assert(isequaln(s.stateResult.event.CMA,b.stateResult.CMA));
            for j=1:numel(rows)
                assert(isequaln(D.(rows{j})([1 2 3 7],:),b.part.(rows{j})));
            end
            assert(all(D.extra_UFE([1 2 3 7])==0)&&all(D.prior_result_reused([1 2 3 7])));
            controls=controls+4;
        end
        actualU=actualU+sum(D.extra_UFE); actualL=actualL+sum(D.extra_LFE); states=states+1;
    end
    fprintf('Audited SMD%d run%d: %d states.\n',smd,runNo,numel(files));
end
assert(states==sum(e.audit.states)&&height(e.details)==10*states);
assert(actualU==sum(e.audit.new_diagnostic_UFE)&&actualL==sum(e.audit.new_diagnostic_LFE));
assert(all(e.audit.main_isolation_verified));
audit=struct('passed',true,'states',states,'trainingSetsChecked',checks, ...
    'unchangedControlsChecked',controls,'modelsPerState',10,'newUFE',actualU,'newLFE',actualL, ...
    'mainFilesUnchanged',true,'frozenPhysicalRegion',true,'sharedRBFandGPRSamples',true);
save(fullfile(outputRoot,'history_selection_final_audit.mat'),'audit'); disp(audit);
end
