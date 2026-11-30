function report=testSurrogateHistorySelection(outputRoot)
%TESTSURROGATEHISTORYSELECTION Selection, frozen domain and exact replay.
root=fileparts(mfilename('fullpath')); addpath(root,fullfile(root,'BLEA_D'));
if nargin<1||isempty(outputRoot)
    outputRoot=fullfile(root,'results_surrogate_history_selection_tests',datestr(now,'yyyymmdd_HHMMSS'));
end
saved=rng; cleanup=onCleanup(@() rng(saved)); %#ok<NASGU>
X=[(1:130)',sin((1:130)')]; UF=(1:130)'; ids=(1:130)';
for K=[7 40]
    for strategy=1:4
        before=rng;
        [x,f,s]=selectSurrogateHistorySamples(X,UF,[0 0],2,K,sprintf('S%d',strategy),ids);
        assert(isequal(before,rng)&&size(x,1)==K&&numel(unique(s.sample_ids))==K);
        assert(isequal(f,UF(s.source_indices))&&s.pool_count==min(3*K,130));
        if strategy==1, assert(isequal(s.sample_ids,(1:K)')); end
        if strategy==4&&K==40
            assert(isequal([s.near_count s.quality_count s.diversity_count],[16 12 12]));
            assert(isequal(s.sample_ids(17:28),(120:-1:109)'));
        end
        if strategy>=2
            start=s.near_count+s.quality_count;
            poolZ=X(s.pool_ids,:)/2; chosen=s.sample_ids;
            for j=start+1:K
                remaining=setdiff(s.pool_ids,chosen(1:j-1),'stable');
                minDist=Inf(numel(remaining),1);
                for index=chosen(1:j-1)'
                    minDist=min(minDist,sum((X(remaining,:)/2-X(index,:)/2).^2,2));
                end
                [~,best]=max(minDist); assert(chosen(j)==remaining(best));
            end
        end
    end
end
[~,~,few]=selectSurrogateHistorySamples(X(1:10,:),UF(1:10),[0 0],1,40,'S4');
assert(few.selected_count==0&&strcmp(few.reason,'insufficient_samples'));
[~,~,dedup]=selectSurrogateHistorySamples([X(1:40,:);X(1,:)],[UF(1:40);UF(1)], ...
    [0 0],1,40,'S2',[(1:40)';1]);
assert(dedup.selected_count==40&&dedup.duplicate_IDs_removed==1);
source=fullfile(root,'results_standalone_surrogate_quality','DU2_DL3_local_ball_SMD1_2_3_4_5_6_7_8_10runs');
o=standaloneSurrogateQualityOptions(5); o.minScaleRelative=1e-12;
% Refit S1 with the frozen-input adapter: same models, not just reused UF.
cases=[1 10;3 10;8 30];
for k=1:size(cases,1)
    leaf=fullfile(source,sprintf('SMD%d',cases(k,1)),'run001');
    file=fullfile(leaf,sprintf('state_gen%04d.mat',cases(k,2)));
    if ~isfile(file), files=dir(fullfile(leaf,'state_gen*.mat')); file=fullfile(leaf,files(1).name); end
    s=load(file,'stateResult'); b=s.stateResult; samples=b.shared.selectedSamples;
    region=b.region; region.normalizationScale=b.shared.scale;
    region.FMean=-b.shared.yMean; region.FScale=b.shared.yScale; region.candidateZ=b.shared.candidateZ;
    before=rng;
    [models,shared]=predictFixedRegionSurrogates(samples(:,3:4),samples(:,5), ...
        b.shared.mean,region,o,b.poolSeed,b.legacyQP);
    assert(isequal(before,rng)&&isequal(shared.candidateZ,b.shared.candidateZ));
    for index=1:4
        assert(models(index).valid==b.models(index).valid);
        assert(isequaln(models(index).x,b.models(index).x),'Frozen S1 refit changed the prediction.');
        assert(isequaln(models(index).predictedUF,b.models(index).predictedUF));
        assert(isequaln(models(index).startIndices,b.models(index).startIndices));
    end
end
before=rng; e=runSMDSurrogateHistorySelection(outputRoot,1,1,source);
assert(isequal(before,rng)); D=e.details;
assert(height(e.audit)==1&&e.audit.main_isolation_verified&&e.audit.new_main_UFE==0);
assert(e.audit.baseline_recovery_UFE==0&&height(D)==10*e.audit.states);
assert(all(D.training_sample_count==40)&&all(D.pool_count>=40&D.pool_count<=120));
for id=["RBF-S1","GPR-S1","RBF-S2","RBF-S3","RBF-S4","GPR-S2","GPR-S3","GPR-S4"]
    s=D(D.model==id,:); assert(all(s.inside_common_region(s.prediction_valid)));
    assert(all(s.validation_count(s.fit_success)==8));
end
Q=D(D.model=="QP-Original",:);
for k=1:height(Q)
    s=load(fullfile(outputRoot,'SMD1','run001',sprintf('state_gen%04d.mat',Q.generation(k))),'stateResult');
    p=s.stateResult.prepared;
    for strategy=1:4
        assert(p.selection(strategy).selected_count==40);
        assert(size(unique(p.selection(strategy).sample_ids,'rows'),1)==40);
        assert(isequal(p.modelShared{2+strategy},p.modelShared{6+strategy}));
        assert(isequal(p.modelShared{2+strategy}.candidateZ,p.modelShared{3}.candidateZ));
        assert(p.modelShared{2+strategy}.scale==p.modelShared{3}.scale);
        assert(all(p.selectedHistories{strategy}(:,1)<=Q.generation(k)));
    end
end
again=runSMDSurrogateHistorySelection(outputRoot,1,1,source);
assert(isequaln(e.details,again.details)&&isequaln(e.samples,again.samples));
report=struct('passed',true,'outputRoot',outputRoot,'S1RefitsExact',true, ...
    'seedScheduleUnchanged',true,'normalizationAndCandidatesFrozen',true, ...
    'mainTrajectoryUntouched',true,'resumeIdentical',true,'states',e.audit.states, ...
    'newDiagnosticUFE',e.audit.new_diagnostic_UFE,'newDiagnosticLFE',e.audit.new_diagnostic_LFE);
save(fullfile(outputRoot,'history_selection_test_report.mat'),'report'); disp(report);
end
