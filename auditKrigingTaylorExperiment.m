function audit=auditKrigingTaylorExperiment(outputRoot,sourceRoot)
root=fileparts(mfilename('fullpath'));
if nargin<1||isempty(outputRoot), outputRoot=fullfile(root,'results_kriging_taylor_replay','SMD1_2_3_4_5_6_7_8_10runs'); end
if nargin<2||isempty(sourceRoot), sourceRoot=fullfile(root,'results_standalone_surrogate_quality','DU2_DL3_local_ball_SMD1_2_3_4_5_6_7_8_10runs'); end
s=load(fullfile(outputRoot,'kriging_taylor_results.mat'),'experiment'); e=s.experiment;
states=0; preserved=0; valid=0; U=0; L=0;
for k=1:height(e.audit)
    smd=e.audit.SMD(k); runNo=e.audit.run_no(k);
    source=fullfile(sourceRoot,sprintf('SMD%d',smd),sprintf('run%03d',runNo));
    main=load(fullfile(source,'main_run.mat'),'mainIns','audit'); assert(main.audit.verified);
    events=main.mainIns.predictionModelQualityCapture.events;
    leaf=fullfile(outputRoot,sprintf('SMD%d',smd),sprintf('run%03d',runNo)); files=dir(fullfile(leaf,'state_gen*.mat'));
    for j=1:numel(files)
        a=load(fullfile(leaf,files(j).name),'state','part'); b=load(fullfile(source,files(j).name),'stateResult','part');
        p=a.state.prepared; D=a.part;
        assert(height(D)==7&&all(D.extra_UFE(1:4)==0)&&all(D.prior_result_reused(1:4)));
        for name={'true_UF','true_LF','rank','potential_parent','x_pred','lower_precision_passed'}
            assert(isequaln(D.(name{1})(1:4,:),b.part.(name{1})));
        end
        index=find(cellfun(@(x)x.generation==a.state.event.generation,events));
        assert(isequaln(a.state.event,events{index})&&isequaln(a.state.nextEvent,events{index+1}));
        assert(isequal(p.shared.selectedSamples,b.stateResult.shared.selectedSamples));
        assert(p.shared.scale==b.stateResult.shared.scale&&p.shared.radius==1&&isempty(p.shared.candidateZ));
        assert(isequal(p.shared.mean,p.region.reference));
        [~,index]=max([a.state.event.populationAfterRefinement.UF]);
        assert(isequal(p.references(2,:),a.state.event.populationAfterRefinement(index).UX));
        [~,index]=max(p.shared.selectedSamples(:,end)); assert(isequal(p.references(3,:),p.shared.selectedSamples(index,3:4)));
        for h=1:3
            r=p.predictions{h}; assert(r.solveCount<=1);
            if r.valid
                assert(r.positiveDefinite&&r.condition<=e.config.options.hessianConditionMax);
                assert(r.modelF<r.referenceF&&norm(r.z)<=1+1e-8);
                assert(all(r.x>=p.region.lower&r.x<=p.region.upper));
                assert(norm(r.delta+r.H\r.g)<=1e-10*max(1,norm(r.delta)));
                assert(isequal(r.x,p.region.reference+p.region.scale*r.z));
                assert(D.evaluation_valid(h+4)); valid=valid+1;
            end
        end
        states=states+1; preserved=preserved+4; U=U+sum(D.extra_UFE); L=L+sum(D.extra_LFE);
    end
    fprintf('Audited SMD%d run%d: %d states.\n',smd,runNo,numel(files));
end
assert(height(e.details)==7*states&&states==sum(e.audit.states));
assert(all(e.audit.new_main_UFE==0)&all(e.audit.main_isolation_verified));
assert(U==sum(e.audit.diagnostic_UFE)&&L==sum(e.audit.diagnostic_LFE));
audit=struct('passed',true,'states',states,'preservedControls',preserved,'validTaylorPoints',valid, ...
    'sharedModelsTrained',states,'newMainUFE',0,'diagnosticUFE',U,'diagnosticLFE',L, ...
    'sameArchivedMainStates',true,'singleSolveOnly',true,'noFutureReferenceData',true);
save(fullfile(outputRoot,'kriging_taylor_final_audit.mat'),'audit'); disp(audit);
end
