function testCooperativeMultiPoint
out=runSMDCooperativeMultiPoint(1,1);
a=load(fullfile(out,'SMD1_D4_run01.mat'));
prev=fullfile(fileparts(fileparts(out)),'results_cooperative_rbf','SMD1_2_3_4_5_6_7_8_20runs','SMD1_D3_run01.mat');
old=load(prev,'ins');
g=a.ins.predictionInjectionLog; first=g(10).next_prediction_model;
d=old.ins.predictionInjectionLog(10).next_prediction_model;
assert(isequal(d.sharedPool,first.sharedPool) && isequal(g(10).joint_for_cma_update,old.ins.predictionInjectionLog(10).joint_for_cma_update));
assert(max([g.injected_count])>=3);
single=rmfield(a.BI,'rbfCooperation');opts=predictionInjectionOptions(a.BI);
global ulFunctionEvaluations llFunctionEvaluations
before={ulFunctionEvaluations,llFunctionEvaluations,rng};archive=[];
for t=1:numel(g)-1
    e=g(t);archive=[archive;repmat(t,8,1),(1:8)',e.joint_for_cma_update(:,1:2),e.population_UF]; %#ok<AGROW>
    if e.external_refinement_upper_evaluated, archive(end+1,:)=[t,9,e.external_refinement_joint(1:2),e.external_refinement_UF]; end
    if t<10, continue; end
    p=e.next_prediction_model;
    for c=1:2
        single.rbfHistorySelection=sprintf('S%d',c); independent=opts;independent.predictionInjectCount=3;
        check=fitInjectionSurrogateFromArchive(archive,p.reference,t,single,independent);m=p.components{c};
        assert(isequal(check.selectedSamples,m.selectedSamples) && isequal(check.points,m.points) && isequal(check.valuesF,m.valuesF));
        assert(numel(m.starts)==5 && all([m.starts.updates]<=30) && all([m.starts.evaluations]<=90));
        if t==10
            assert(isequal(vertcat(d.components{c}.starts.z),vertcat(m.starts.z)) && ...
                isequal(vertcat(d.components{c}.starts.start),vertcat(m.starts.start)) && d.components{c}.surrogateEvaluations==m.surrogateEvaluations);
        end
    end
end
% Exercise the actual replacement path even when the pilot never draws six.
CMA=struct('xmean',zeros(1,5),'C',eye(5),'sigma',1);
state=initializePredictionInjectionState(a.BI,opts); state.pending.valid=true; state.pending.source_generation=10;
points=[(1:6)'/10,zeros(6,1)];state.pending.model=struct('points',points,'predictedUF',0);
[upper,lower,e]=applyPredictionInjection(CMA,zeros(8,2),zeros(8,3),11,a.BI,opts,state);
assert(e.injected_count==6 && e.normal_sample_count==2 && isequal(upper(8:-1:3,:),points) && all(upper(1:2,:)==0,'all') && all(lower==0,'all'));
assert(isequaln(before,{ulFunctionEvaluations,llFunctionEvaluations,rng}));
fprintf('PASS: D3 common first state, both independent three-point fits, six live injection slots, counts, archive and RNG. Pilot max %d.\n',max([g.injected_count]));
end
