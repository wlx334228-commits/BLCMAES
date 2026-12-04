function testCooperativeRbfSources(pilot)
% Compare both fits against independently generated single-model outputs.
a=load(fullfile(pilot,'SMD1_D3_run01.mat'),'ins','BI');
g=a.ins.predictionInjectionLog;options=predictionInjectionOptions(a.BI);BI=rmfield(a.BI,'rbfCooperation');
history=[];rngBefore=rng;
global ulFunctionEvaluations llFunctionEvaluations
before={ulFunctionEvaluations,llFunctionEvaluations};
for t=1:numel(g)-1
    e=g(t);history=[history;repmat(t,8,1),(1:8)',e.joint_for_cma_update(:,1:2),e.population_UF]; %#ok<AGROW>
    if e.external_refinement_upper_evaluated,history(end+1,:)=[t,9,e.external_refinement_joint(1:2),e.external_refinement_UF];end
    if t<10,continue;end
    m=e.next_prediction_model;
    for k=1:2
        BI.rbfHistorySelection=['S' num2str(k)]; options.predictionInjectCount=1;
        check=fitInjectionSurrogateFromArchive(history,m.reference,t,BI,options);stored=m.components{k};
        assert(isequal(check.selectedSamples,stored.selectedSamples) && isequal(check.valuesF,stored.valuesF) && ...
            isequal(check.points,stored.points) && isequal(vertcat(check.starts.start),vertcat(stored.starts.start)) && ...
            isequal(vertcat(check.starts.z),vertcat(stored.starts.z)));
    end
end
assert(isequaln(before,{ulFunctionEvaluations,llFunctionEvaluations}) && isequal(rng,rngBefore));
fprintf('Both component trajectories reproduced independently, with unchanged RNG and real evaluation counters.\n');
end
