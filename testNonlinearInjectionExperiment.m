function report=testNonlinearInjectionExperiment
root=fileparts(mfilename('fullpath')); addpath(fullfile(root,'BLEA_D'));
saved=rng; guard=onCleanup(@() rng(saved)); %#ok<NASGU>
rng(314159); X=2*rand(40,2)-1; F=(X(:,1)-.18).^2+1.5*(X(:,2)+.13).^2;
ref=[0 0]; region=struct('scale',max(vecnorm(X,2,2)),'radius',1,'lower',[-.6 -.7],'upper',[.5 .7]);
errors=zeros(1,2); i=0;
for kind=["rbf","kriging"]
    i=i+1; m=fitInjectionResponse(X,-F,ref,region.scale,char(kind),11);
    assert(m.valid); z=[.21 -.18]; [~,g]=nonlinearInjectionResponse(m,z);
    h=1e-5; numeric=zeros(1,2);
    for j=1:2
        step=zeros(1,2); step(j)=h;
        numeric(j)=(nonlinearInjectionResponse(m,z+step)-nonlinearInjectionResponse(m,z-step))/(2*h);
    end
    errors(i)=norm(g-numeric)/max(1,norm(g)); assert(errors(i)<1e-4);
    if kind=="kriging"
        [~,nativeG,~,y]=ordinaryKrigingDerivatives(m,z);
        assert(norm(g-nativeG/m.FScale)<1e-6 && abs(y-nonlinearInjectionResponse(m,z))<1e-7);
    end
    before=rng;
    a=generateNonlinearInjectionCandidates(X,-F,ref,region,char(kind),1,78);
    b=generateNonlinearInjectionCandidates(X,-F,ref,region,char(kind),3,78);
    assert(isequal(before,rng)&&a.valid&&b.valid&&isequal(a.points,b.points(1,:)));
    assert(isequal(a.starts,b.starts)&&issorted(b.valuesF)&&numel(b.starts)==5);
    assert(all(vecnorm(b.points-ref,2,2)<=region.scale+1e-12) && ...
        all(b.points>=region.lower & b.points<=region.upper,'all'));
    assert(all([b.starts.updates]<=30)&&b.surrogateEvaluations<=650);
    assert(all([b.starts.value]<=[b.starts.startValue])&&~any([b.starts.converged]&[b.starts.approximate]));
    if size(b.points,1)>1, assert(all(pdist(b.points)/region.scale>b.dedupRadius)); end
    bad=generateNonlinearInjectionCandidates(X,zeros(40,1),ref,region,char(kind),3,78);
    assert(~bad.valid && isempty(bad.points));
end
injected=zeros(1,6);
for id=0:5
    BI=nonlinearInjectionProblem(1,1,id); rng(1); ins=BLCMAES(BI);
    log=ins.predictionInjectionLog;
    for k=1:numel(log)
        e=log(k); idx=e.injected_indices;
        assert(e.population_size==8&&e.normal_sample_count+numel(idx)==8&&isempty(e.auxiliary_indices));
        assert(e.consistency_passed&&isequal(e.upper_after_injection,e.upper_entering_lower_search));
        assert(isequal(e.upper_after_injection,e.joint_after_true_evaluation(:,1:2)));
        assert(isequal(e.candidate_upper_evaluation_UFE(:),e.UFE_before_sampling+(1:8)'));
        assert(e.UFE-e.UFE_before_sampling==8+double(e.population_refinement_upper_evaluated)+double(e.external_refinement_upper_evaluated));
        if k<=10, assert(isempty(idx)); end
        if id>=2&&k>10
            prev=log(k-1).next_prediction_model;
            assert(size(prev.points,1)==numel(idx)&&isequal(e.upper_after_injection(idx,:),prev.points));
        end
        if id>=2&&k>=10
            m=e.next_prediction_model;
            assert(size(m.selectedSamples,1)==40 && all(m.selectedSamples(:,1)<=k & m.selectedSamples(:,1)>k-10));
            if k==10, assert(isequal(m.selectedSamples,baselineSamples)); end
        elseif id==1&&k==10, baselineSamples=e.next_prediction_model.selectedSamples;
        end
        injected(id+1)=injected(id+1)+numel(idx);
    end
    assert(ins.UFEs==log(end).UFE && ins.LFEs==log(end).LFE_total);
    if id<=1
        control=rmfield(BI,'measureSurrogateRuntime');
        if id==0, control=rmfield(control,'predictionInjection'); end
        rng(1); original=BLCMAES(control);
        assert(isequaln(original.record,ins.record)&&isequal([original.UFEs original.LFEs],[ins.UFEs ins.LFEs]));
    end
end
assert(injected(1)==0 && all(injected(2:end)>0));
report=struct('passed',true,'gradientErrors',errors,'injectedSMD1',injected);
disp(report);
end
