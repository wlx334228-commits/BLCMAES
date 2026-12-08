function out=runSMDRbfCenters(pilot)
if nargin==0,pilot=false;end
addpath('BLEA_D')
old=fullfile('results_cooperative_rbf','SMD1_2_3_4_5_6_7_8_20runs');
out='results_rbf_centers/full';problems=1:8;runs=1:20;
if pilot,out='results_rbf_centers/pilot';problems=1;runs=1;end
if ~isfolder(out),mkdir(out);end
for smd=problems
 for r=runs
    seed=20*(smd-1)+r;
    base=load(fullfile(old,sprintf('SMD%d_D1_run%02d.mat',smd,r)),'BI');
    BI=base.BI;
    assert(BI.predictionInjection.randomSeed==seed && strcmp(BI.rbfHistorySelection,'S1') && BI.predictionInjection.predictionInjectCount==2);
    variants=["E1","E2"];
    for v=variants(1+mod(seed+(0:1),2))
        BI.centerStudy=v;
        file=fullfile(out,sprintf('SMD%d_%s_run%02d.mat',smd,v,r));
        if isfile(file)&&~pilot,continue;end
        rng(seed,'twister');timer=tic;ins=BLCMAES(BI);seconds=toc(timer);
        meta=struct('smd',smd,'run',r,'id',4,'variant',v,'seconds',seconds,'seed',seed);
        g=ins.predictionInjectionLog;
        assert(all([g.consistency_passed])&&all([g.normal_sample_count]+[g.injected_count]==8)&&max([g.injected_count])<=2);
        assert(ins.UFEs==8*numel(g)+nnz([g.population_refinement_upper_evaluated])+nnz([g.external_refinement_upper_evaluated]));
        assert(ins.LFEs==sum(arrayfun(@(e)sum(e.raw_LFE)+e.refinement_LFE,g)));
        if pilot,checkCenters(g,BI,old);end
        tmp=[tempname(out) '.mat'];save(tmp,'ins','meta','BI','-v7');movefile(tmp,file,'f');
    end
 end
 fprintf('SMD%d passed (%d runs)\n',smd,2*numel(runs));
end
end
function checkCenters(g,BI,old)
base=load(fullfile(old,'SMD1_D1_run01.mat'),'ins');
H=[];before=rng;
assert(~keepCooperativeRbfPoint([0 0],[.02 0],2,.01)&&keepCooperativeRbfPoint([0 0],[.021 0],2,.01));
for t=1:numel(g)-1
 e=g(t);H=[H;repmat(t,8,1),(1:8)',e.joint_for_cma_update(:,1:2),e.population_UF];
 if e.external_refinement_upper_evaluated,H(end+1,:)=[t,9,e.external_refinement_joint(1:2),e.external_refinement_UF];end
 if t<10,continue;end
 p=e.next_prediction_model;A=H(H(:,1)>t-10,:);
 assert(isequal(p.reference,e.cma_mean_before_sampling(1:2))&&isequal(p.bestCenter,e.joint_for_cma_update(e.fitness_rank==1,1:2)));
 centers=[p.reference;p.bestCenter];
 for c=1:numel(p.components)
    m=p.components{c};ref=centers(2-numel(p.components)+c,:);
    [d,j]=sort(vecnorm(A(:,3:4)-ref,2,2));
    assert(isequal(m.reference,ref)&&isequal(m.selectedSamples,A(j(1:40),:))&&abs(d(40)-m.scale)<1e-12);
    assert(numel(m.starts)==5 && all([m.starts.evaluations]<=90)&&all([m.starts.updates]<=30));
    assert(all(vecnorm(m.points-ref,2,2)<=m.scale*(1+1e-10)));
    assert(isequal(m.points,ref+m.scale*vertcat(m.starts(m.acceptedStarts).z)));
    if t==10 && numel(p.components)==2 && c==1
        d1=base.ins.predictionInjectionLog(t).next_prediction_model;
        assert(isequal(m.points,d1.points(1,:))&&isequal(vertcat(m.starts.start),vertcat(d1.starts.start)));
    end
 end
 if numel(p.components)==2
    points=[p.components{1}.points;p.components{2}.points];
    if size(points,1)==2 && norm(points(1,:)-points(2,:))<=.01*p.scale,points=points(1,:);end
    assert(isequal(p.points,points));
 end
 assert(isequal(p.points,g(t+1).upper_after_injection(g(t+1).injected_indices,:)));
end
assert(isequal(before,rng));
end
