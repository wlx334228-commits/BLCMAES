function out=runSMDGenerationStudy(problems,nRuns)
if nargin<1, problems=1:8; end
if nargin<2,nRuns=20;end
assert(ismember(nRuns,1:20)&&all(ismember(problems,1:8)));
root=fileparts(mfilename('fullpath'));addpath(root,fullfile(root,'BLEA_D'));
src=fullfile(root,'results_rbf_training_selection','SMD1_2_3_4_5_6_7_8_20runs');
out=fullfile(root,'results_rbf_generations',sprintf('SMD%s_%druns',strjoin(string(problems),'_'),nRuns));
off=fullfile(out,'frozen');fu=fullfile(out,'full');
for p={off,fu},if ~isfolder(p{1}),mkdir(p{1});end;end
global ulFunctionEvaluations llFunctionEvaluations
u=ulFunctionEvaluations;l=llFunctionEvaluations;st=rng; guard=onCleanup(@() restore(st,u,l));
testSelection();
n=0;
for smd=problems
 for r=1:nRuns
    seed=20*(smd-1)+r;
    for name=["A0","A1","C1","C2"]
        f=sprintf('SMD%d_%s_run%02d.mat',smd,name,r);
        a=load(fullfile(src,'full',f),'BI','meta');
        id=4;if name=="A0",id=0;elseif name=="A1",id=1;end
        BI=nonlinearInjectionProblem(smd,seed,id);BI.recordStartStudy=true;
        if id==4,BI.rbfStartStrategy="B1";BI.rbfHistorySelection=['S' char(extractAfter(name,1))];end
        assert(isequaln(a.BI,BI)&&a.meta.seed==seed && a.meta.variant==name);
        if ~isfile(fullfile(fu,f)),copyfile(fullfile(src,'full',f),fu);end
    end
    file=fullfile(off,sprintf('SMD%d_run%02d.mat',smd,r));
    c=load(fullfile(fu,sprintf('SMD%d_C1_run%02d.mat',smd,r)));
    g=c.ins.predictionInjectionLog;n=n+numel(g)-10;
    if isfile(file), continue;end
    old=load(fullfile(src,'frozen',sprintf('SMD%d_run%02d.mat',smd,r)));
    states=cell(numel(g)-10,1);archive=[];BI=c.BI;opt=predictionInjectionOptions(BI);
    for t=1:numel(g)-1
        e=g(t);rows=[repmat(t,8,1),(1:8)',e.joint_for_cma_update(:,1:2),e.population_UF(:)];
        if e.external_refinement_upper_evaluated,rows(end+1,:)=[t 9 e.external_refinement_joint(1:2) e.external_refinement_UF];end
        archive=[archive;rows];archive=archive(archive(:,1)>t-10,:);
        if t<10,continue;end
        M=old.states{t-9}(1:2);base=M{1};
        assert(isequaln(base.points,e.next_prediction_model.points)&&isequal(base.reference,e.cma_mean_before_sampling(1:2)));
        pool=rbfStartCandidatePool(2,(BI.u_lb-base.reference)/base.scale,(BI.u_ub-base.reference)/base.scale,1,200,base.seed);
        for k=1:6
            if k>2
                BI.rbfHistorySelection=sprintf('F%d',k-2);
                M{k}=fitInjectionSurrogateFromArchive(archive,base.reference,t,BI,opt);
            end
            m=M{k};assert(m.scale==base.scale && m.seed==base.seed && isequal(m.reference,base.reference));
            assert(size(unique(m.selectedSamples(:,1:2),'rows'),1)==40 && all(ismember(m.selectedSamples,archive,'rows')));
            if ~isempty(m.starts)
                assert(numel(m.starts)==5 && all(ismember(vertcat(m.starts.start),pool,'rows')) && all([m.starts.evaluations]<=90) && all([m.starts.updates]<=30));
            end
        end
        states{t-9}=M;
    end
    tmp=[tempname(off) '.mat'];save(tmp,'states','smd','r','-v7');movefile(tmp,file);
 end
 fprintf('SMD%d frozen verified, cumulative %d\n',smd,n);
end
assert(isequal(st,rng)&&isequaln(u,ulFunctionEvaluations)&&isequaln(l,llFunctionEvaluations));
if isequal(problems,1:8)&&nRuns==20,assert(n==6313);end
for smd=problems
 for r=1:nRuns
    seed=20*(smd-1)+r;
    c=load(fullfile(fu,sprintf('SMD%d_C1_run%02d.mat',smd,r)));
    for j=1+mod((0:3)+seed-1,4)
        name="F"+j;file=fullfile(fu,sprintf('SMD%d_%s_run%02d.mat',smd,name,r));if isfile(file),continue;end
        BI=c.BI;BI.rbfHistorySelection=char(name);
        rng(seed,'twister');timer=tic;ins=BLCMAES(BI);seconds=toc(timer);
        meta=struct('smd',smd,'run',r,'seed',seed,'id',4,'variant',name,'seconds',seconds,'matlab',version);
        g=ins.predictionInjectionLog;cg=c.ins.predictionInjectionLog;
        assert(all([g.consistency_passed]) && all([g.population_size]==8) && all([g.normal_sample_count]+[g.injected_count]==8) && all([g.injected_count]<=3));
        assert(ins.UFEs==8*numel(g)+nnz([g.population_refinement_upper_evaluated])+nnz([g.external_refinement_upper_evaluated]));
        assert(ins.LFEs==sum(arrayfun(@(e)sum(e.raw_LFE)+e.refinement_LFE,g)));
        assert(isequal(vertcat(g(1:10).population_UF),vertcat(cg(1:10).population_UF)));
        for t=10:numel(g)-1
            m=g(t).next_prediction_model;
            if m.valid,assert(isequal(m.points,g(t+1).upper_after_injection(g(t+1).injected_indices,:)));else,assert(g(t+1).injected_count==0);end
        end
        tmp=[tempname(fu) '.mat'];save(tmp,'ins','meta','BI','-v7');movefile(tmp,file);
    end
 end
 fprintf('SMD%d F1-F4 verified\n',smd);
end
end
function testSelection()
a=[repelem((1:10)',9),repmat((1:9)',10,1),(1:90)',zeros(90,1),repmat([2 2 5 7 1 3 4 6 99]',10,1)];
for j=1:4
    name=sprintf('F%d',j);[~,~,v]=selectGenerationHistory(a,[0 0],10,name,1);
    I=v.sample_ids;assert(all(I(:,2)<=8));
    switch j
        case 1,assert(min(I(:,1))==6);
        case 2,[~,~,b]=selectGenerationHistory(a,[0 0],10,name,1);assert(isequal(I,b.sample_ids)&&all(accumarray(I(:,1),1)==4));
        case 3,assert(isequal(I(:,2),repmat([4;8;3;7],10,1)));
        case 4,assert(isequal(I(:,2),repmat([4;3;6;5],10,1)));
    end
    [~,y]=selectGenerationHistory(a(1:end-2,:),[0 0],10,name,1);assert(isempty(y));
end
end
function restore(st,u,l)
global ulFunctionEvaluations llFunctionEvaluations
rng(st);ulFunctionEvaluations=u;llFunctionEvaluations=l;
end
