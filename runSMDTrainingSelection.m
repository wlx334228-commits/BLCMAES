function out=runSMDTrainingSelection(problems,nRuns)
% Replay all used B1 sources before conducting the six real-injection runs.
if nargin<1, problems=1:8; end
if nargin<2, nRuns=20; end
validateattributes(nRuns,{'numeric'},{'scalar','integer','>=',1,'<=',20});
validateattributes(problems,{'numeric'},{'vector','integer','>=',1,'<=',8});
assert(numel(unique(problems))==numel(problems));
root=fileparts(mfilename('fullpath'));addpath(root,fullfile(root,'BLEA_D'));
source=fullfile(root,'results_rbf_start_strategies','SMD1-8_20runs','full');
out=fullfile(root,'results_rbf_training_selection',sprintf('SMD%s_%druns',strjoin(string(problems),'_'),nRuns));
off=fullfile(out,'frozen'); full=fullfile(out,'full');
for d={off,full}, if ~isfolder(d{1}),mkdir(d{1});end;end
global ulFunctionEvaluations llFunctionEvaluations
u=ulFunctionEvaluations;l=llFunctionEvaluations;st=rng; guard=onCleanup(@() restore(st,u,l));
for smd=problems
 for r=1:nRuns
    file=fullfile(off,sprintf('SMD%d_run%02d.mat',smd,r)); if isfile(file),continue;end
    a=load(fullfile(source,sprintf('SMD%d_B1_run%02d.mat',smd,r)));
    log=a.ins.predictionInjectionLog; BI=a.BI; opt=predictionInjectionOptions(BI);
    states=cell(numel(log)-10,1); archive=[];
    for t=1:numel(log)-1
        e=log(t); rows=[repmat(t,8,1),(1:8)',e.joint_for_cma_update(:,1:2),e.population_UF];
        if e.external_refinement_upper_evaluated
            rows(end+1,:)=[t 9 e.external_refinement_joint(1:2) e.external_refinement_UF];
        end
        archive=[archive;rows]; archive=archive(archive(:,1)>t-10,:);
        if t<10,continue;end
        orig=e.next_prediction_model; models=cell(4,1);
        for k=1:4
            BI.rbfHistorySelection=['S' num2str(k)];
            m=fitInjectionSurrogateFromArchive(archive,orig.reference,t,BI,opt);
            assert(m.scale==orig.scale && size(unique(m.selectedSamples(:,1:2),'rows'),1)==40);
            if k==1
                assert(isequal(m.selectedSamples,orig.selectedSamples) && isequal(m.valuesF,orig.valuesF) && ...
                    isequal(vertcat(m.starts.start),vertcat(orig.starts.start)) && ...
                    isequal(vertcat(m.starts.z),vertcat(orig.starts.z)) && isequal(m.points,orig.points));
            end
            models{k}=m;
        end
        states{t-9}=models;
    end
    tmp=[tempname(off) '.mat'];save(tmp,'states','smd','r','-v7');movefile(tmp,file);
 end
 fprintf('SMD%d replay verified\n',smd);
end
assert(isequal(st,rng)&&isequaln(u,ulFunctionEvaluations)&&isequaln(l,llFunctionEvaluations));
names=["A0","A1","C1","C2","C3","C4"];ids=[0 1 4 4 4 4]; old=["A0","A1","B1"];
for smd=problems
 for r=1:nRuns
    seed=20*(smd-1)+r;
    for j=1+mod((0:5)+seed-1,6)
        name=names(j);file=fullfile(full,sprintf('SMD%d_%s_run%02d.mat',smd,name,r));if isfile(file),continue;end
        BI=nonlinearInjectionProblem(smd,seed,ids(j)); BI.recordStartStudy=true;
        if j>=3, BI.rbfStartStrategy="B1"; BI.rbfHistorySelection=['S' num2str(j-2)];end
        rng(seed,'twister');timer=tic;ins=BLCMAES(BI);seconds=toc(timer);
        meta=struct('smd',smd,'run',r,'seed',seed,'id',ids(j),'variant',name,'seconds',seconds);
        g=ins.predictionInjectionLog;
        assert(all([g.consistency_passed]) && all([g.population_size]==8) && all([g.injected_count]<=BI.predictionInjection.predictionInjectCount));
        if j<=3
            a=load(fullfile(source,sprintf('SMD%d_%s_run%02d.mat',smd,old(j),r)),'ins');
            assert(isequaln(a.ins.record,ins.record)&&isequaln(a.ins.LFEs,ins.LFEs)&&isequaln(a.ins.UFEs,ins.UFEs));
        end
        tmp=[tempname(full) '.mat'];save(tmp,'ins','meta','BI','-v7');movefile(tmp,file);
    end
 end
 fprintf('SMD%d full runs verified\n',smd);
end
end
function restore(st,u,l)
global ulFunctionEvaluations llFunctionEvaluations
rng(st);ulFunctionEvaluations=u;llFunctionEvaluations=l;
end
