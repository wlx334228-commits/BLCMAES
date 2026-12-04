function out=runSMDCooperativeRbf(problems,nRuns)
if nargin<1,problems=1:8;end
if nargin<2,nRuns=20;end
validateattributes(problems,{'numeric'},{'vector','integer','>=',1,'<=',8});
validateattributes(nRuns,{'numeric'},{'scalar','integer','>=',1,'<=',20});
root=fileparts(mfilename('fullpath'));addpath(fullfile(root,'BLEA_D'));
out=fullfile(root,'results_cooperative_rbf',sprintf('SMD%s_%druns',strjoin(string(problems),'_'),nRuns));
if ~isfolder(out),mkdir(out);end
names=["A0","A1","C1","C2","D1","D2","D3"];ids=[0,1,4,4,4,4,4];
old=fullfile(root,'results_rbf_training_selection','SMD1_2_3_4_5_6_7_8_20runs','full');
for smd=problems
 for r=1:nRuns
    seed=20*(smd-1)+r;
    for j=1+mod((0:6)+seed-1,7)
        name=names(j);file=fullfile(out,sprintf('SMD%d_%s_run%02d.mat',smd,name,r));if isfile(file),continue;end
        BI=nonlinearInjectionProblem(smd,seed,ids(j));BI.recordStartStudy=true;
        if j>=3
            BI.rbfStartStrategy="B1";BI.rbfHistorySelection='S1';
            if j==4||j==6,BI.rbfHistorySelection='S2';end
        end
        if j>=5,BI.predictionInjection.mode='K2';BI.predictionInjection.predictionInjectCount=2;end
        if name=="D3",BI.rbfCooperation=struct('strategies',["S1","S2"],'limits',[1 1]);end
        rng(seed,'twister');timer=tic;ins=BLCMAES(BI);seconds=toc(timer);
        meta=struct('smd',smd,'run',r,'seed',seed,'id',ids(j),'variant',name,'seconds',seconds);
        g=ins.predictionInjectionLog;
        assert(all([g.consistency_passed]) && all([g.population_size]==8) && all([g.injected_count]<=BI.predictionInjection.predictionInjectCount));
        assert(ins.UFEs==8*numel(g)+nnz([g.population_refinement_upper_evaluated])+nnz([g.external_refinement_upper_evaluated]));
        assert(ins.LFEs==sum(arrayfun(@(e)sum(e.raw_LFE)+e.refinement_LFE,g)));
        if j<=4
            previous=fullfile(old,sprintf('SMD%d_%s_run%02d.mat',smd,name,r));
            if isfile(previous)
                a=load(previous,'ins');assert(isequaln(a.ins.record,ins.record) && isequaln(a.ins.LFEs,ins.LFEs) && a.ins.UFEs==ins.UFEs);
            end
        end
        if name=="D3"
            verifySources(g,nRuns==1);
        end
        tmp=[tempname(out) '.mat'];save(tmp,'ins','BI','meta','-v7');movefile(tmp,file);
    end
 end
 fprintf('Completed SMD%d (%d seeds, seven variants)\n',smd,nRuns);
end
end
function verifySources(g,smoke)
assert(~keepCooperativeRbfPoint([0 0],[.01 0],1,.01) && keepCooperativeRbfPoint([0 0],[.011 0],1,.01));
different=false;
for t=10:numel(g)-1
    p=g(t).next_prediction_model;e=g(t+1);
    assert(isequal(p.points,e.upper_after_injection(e.injected_indices,:)) && e.normal_sample_count+size(p.points,1)==8);
    if numel(p.components)~=2,assert(~p.valid);continue;end
    first=p.components{1};second=p.components{2};
    valid=[first.valid,second.valid];
    if all(valid)
        if norm(first.points-second.points)/p.scale<=.01,assert(isequal(p.componentIndex,1));
        else,assert(isequal(p.componentIndex,[1 2]));end
    else,assert(isequal(p.componentIndex(:),reshape(find(valid),[],1)));end
    if smoke
        for k=1:2
            m=p.components{k};assert(m.scale==p.scale && size(unique(m.selectedSamples(:,1:2),'rows'),1)==40);
            assert(size(p.sharedPool,1)==200 && numel(m.starts)==5 && all([m.starts.evaluations]<=90) && all([m.starts.updates]<=30));
            vals=nonlinearInjectionResponse(m.response,p.sharedPool);[~,idx]=sort(vals);
            z=selectRbfDescentStarts(p.sharedPool,vals,idx,krigingTaylorOptions,struct('strategy',"B1"),[],[],1);
            assert(isequal(z,vertcat(m.starts.start)));
        end
        different=different||~isequal(sortrows(first.selectedSamples(:,1:2)),sortrows(second.selectedSamples(:,1:2)));
    end
end
if smoke,assert(different);end
end
