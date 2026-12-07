function out=runSMDCooperativeMultiPoint(problems,nRuns)
% D4 is the only newly timed optimizer. The previous seven controls are read-only.
if nargin<1, problems=1:8; end
if nargin<2, nRuns=20; end
validateattributes(problems,{'numeric'},{'vector','integer','>=',1,'<=',8})
validateattributes(nRuns,{'numeric'},{'scalar','integer','positive','<=',20})
root=fileparts(mfilename('fullpath')); addpath(fullfile(root,'BLEA_D'));
previous=fullfile(root,'results_cooperative_rbf','SMD1_2_3_4_5_6_7_8_20runs');
out=fullfile(root,'results_cooperative_rbf_multipoint',sprintf('SMD%s_%druns',strjoin(string(problems),'_'),nRuns));
if ~isfolder(out), mkdir(out); end
for smd=problems
    for r=1:nRuns
        file=fullfile(out,sprintf('SMD%d_D4_run%02d.mat',smd,r));
        if isfile(file), continue; end
        seed=20*(smd-1)+r;
        old=load(fullfile(previous,sprintf('SMD%d_D3_run%02d.mat',smd,r)),'BI','meta');
        BI=old.BI;
        assert(old.meta.seed==seed && old.meta.smd==smd && old.meta.run==r && ...
            isequal(BI.rbfCooperation.strategies,["S1","S2"]) && isequal(BI.rbfCooperation.limits,[1 1]) && ...
            BI.predictionInjection.predictionInjectCount==2 && BI.predictionInjection.randomSeed==seed);
        BI.rbfCooperation.limits=[3 3]; BI.predictionInjection.mode='K6'; BI.predictionInjection.predictionInjectCount=6;
        rng(seed,'twister'); clock=tic; ins=BLCMAES(BI); seconds=toc(clock);
        meta=struct('smd',smd,'run',r,'seed',seed,'variant',"D4",'id',4,'seconds',seconds, ...
            'matlab',version,'platform',computer);
        g=ins.predictionInjectionLog;
        assert(all([g.consistency_passed]) && all([g.population_size]==8) && all([g.normal_sample_count]+[g.injected_count]==8));
        assert(ins.UFEs==8*numel(g)+nnz([g.population_refinement_upper_evaluated])+nnz([g.external_refinement_upper_evaluated]));
        assert(ins.LFEs==sum(arrayfun(@(e)sum(e.raw_LFE)+e.refinement_LFE,g)));
        for t=10:numel(g)-1
            p=g(t).next_prediction_model; e=g(t+1);
            assert(isequal(p.points,e.upper_after_injection(e.injected_indices,:)) && size(p.points,1)<=6);
            assert(all(pdist(p.points)/p.scale>.01));
            kept=zeros(0,2); sources=[]; ranks=[];
            for c=1:numel(p.components)
                m=p.components{c}; assert(size(m.points,1)==min(3,m.distinctCount) && issorted(m.valuesF));
                for j=1:size(m.points,1)
                    if all(vecnorm(kept-m.points(j,:),2,2)>.01*p.scale)
                        kept(end+1,:)=m.points(j,:);sources(end+1)=c;ranks(end+1)=j; %#ok<AGROW>
                    end
                end
            end
            assert(isequal(p.points,kept) && isequal(p.componentIndex,sources) && isequal(p.componentRank,ranks));
        end
        tmp=[tempname(out) '.mat'];save(tmp,'BI','ins','meta','-v7');movefile(tmp,file);
    end
    fprintf('D4 SMD%d: %d runs complete.\n',smd,nRuns);
end
end
