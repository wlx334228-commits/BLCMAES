function out=runSMDI2HighDim(dims,problems,runs,workers)
% Paired original, one quadratic, and I2. Dimensions are upper + lower.
if nargin<1,dims=[10 20];end
if nargin<2,problems=1:8;end
if nargin<3,runs=1:20;end
if nargin<4,workers=5;end
assert(all(ismember(dims,[10 20])) && all(ismember(problems,1:8)) && all(ismember(runs,1:20)));
root=fileparts(mfilename('fullpath'));addpath(fullfile(root,'BLEA_D'));
out=fullfile(root,'results_i2','high_dim');
if ~isfolder(out),mkdir(out);end
[R,S,D]=ndgrid(unique(runs),unique(problems),unique(dims));
% Distribute the larger problems first.
[~,order]=sort(D(:)*100+S(:),'descend');
if workers>1
    if isempty(gcp('nocreate')),parpool('Processes',workers);end
    parfor k=1:numel(order)
        i=order(k);paired(out,D(i),S(i),R(i));
    end
else
    for i=order',paired(out,D(i),S(i),R(i));end
end
end

function paired(out,d,s,r)
p=dimensionProfile(d);
seed=20*(s-1)+r; n=p.populationSize;
c=i2Config();c.maxTraining=p.sampleCount;c.minTraining=max(c.minTraining,p.quadraticCoefficientCount);
base=getBLOPinfo('SMD',s,d);
assert(base.u_dim==d/2 && base.l_dim==d/2 && 4+floor(3*log(base.dim))==n);
for f={'UmaxFEs','UmaxImprFEs','LmaxFEs','LmaxImprFEs'}
    base.(f{1})=p.(f{1});
end
flags=nonlinearInjectionProblem(s,seed,1);
for f={'enablePredictionCorrection','predictionCorrection','enableIndividualPredictionCorrection', ...
        'individualPredictionCorrection','measureSurrogateRuntime','predictionInjection'}
    base.(f{1})=flags.(f{1});
end
base.recordStartStudy=true;
for f={'sampleCount','startGeneration','historyGenerations','useAllHistory','maxPredictionNormalizedDistance'}
    base.predictionInjection.(f{1})=p.(f{1});
end
stem=fullfile(out,sprintf('D%d_SMD%d_run%02d',d,s,r));
names=["A0","A1","I2"];
% Rotate timed runs to spread warm-up/ordering effects.
order=circshift(1:3,mod(seed,3));
warm=cell(1,3); rows=cell(3,1);generations=cell(3,1);
for k=order
    BI=base;variant=names(k);
    BI.predictionInjection.mode=sprintf('K%d',k-1);
    BI.predictionInjection.predictionInjectCount=k-1;
    if k==3
        BI.i2=c;BI.predictionInjection.candidatePolicy='surrogate_direct';
    end
    file=[stem '_' char(variant) '.mat'];
    cached=isfile(file);
    if cached
        saved=load(file,'BI','meta','ins');
        assert(isequaln(saved.BI,BI) && saved.meta.seed==seed && saved.meta.variant==variant);
        ins=saved.ins;meta=saved.meta;clear saved
    else
        rng(seed,'twister');timer=tic;ins=BLCMAES(BI);seconds=toc(timer);
        meta=struct('smd',s,'run',r,'seed',seed,'variant',variant,'seconds',seconds);
    end
    g=ins.predictionInjectionLog;N=numel(g);w=min(c.warmup,N);
    warm{k}={ins.record(1:w),{g(1:w).joint_for_cma_update}};
    assert(all([g.consistency_passed]) && all([g.population_size]==n) && all([g.injected_count]<=k-1));
    assert(~any([g(1:w).injected_count]));
    assert(ins.UFEs==n*N+nnz([g.population_refinement_upper_evaluated])+nnz([g.external_refinement_upper_evaluated]));
    assert(ins.LFEs==sum(arrayfun(@(e)sum(e.raw_LFE)+e.refinement_LFE,g)));
    if k==3
        tree=g(end).next_prediction_model.finalTree;
        assert(numel(tree.UF)==n*N && all(tree.valid) && all(tree.region>0));
    end
    G=zeros(N,15);reasons=strings(N,1);
    for t=1:N
        e=g(t);idx=e.injected_indices;cnt=numel(idx);m=e.next_prediction_model;
        assert(cnt==e.injected_count);
        if e.mean_update_applied
            assert(isequal(reshape(e.fitness_rank(e.selected_parent_indices),1,[]),1:floor(n/2)));
        end
        uf=ins.record(t).UF;lf=ins.record(t).LF;
        if t==N,uf=ins.UF;lf=ins.LF;end
        G(t,1:9)=[t e.UFE e.LFE_total abs(uf-BI.u_fopt) abs(lf-BI.l_fopt) cnt ...
            e.mean_update_applied sum(ismember(idx,e.selected_parent_indices)) ismember(e.generation_best_index,idx)];
        if k==3
            ids=(t-1)*n+(1:n);
            assert(isequal(tree.rank(ids),e.fitness_rank) && sum(tree.label(ids))==floor(n*c.eliteFraction));
            if t>c.warmup
                prev=g(t-1).next_prediction_model;
                assert(isequal(prev.points,e.upper_entering_lower_search(idx,:)));
                for h=1:cnt
                    j=1;
                    while prev.nodes(j).axis~=0
                        a=prev.nodes(j);j=a.children(1+(prev.points(h,a.axis)>a.cut));
                    end
                    assert(j==prev.regions(h));
                end
            end
            G(t,10:11)=[nnz([m.nodes.axis]==0) size(m.splits,1)];
            if t>=c.warmup && t<N
                L=m.leaves;
                G(t,12:15)=[sum([L.attempted]) sum([L.fit]) sum([L.valid]) size(m.points,1)];
                reasons(t)=strjoin(string({L.reason}),'|');
            end
        elseif k==2 && t>=c.warmup && t<N
            G(t,12:15)=[size(m.selectedSamples,1)==p.sampleCount all(isfinite(m.coefficients)) m.valid m.valid];
            reasons(t)=string(m.reason);
        end
    end
    assert(G(end,2)==ins.UFEs && G(end,3)==ins.LFEs);
    if ~cached
        tmp=[tempname(out) '.mat'];save(tmp,'ins','BI','meta','-v7');movefile(tmp,file);
    end
    info=table(d,s,r,seed,variant,'VariableNames',{'dimension','SMD','run','seed','variant'});
    T=array2table(G,'VariableNames',{'generation','UFE','LFE','upper_error','lower_error','injected', ...
        'updated','parents','best_injected','leaves','splits','attempts','fits','valid','retained'});
    T.reasons=reasons;generations{k}=[info(ones(N,1),:) T];
    rows{k}=[info table(G(end,4),G(end,5),ins.UFEs,ins.LFEs,ins.UFEs+ins.LFEs,meta.seconds, ...
        string(g(end).termination_reason),G(end,4)<BI.u_ftol,G(end,5)<BI.l_ftol,N,max(0,N-c.warmup), ...
        sum(G(:,6)),nnz(G(:,6)),nnz(G(:,6)==2),sum(G(:,6).*G(:,7)),sum(G(:,8).*G(:,7)), ...
        G(end,10),sum(G(:,12)),sum(G(:,13)),sum(G(:,14)), ...
        'VariableNames',{'upper_error','lower_error','UFE','LFE','TFE','runtime_seconds','termination', ...
        'upper_ok','lower_ok','generations','opportunities','injected','injection_gens','two_gens', ...
        'competed','parents','leaves','attempts','fits','valid'})];
end
assert(isequaln(warm{1},warm{2},warm{3}),'First 10 generations differ.');
writetable(vertcat(generations{:}),[stem '_generations.csv']);
writetable(vertcat(rows{:}),[stem '_runs.csv']);
fprintf('D%d SMD%d run%02d  I2 %d injections, %d leaves, %d UFE, %d LFE\n', ...
    d,s,r,rows{3}.injected,rows{3}.leaves,rows{3}.UFE,rows{3}.LFE);
end

function profile = dimensionProfile(totalDim)
%DIMENSIONPROFILE Original SMD budgets plus fixed high-dimensional fitting.
validateattributes(totalDim,{'numeric'}, ...
    {'real','finite','scalar','integer'});
switch totalDim
    case 5
        profile = struct('totalDim',5,'upperDim',2,'lowerDim',3, ...
            'populationSize',8,'quadraticCoefficientCount',6, ...
            'UmaxFEs',2500,'UmaxImprFEs',350, ...
            'LmaxFEs',250,'LmaxImprFEs',25, ...
            'startGeneration',10,'historyGenerations',10, ...
            'useAllHistory',false,'sampleCount',40, ...
            'maxPredictionNormalizedDistance',Inf,'generateFigures',true);
    case 10
        profile = struct('totalDim',10,'upperDim',5,'lowerDim',5, ...
            'populationSize',10,'quadraticCoefficientCount',21, ...
            'UmaxFEs',3500,'UmaxImprFEs',500, ...
            'LmaxFEs',350,'LmaxImprFEs',35, ...
            'startGeneration',10,'historyGenerations',10, ...
            'useAllHistory',true,'sampleCount',100, ...
            'maxPredictionNormalizedDistance',10,'generateFigures',false);
    case 20
        profile = struct('totalDim',20,'upperDim',10,'lowerDim',10, ...
            'populationSize',12,'quadraticCoefficientCount',66, ...
            'UmaxFEs',5000,'UmaxImprFEs',750, ...
            'LmaxFEs',500,'LmaxImprFEs',50, ...
            'startGeneration',10,'historyGenerations',10, ...
            'useAllHistory',true,'sampleCount',300, ...
            'maxPredictionNormalizedDistance',10,'generateFigures',false);
    otherwise
        error('BLCMAES:PredictionInjectionDimension', ...
            'Supported total dimensions are 5, 10, and 20.');
end
end
