function exportSingleWeights(mode,problems,seeds,workers)
if nargin<2,problems=1:8;end
if nargin<3,seeds=1:20;end
if nargin<4,workers=0;end
root=fileparts(fileparts(mfilename('fullpath')));addpath(fullfile(root,'joint_weight_study'));
[R,S]=ndgrid(seeds,problems);
if workers>1
 if isempty(gcp('nocreate')),parpool('Processes',workers);end
 parfor i=1:numel(R),one(root,string(mode),S(i),R(i));end
else
 for i=1:numel(R),one(root,string(mode),S(i),R(i));end
end
end

function one(root,mode,s,r)
names=["A0","G1","G2","D3","H1","H2","D1","D2","H3","H4","H5","H6"];
alphas=[0 .25 .5 0 .25 .5 0 0 .25 .5 .25 .5];
batch='SMD1_2_3_4_5_6_7_8_20runs';
out=fullfile(root,'results_single_weights',mode);
leaf=sprintf('SMD%d_run%02d',s,r);dest=fullfile(out,'tables',leaf);
if isfile(fullfile(dest,'runs.csv')),return;end
if ~isfolder(dest),mkdir(dest);end
manifest=readtable(fullfile(root,'results_joint_weights',mode,'tables',leaf,'runs.csv'),'TextType','string');
runs=cell(12,1);gen=runs;states=runs;curves=runs;points=runs;
for j=1:12
 v=names(j);file=sprintf('SMD%d_%s_run%02d.mat',s,v,r);
 if j<=6,file=fullfile(root,manifest.mat_file(manifest.variant==v));
 elseif mode=="early"&&j<=8,file=fullfile(root,'results_cooperative_rbf',batch,file);
 else,file=fullfile(out,file);end
 a=load(file);assert(a.meta.seed==20*(s-1)+r&&string(a.meta.variant)==v);
 assert(isfield(a.BI,'fixedUpperBudget')==(mode=="fixed") && a.BI.UmaxFEs==2500);
 alpha=0;if isfield(a.BI,'upperWeightAlpha'),alpha=a.BI.upperWeightAlpha;end
 assert(alpha==alphas(j));
 [R,G,~,S,C]=describeJointWeightRun(a,0,false);
 R.mat_file=string(erase(file,[root filesep]));R.alpha=alpha;
 g=a.ins.predictionInjectionLog;n=numel(g);extra=zeros(n,6);extra(:,6)=NaN;
 rows=cell(2*(n+1),1);np=0;
 if j>=4
 for t=10:n
    m=g(t).next_prediction_model;
    extra(t,1:5)=[size(m.points,1),numel(m.starts),m.surrogateEvaluations,m.fitSeconds,m.searchSeconds];
    extra(t,6)=0;if ~isempty(m.starts),extra(t,6)=sum([m.starts.seconds]);end
    if t<n
        e=g(t+1);slots=e.injected_indices;
        for k=1:numel(slots)
            slot=slots(k);src=1;rank=k;
            if j<=6,src=m.componentIndex(k);rank=1;elseif any(j==[8,11,12]),src=2;end
            w=NaN;if e.mean_update_applied
                pos=find(e.selected_parent_indices==slot,1);w=0;if ~isempty(pos),w=e.parent_recombination_weights(pos);end
            end
            np=np+1;rows{np}=[t+1,src,rank,slot,m.points(k,:),m.valuesF(k),e.upper_objective_after_true_evaluation(slot), ...
                e.raw_LF(slot),e.raw_RF(slot),e.population_UF(slot),e.fitness_rank(slot),w,0];
        end
    elseif isfield(a.ins,'budgetTail') && ~isempty(a.ins.budgetTail)
        tail=a.ins.budgetTail;
        for slot=tail.injected_indices(:)'
            k=9-slot;src=1;rank=k;
            if j<=6,src=m.componentIndex(k);rank=1;elseif any(j==[8,11,12]),src=2;end
            q=tail.population(slot);np=np+1;
            rows{np}=[t+1,src,rank,slot,m.points(k,:),m.valuesF(k),q.UF,q.LF,q.RF,q.UF,NaN,NaN,1];
        end
    end
 end
 end
 G=[G,array2table(extra,'VariableNames',{'generated_next','descents','surrogate_evals','fit_seconds','search_seconds','descent_seconds'})];
 G.distance2=nan(n,1);G.distance5=nan(n,1);G.direction_angle2=nan(n,1);G.direction_angle5=nan(n,1);
 for t=find(G.injected==2)'
    e=g(t);x=e.joint_for_cma_update(e.injected_indices,:);d=x-e.cma_mean_before_sampling;
    for dim=[2,5]
        z=d(:,1:dim);G.("distance"+dim)(t)=norm(z(1,:)-z(2,:));
        den=prod(vecnorm(z,2,2));if den>0,G.("direction_angle"+dim)(t)=acosd(max(-1,min(1,z(1,:)*z(2,:)'/den)));end
    end
 end
 if np
    P=array2table(vertcat(rows{1:np}),'VariableNames',{'generation','model','model_rank','slot','x1','x2','pred_F','raw_UF','raw_LF','raw_RF','post_UF','selection_rank','weight','terminal_partial'});
    P.error_F=P.pred_F+P.raw_UF;P.variant=repmat(v,np,1);points{j}=P;
 end
 R.descents=sum(G.descents);R.surrogate_evals=sum(G.surrogate_evals);R.fit_seconds=sum(G.fit_seconds);R.search_seconds=sum(G.search_seconds);
 R.descent_seconds=sum(G.descent_seconds,'omitnan');runs{j}=R;gen{j}=G;states{j}=S;curves{j}=C;
end
writetable(vertcat(gen{:}),fullfile(dest,'generations.csv'));writetable(vertcat(states{:}),fullfile(dest,'state.csv'));
writetable(vertcat(curves{:}),fullfile(dest,'convergence.csv'));points=points(~cellfun(@isempty,points));writetable(vertcat(points{:}),fullfile(dest,'predictions.csv'));
tmp=[tempname(dest) '.csv'];writetable(vertcat(runs{:}),tmp);movefile(tmp,fullfile(dest,'runs.csv'));
end
