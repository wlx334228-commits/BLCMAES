function exportJointWeights(mode,problems,runs,workers)
if nargin<2, problems=1:8;end
if nargin<3, runs=1:20;end
if nargin<4,workers=0;end
root=fileparts(fileparts(mfilename('fullpath')));mode=string(mode);
assert(any(mode==["early","fixed"]));
out=fullfile(root,'results_joint_weights',mode);
[R,P]=ndgrid(runs,problems);
if workers>1
    if isempty(gcp('nocreate')),parpool('Processes',workers);end
    parfor j=1:numel(R),exportSeed(root,out,mode,P(j),R(j));end
else
    for j=1:numel(R),exportSeed(root,out,mode,P(j),R(j));end
end
end

function exportSeed(root,out,mode,s,r)
targets=["A0","G1","G2","D3","H1","H2"];batch='SMD1_2_3_4_5_6_7_8_20runs';
dest=fullfile(out,'tables',sprintf('SMD%d_run%02d',s,r));
if isfile(fullfile(dest,'runs.csv')),return;end
if ~isfolder(dest),mkdir(dest);end
gen=cell(6,1);pred=gen;state=gen;curves=gen;frozen=table;runrows=cell(6,1);
for i=1:6
    name=targets(i);file=sprintf('SMD%d_%s_run%02d.mat',s,name,r);
    folder=out;
    if mode=="early" && i<=4
        if i<=3,archive='results_upper_weights';else,archive='results_cooperative_rbf';end
        folder=fullfile(root,archive,batch);
    end
    file=fullfile(folder,file);a=load(file);assert(a.meta.seed==20*(s-1)+r);
    [runrows{i},gen{i},pred{i},state{i},curves{i},f]=describe(a,i,mode=="early"&&name=="D3");
    runrows{i}.mat_file=string(erase(file,[root filesep]));
    if ~isempty(f),frozen=f;end
end
writeTables(gen,'generations',dest);writeTables(pred,'predictions',dest);
writeTables(state,'state',dest);writeTables(curves,'convergence',dest);
if ~isempty(frozen),writetable(frozen,fullfile(dest,'frozen.csv'));end
% Last file is the completion marker; publish it atomically.
tmp=[tempname(dest) '.csv'];writetable(vertcat(runrows{:}),tmp);movefile(tmp,fullfile(dest,'runs.csv'));
end

function writeTables(c,name,dest)
nonempty=c(~cellfun(@isempty,c));
if ~isempty(nonempty),writetable(vertcat(nonempty{:}),fullfile(dest,[name '.csv']));end
end

function [runs,G,P,S,C,F]=describe(a,variant,doFrozen)
g=a.ins.predictionInjectionLog;n=numel(g);ins=a.ins;b=a.BI;seed=a.meta.seed;
tail=[];if isfield(ins,'budgetTail'),tail=ins.budgetTail;end
tag=string(a.meta.variant);
runs=table(a.meta.smd,seed,a.meta.run,tag,abs(ins.UF-b.u_fopt),abs(ins.LF-b.l_fopt),ins.UFEs,ins.LFEs, ...
    ins.UFEs+ins.LFEs,a.meta.seconds,string(g(end).termination_reason),n, ...
    'VariableNames',{'SMD','seed','run_no','variant','upper_error','lower_error','UFE','LFE','TFE','runtime_seconds','termination','complete_generations'});
runs.upper_success=runs.upper_error<b.u_ftol;runs.lower_success=runs.lower_error<b.l_ftol;
runs.joint_success=runs.upper_success&&runs.lower_success;
runs.tail_count=0;if ~isempty(tail),runs.termination="maximum_UFE";runs.tail_count=numel(tail.population);end
cols=["generation","updated","injected","selected","both_not_first","rank34_pair","pred_weight","normal_weight", ...
    "pred_projection2","normal_projection2","pred_projection5","normal_projection5","pred_length2","pred_length5", ...
    "move_length2","move_length5","angle_pred_pair2","angle_pred_pair5","valid_move2","valid_move5", ...
    "UFE","LFE","TFE","upper_error","lower_error","best_UF","future1","future3","future5"];
gg=nan(n,numel(cols));cg=nan(n+1,6);
pcols=["generation","component","generated","injected","slot","x1","x2","predicted_F","raw_UF","raw_LF","raw_RF", ...
    "post_UF","post_LF","post_RF","selection_rank","weight","is_parent","updated","clipped_weighted_1","clipped_weighted_2", ...
    "clipped_weighted_3","clipped_weighted_4","clipped_weighted_5","partial_terminal"];
pp=nan(2*(n+1),numel(pcols));np=0;
sc=["generation","updated","sigma_before","sigma_after",indexed("mean_before",5),indexed("mean_after",5), ...
    indexed("pc_before",5),indexed("pc_after",5),indexed("ps_before",5),indexed("ps_after",5), ...
    indexed("C_before",25),indexed("C_after",25),indexed("parents_in_rank_order",4),indexed("weights",4), ...
    indexed("pred_vector",5),indexed("normal_vector",5),indexed("actual_move",5),indexed("pred_direction",5),indexed("pred_direction_upper",2)];
ss=nan(n,numel(sc));
fc=["generation","alpha","injected","selected","both_not_first","pred_weight","normal_weight", ...
    indexed("newmean",5), indexed("pred_vector",5),indexed("normal_vector",5),indexed("move",5), ...
    "pred_projection2","normal_projection2","pred_projection5","normal_projection5","length2","length5", ...
    "distance_from_original2","distance_from_original5","angle_from_original2","angle_from_original5", ...
    "distance_from_H1_2","distance_from_H1_5","angle_from_H1_2","angle_from_H1_5"];
ff=nan(3*n*doFrozen,numel(fc));nf=0;best=-Inf;
for t=1:n
    e=g(t);idx=e.injected_indices;before=e.cma_mean_before_sampling;after=e.cma_mean_after_update;
    move=after-before;updated=logical(e.mean_update_applied);
    weights=nan(8,1);steps=nan(8,5);ranks=nan(1,4);w=nan(1,4);
    who=nan;both=nan;r34=nan;tot=nan;nt=nan;v=nan(1,5);normal=v;geom=nan(1,10);angle=[NaN NaN];
    if updated
        ranks=reshape(e.selected_parent_indices,1,[]);w=e.parent_recombination_weights(:)';
        weights(:)=0;weights(ranks)=w;
        d=e.sigma_before_sampling*e.parent_clipped_steps;steps(:)=0;steps(ranks,:)=d.*w';
        mask=ismember(ranks,idx);v=sum(steps(idx,:),1);normal=sum(d(~mask,:).*w(~mask)',1);
        assert(norm(move-v-normal)<1e-10*max(1,norm(before)));
        who=nnz(mask);both=who==2 && ~mask(1);r34=all(mask(3:4));
        tot=sum(weights(idx));nt=sum(w(~mask));
        geom=geometry(v,normal,move,before);
        if who==2
            a1=steps(idx(1),:);a2=steps(idx(2),:);
            angle=[ang(a1(1:2),a2(1:2),before(1:2)),ang(a1,a2,before)];
        end
        if doFrozen
            mid=nan(1,5);
            for alpha=[0,.25,.50]
                ww=(1-alpha)*w+alpha/numel(w);
                z=d.*ww';pv=sum(z(mask,:),1);nv=sum(z(~mask,:),1);newmean=before+sum(z,1);dm=newmean-before;
                gg0=geometry(pv,nv,dm,before);
                midstats=nan(1,4);
                if alpha==.25,mid=dm;elseif alpha==.50,midstats=contrast(dm,mid,before);end
                nf=nf+1;ff(nf,:)=[t alpha numel(idx) who both sum(ww(mask)) sum(ww(~mask)) newmean pv nv dm, ...
                    gg0(1:4) gg0(7:8) contrast(dm,move,before) midstats];
            end
        end
    end
    if t<n
        pc=g(t+1).pc_before_sampling;ps=g(t+1).ps_before_sampling;
    elseif ~isempty(tail)
        pc=tail.CMA.pc;ps=tail.CMA.ps;
    else
        assert(~updated);pc=e.pc_before_sampling;ps=e.ps_before_sampling;
    end
    best=max([best;e.upper_objective_after_true_evaluation(:);e.population_UF(:);e.elite_after_refinement_UF]);
    if e.external_refinement_upper_evaluated,best=max(best,e.external_refinement_UF);end
    u=abs(ins.record(t).UF-b.u_fopt);l=abs(ins.record(t).LF-b.l_fopt);
    if t==n && isempty(tail),u=runs.upper_error;l=runs.lower_error;end
    cg(t,:)=[t,e.UFE,e.LFE_total,e.UFE+e.LFE_total,u,l];
    gg(t,:)=[t updated numel(idx) who both r34 tot nt geom(1:8) angle geom(9:10) cg(t,2:end) best nan(1,3)];
    ss(t,:)=[t updated e.sigma_before_sampling e.sigma_after_update before after e.pc_before_sampling pc ...
        e.ps_before_sampling ps e.C_before_sampling(:)' e.C_after_update(:)' ranks w v normal move unit(v,before) unit(v(1:2),before(1:2))];
    if variant>=4 && t>10
        prior=g(t-1).next_prediction_model;
        for k=1:numel(prior.components)
            m=prior.components{k};slotIndex=find(prior.componentIndex==k,1);
            rec=nan(1,numel(pcols));rec(1:4)=[t k m.valid ~isempty(slotIndex)];rec(18)=updated;rec(end)=0;
            if m.valid,rec(6:8)=[m.points(1,:),m.valuesF(1)];end
            if ~isempty(slotIndex)
                j=idx(slotIndex);
                rec(5)=j;
                rec(9:16)=[e.upper_objective_after_true_evaluation(j),e.raw_LF(j),e.raw_RF(j),e.population_UF(j),e.post_LF(j),e.post_RF(j),e.fitness_rank(j),weights(j)];
                if updated,rec(17)=ismember(j,ranks);end
                rec(19:23)=steps(j,:);
            end
            np=np+1;pp(np,:)=rec;
        end
    end
end
for h=[1,3,5]
    gg(1:n-h,cols=="future"+h)=gg(1+h:n,cols=="best_UF")-gg(1:n-h,cols=="best_UF");
end
if ~isempty(tail)
    cg(n+1,:)=[tail.generation,runs.UFE,runs.LFE,runs.TFE,runs.upper_error,runs.lower_error];
    if variant>=4 && n>=10
        prior=g(end).next_prediction_model;
        for k=1:numel(prior.components)
            m=prior.components{k};rankInList=find(prior.componentIndex==k,1);
            rec=nan(1,numel(pcols));rec(1:4)=[tail.generation k m.valid 0];rec(18)=0;rec(end)=1;
            if m.valid,rec(6:8)=[m.points(1,:),m.valuesF(1)];end
            if ~isempty(rankInList)
                slot=9-rankInList;
                if ismember(slot,tail.injected_indices)
                    q=tail.population(slot);rec(4:5)=[1 slot];rec(9:14)=[q.UF q.LF q.RF q.UF q.LF q.RF];
                end
            end
            np=np+1;pp(np,:)=rec;
        end
    end
else,cg=cg(1:n,:);end
G=make(gg,cols,tag);S=make(ss,sc,tag);C=make(cg,["generation","UFE","LFE","TFE","upper_error","lower_error"],tag);
P=make(pp(1:np,:),pcols,tag);F=make(ff(1:nf,:),fc,tag);
end

function T=make(x,cols,v)
T=array2table(x,'VariableNames',cols);T.variant=repmat(v,size(x,1),1);
end
function c=indexed(prefix,n)
c=prefix+"_"+(1:n);
end
function y=unit(v,center)
if norm(v)>1e-12*max(1,norm(center)),y=v/norm(v);else,y=nan(size(v));end
end
function y=ang(a,b,center)
a=unit(a,center);b=unit(b,center);y=NaN;
if all(isfinite([a,b])),y=acosd(min(1,max(-1,a*b')));end
end
function y=geometry(p,n,d,c)
q=nan(2,2);ok=false(1,2);sz=[2,5];
for j=1:2
    k=1:sz(j);x=d(k);ok(j)=norm(x)>1e-12*max(1,norm(c(k)));
    if ok(j),q(:,j)=[p(k);n(k)]*x'/sum(x.^2);end
end
y=[q(:)' norm(p(1:2)) norm(p) norm(d(1:2)) norm(d) ok];
end
function y=contrast(x,ref,c)
y=[norm(x(1:2)-ref(1:2)),norm(x-ref),ang(x(1:2),ref(1:2),c(1:2)),ang(x,ref,c)];
end
