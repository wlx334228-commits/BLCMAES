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
    [runrows{i},gen{i},pred{i},state{i},curves{i},f]=describeJointWeightRun(a,i,mode=="early"&&name=="D3");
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
