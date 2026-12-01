function finalizeRbfStartArchive(out)
% Portable summaries accompany the native, per-run MAT records.
for section=["frozen","full"]
    folder=fullfile(out,section); files=dir(fullfile(folder,'*.csv')); summary=struct;
    for k=1:numel(files)
        [~,name]=fileparts(files(k).name);
        if isempty(regexp(name,'_SMD[0-9]+$','once')) && ~strcmp(name,'injected_individuals')
            summary.(name)=readtable(fullfile(folder,files(k).name),'TextType','string');
        end
    end
    save(fullfile(folder,'statistical_results.mat'),'summary');
end
end
