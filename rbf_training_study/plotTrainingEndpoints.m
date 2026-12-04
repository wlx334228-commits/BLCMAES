function plotTrainingEndpoints(out)
a=fullfile(out,'analysis'); dest=fullfile(a,'figures');
if ~isfolder(dest),mkdir(dest);end
D=cell(160,1);i=0;
for smd=1:8
 for r=1:20
    A=load(fullfile(out,'frozen',sprintf('SMD%d_run%02d.mat',smd,r)));
    dat=zeros(12*numel(A.states),10);n=0;
    for j=1:numel(A.states)
        for k=1:4
            m=A.states{j}{k}; nr=size(m.points,1);
            z=(m.points-m.reference)/m.scale;
            dat(n+(1:nr),:)=[repmat([smd,r,j+9,k],nr,1),(1:nr)',z,m.points,m.valuesF];
            n=n+nr;
        end
    end
    i=i+1;D{i}=dat(1:n,:);
 end
end
T=array2table(vertcat(D{:}),'VariableNames',{'SMD','run_no','source_generation','strategy','rank','z1','z2','x1','x2','predicted_F'});
writetable(T,fullfile(a,'frozen_retained_points.csv'));
f=figure('Visible','off','Position',[0 0 950 760]);tiledlayout(2,2);edges=linspace(-1.001,1.001,39); counts=cell(1,4);
for k=1:4
    s=T(T.strategy==k,:); counts{k}=histcounts2(s.z1,s.z2,edges,edges,'Normalization','probability');
end
peak=max(cellfun(@(q)max(q(:)),counts));theta=linspace(0,2*pi,200);
for k=1:4
    ax=nexttile;centers=(edges(1:end-1)+edges(2:end))/2;
    imagesc(centers,centers,counts{k}');axis xy equal;clim([0 peak]);colorbar; hold on
    plot(cos(theta),sin(theta),'w:');title(sprintf('C%d | %d retained points',k,nnz(T.strategy==k)));
    xlabel('Normalized upper variable 1');ylabel('Normalized upper variable 2');xlim([-1 1]);ylim([-1 1]);
end
sgtitle('Frozen model predictions | fraction of retained points per cell');
exportgraphics(f,fullfile(dest,'frozen_point_locations.png'),'Resolution',145);savefig(f,fullfile(dest,'frozen_point_locations.fig'));close(f)
end
