function plotGenerationStudy(out,part)
if nargin<2,part="all";end
a=fullfile(out,'analysis'); dest=fullfile(a,'figures'); if ~isfolder(dest),mkdir(dest);end
read=@(name) readtable(fullfile(a,name),'TextType','string');
V=["A0","A1","C1","C2","F1","F2","F3","F4"]; colors=[lines(7);.15 .15 .15];
if part~="summary"
for smd=[1 7 8]
    S=load(fullfile(out,'frozen',sprintf('SMD%d_run01.mat',smd)));
    A=load(fullfile(out,'full',sprintf('SMD%d_C1_run01.mat',smd)),'BI','ins'); g=A.ins.predictionInjectionLog;
    progress=([g(10:end-1).UFE]-g(10).UFE)/(g(end).UFE-g(10).UFE);[~,j]=min(abs(progress-.5));
    M=S.states{j}; m=M{1};theta=linspace(0,2*pi,140);
    [xx,yy]=meshgrid(linspace(-1,1,105));z=[xx(:),yy(:)];xxp=m.reference+m.scale*z;
    ok=vecnorm(z,2,2)<=1 & all(xxp>=A.BI.u_lb & xxp<=A.BI.u_ub,2);
    F=nan(size(z,1),6);
    for k=1:6
        resp=M{k}.response; F(ok,k)=resp.FMean+resp.FScale*nonlinearInjectionResponse(resp,z(ok,:));
    end
    limits=[min(F,[],'all','omitnan'),max(F,[],'all','omitnan')];
    X=reshape(xxp(:,1),size(xx));Y=reshape(xxp(:,2),size(yy));
    ref=m.reference;R=m.scale;U=cellfun(@(h)h.selectedSamples,M,'UniformOutput',false);U=vertcat(U{:});
    bound=1.08*max([R;abs(U(:,1)-ref(1));abs(U(:,2)-ref(2))]);
    for mode=["surface","training"]
        f=figure('Visible','off','Position',[20 20 1370 825]);tiledlayout(2,3,'TileSpacing','compact');
        for k=1:6
            nexttile;m=M{k};train=m.selectedSamples;pts=m.points;
            if mode=="surface"
                contourf(X,Y,reshape(F(:,k),size(xx)),linspace(limits(1),limits(2),32),'LineStyle','none');hold on
                scatter(train(:,3),train(:,4),16,'k','filled');clim(limits);
                for a=m.starts
                    path=ref+R*a.path;plot(path(:,1),path(:,2),'w-','LineWidth',1);
                end
                extent=1.1*R;
            else
                scatter(train(:,3),train(:,4),34,-train(:,5),'filled','MarkerEdgeColor','k');hold on
                clim([min(-U(:,5)),max(-U(:,5))]);extent=bound;
            end
            colorbar;plot(ref(1)+R*cos(theta),ref(2)+R*sin(theta),'k-');plot(ref(1),ref(2),'kx','MarkerSize',10);
            if ~isempty(pts),plot(pts(:,1),pts(:,2),'rp','MarkerFaceColor','r','MarkerSize',10);end
            axis equal;xlim(ref(1)+[-1 1]*extent);ylim(ref(2)+[-1 1]*extent);grid on
            xlabel('x_1');ylabel('x_2');title(V(k+2)+" | "+size(pts,1)+" predictions");
        end
        sgtitle(sprintf('SMD%d | run 1 | generation %d | %s F = -UF | red stars: predictions',smd,j+9,mode));store(f,dest,mode+"_SMD"+smd);
    end
end
end
if part=="landscape",return;end
T=read('terminal_summary.csv');
curves=read('convergence.csv'); metric=["upper_error","lower_error","UFE","LFE","TFE","runtime_seconds"];
for ii=1:6
    f=figure('Visible','off','Position',[10 10 1160 650]);tiledlayout(2,4,'TileSpacing','compact');
    for smd=1:8
        ax=nexttile; hold on
        for k=1:8
            row=T(T.SMD==smd&T.variant==V(k)&T.metric==metric(ii),:);
            errorbar(k,row.median,row.median-row.q1,row.q3-row.median,'o','Color',colors(k,:),'MarkerFaceColor',colors(k,:));
        end
        if ii<=2, set(ax,'YScale','log');end
        xticks(1:8);xticklabels(V);xlim([.5 8.5]);title("SMD"+smd);grid on
    end
    sgtitle(strrep(metric(ii),'_',' ')+" | median and interquartile range (20 runs)");store(f,dest,"final_"+metric(ii));
end
for budget=["UFE","LFE","TFE"]
    for col=["upper_error","lower_error"]
        f=figure('Visible','off','Position',[10 10 1160 650]);tiledlayout(2,4,'TileSpacing','compact');
        for smd=1:8
            ax=nexttile;hold on
            for k=1:8
                x=curves(curves.SMD==smd & curves.variant==V(k) & curves.budget==budget & curves.n_observed>=10,:);
                plot(x.checkpoint,x.(col),'Color',colors(k,:),'LineWidth',1.4,'DisplayName',V(k));
            end
            set(ax,'YScale','log');title("SMD"+smd);grid on;xlabel(budget);
            if smd==1,legend('FontSize',7);end
        end
        sgtitle(strrep(col,'_',' ')+" | median among observed runs, at least 10 per point");
        store(f,dest,"convergence_"+budget+"_"+col);
    end
end
M=read('frozen_models_overall.csv');
metrics=["MAE_common_scale","spearman","top25_scaled","best_hit","train_outside","retained"];
f=figure('Visible','off','Position',[20 20 1030 620]); tiledlayout(2,3);
for key=metrics
    nexttile;bar(categorical(M.variant),M.(key),'FaceColor',[.18 .42 .61]);title(strrep(key,'_',' '));grid on
end
sgtitle('Common frozen states | mean of independent runs');store(f,dest,'frozen_validation');
plots=dir(fullfile(a,'*.csv')); Summary=struct();
for e=plots'
    [~,base]=fileparts(e.name);
    if startsWith(base,'individuals')||startsWith(base,'external_refinements')||~isvarname(base),continue;end
    Summary.(base)=read(e.name);
end
save(fullfile(a,'generation_summary.mat'),'Summary');
end
function store(f,folder,name)
exportgraphics(f,fullfile(folder,name+".png"),'Resolution',145);savefig(f,fullfile(folder,name+".fig"));close(f)
end
