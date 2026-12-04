function plotTrainingSelection(out)
a=fullfile(out,'analysis'); dest=fullfile(a,'figures'); if ~isfolder(dest),mkdir(dest);end
read=@(name) readtable(fullfile(a,name),'TextType','string'); R=read('runs.csv'); T=read('terminal_summary.csv');
V=["A0","A1","C1","C2","C3","C4"]; colors=lines(6);
for smd=[1 7 8]
    S=load(fullfile(out,'frozen',sprintf('SMD%d_run01.mat',smd)));
    A=load(fullfile(out,'full',sprintf('SMD%d_C1_run01.mat',smd)),'BI','ins'); g=A.ins.predictionInjectionLog;
    progress=([g(10:end-1).UFE]-g(10).UFE)/(g(end).UFE-g(10).UFE);[~,j]=min(abs(progress-.5));
    M=S.states{j}; m=M{1};theta=linspace(0,2*pi,140);
    [xx,yy]=meshgrid(linspace(-1,1,105));z=[xx(:),yy(:)];xxp=m.reference+m.scale*z;
    ok=vecnorm(z,2,2)<=1 & all(xxp>=A.BI.u_lb & xxp<=A.BI.u_ub,2);
    F=nan(size(z,1),4);
    for k=1:4
        resp=M{k}.response; F(ok,k)=resp.FMean+resp.FScale*nonlinearInjectionResponse(resp,z(ok,:));
    end
    limits=[min(F,[],'all','omitnan'),max(F,[],'all','omitnan')];
    f=figure('Visible','off','Position',[20 20 1060 830]); tiledlayout(2,2,'TileSpacing','compact');
    for k=1:4
        ax=nexttile; m=M{k};contourf(xx,yy,reshape(F(:,k),size(xx)),linspace(limits(1),limits(2),24),'LineStyle','none');hold on
        clim(limits);colorbar; plot(cos(theta),sin(theta),'k-');train=m.response.centres;
        plot(train(:,1),train(:,2),'k.','MarkerSize',7); plot(0,0,'wo','MarkerFaceColor','k');
        for s=m.starts,plot(s.path(:,1),s.path(:,2),'w-','LineWidth',1.3);plot(s.start(1),s.start(2),'ws','MarkerSize',4);end
        retained=(m.points-m.reference)/m.scale;plot(retained(:,1),retained(:,2),'rp','MarkerFaceColor','r','MarkerSize',10);
        axis equal;xlim([-1.13 1.13]);ylim([-1.13 1.13]); grid on
        title(sprintf('C%d | %d of 40 samples within unit disk',k,nnz(vecnorm(train,2,2)<=1+1e-12)));
    end
    sgtitle(sprintf('SMD%d | run 1 | source generation %d | F = -UF',smd,j+9));store(f,dest,sprintf('surface_SMD%d',smd));
end
curves=read('convergence.csv'); metric=["upper_error","lower_error","UFE","LFE","TFE","runtime_seconds"];
for ii=1:6
    f=figure('Visible','off','Position',[10 10 1160 650]);tiledlayout(2,4,'TileSpacing','compact');
    for smd=1:8
        ax=nexttile; hold on
        for k=1:6
            row=T(T.SMD==smd&T.variant==V(k)&T.metric==metric(ii),:);
            errorbar(k,row.median,row.median-row.q1,row.q3-row.median,'o','Color',colors(k,:),'MarkerFaceColor',colors(k,:));
        end
        if ii<=2, set(ax,'YScale','log');end
        xticks(1:6);xticklabels(V);xlim([.5 6.5]);title("SMD"+smd);grid on
    end
    sgtitle(strrep(metric(ii),'_',' ')+" | median and interquartile range (20 runs)");store(f,dest,"final_"+metric(ii));
end
for budget=["UFE","LFE"]
    for col=["upper_error","lower_error"]
        f=figure('Visible','off','Position',[10 10 1160 650]);tiledlayout(2,4,'TileSpacing','compact');
        for smd=1:8
            ax=nexttile;hold on
            for k=1:6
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
metrics=["MAE_common_scale","spearman","retained","outside_rate","pair_mean","nearest_train"];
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
save(fullfile(a,'training_selection_summary.mat'),'Summary');
end
function store(f,folder,name)
exportgraphics(f,fullfile(folder,name+".png"),'Resolution',145);savefig(f,fullfile(folder,name+".fig"));close(f)
end
