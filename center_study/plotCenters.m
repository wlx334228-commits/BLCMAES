function plotCenters(out)
if nargin==0,out='results_rbf_centers/full';end
C=readtable(fullfile(out,'convergence.csv'),'TextType','string');
names=["A0","A1","C1","C2","D1","D3","D4","E1","E2"];
palette=[.48 .48 .48;.05 .05 .05;.10 .55 .65;.43 .68 .17;.72 .53 .18;.58 .40 .68;.07 .28 .74;.80 .16 .14;.00 .50 .35];
dest=fullfile(out,'figures');if ~isfolder(dest),mkdir(dest);end
for b=["UFE","LFE","TFE"]
 for metric=["upper_error","lower_error"]
    f=figure('Visible','off','Position',[20 20 1480 700]);layout=tiledlayout(2,4,'TileSpacing','compact','Padding','compact');
    for i=1:8
        ax=nexttile;hold on
        for k=1:numel(names)
            rows=C.SMD==i & C.variant==names(k) & C.budget==b & C.runs_observed>=10;
            plot(ax,C.checkpoint(rows),C.(metric)(rows),'LineWidth',1+(k>=7)*.9,'Color',palette(k,:),'DisplayName',names(k));
        end
        title("SMD"+i);xlabel(b);grid on;set(ax,'YScale','log');
        if i==1,l=legend('NumColumns',8);l.Layout.Tile='north';end
    end
    title(layout,strrep(metric,'_',' ')+" | median, at least 10 observed runs")
    store(f,fullfile(dest,b+"_"+metric));
 end
end
for smd=[1 7 8]
 a=load(fullfile(out,sprintf('SMD%d_E2_run01.mat',smd)));
 g=a.ins.predictionInjectionLog;
 f=figure('Visible','off','Position',[10 10 1050 1390]);tiledlayout(3,2,'TileSpacing','compact')
 for target=[1/6 1/2 5/6]
    [~,idx]=min(abs(([g(10:end-1).UFE]-g(10).UFE)/(g(end).UFE-g(10).UFE)-target));
    p=g(idx+9).next_prediction_model;
    X=[p.components{1}.selectedSamples(:,3:4);p.components{2}.selectedSamples(:,3:4)];
    ctr=[p.reference;p.bestCenter];r=[p.scale;p.components{2}.scale];
    lo=min([X;ctr-r]);hi=max([X;ctr+r]);mid=(lo+hi)/2;span=max(hi-lo)*.56;
    [x,y]=meshgrid(linspace(mid(1)-span,mid(1)+span,150),linspace(mid(2)-span,mid(2)+span,150));
    range=[];
    for c=1:2
        b=p.components{c};Z=([x(:),y(:)]-b.reference)/b.scale;
        val=nonlinearInjectionResponse(b.response,Z)*b.response.FScale+b.response.FMean;
        val(vecnorm(Z,2,2)>1 | any([x(:),y(:)]<a.BI.u_lb | [x(:),y(:)]>a.BI.u_ub,2))=NaN;
        V{c}=reshape(val,size(x));range=[range;val;-b.selectedSamples(:,end)];
    end
    lim=[min(range) max(range)];
    labels=["Mean","Generation best"];
    for c=1:2
        ax=nexttile;b=p.components{c};X=b.selectedSamples;
        contourf(x,y,V{c},linspace(lim(1),lim(2),28),'LineColor','none');hold on
        scatter(X(:,3),X(:,4),28,-X(:,5),'filled','MarkerEdgeColor','k');
        theta=linspace(0,2*pi,400);
        plot(ctr(c,1)+r(c)*cos(theta),ctr(c,2)+r(c)*sin(theta),'k--');
        plot(ctr(c,1),ctr(c,2),'kx','LineWidth',2,'MarkerSize',12);
        plot(b.points(:,1),b.points(:,2),'rp','MarkerSize',15,'MarkerFaceColor','r');
        axis equal;axis([mid(1)+[-span span],mid(2)+[-span span]]);clim(lim);colorbar;
        title(labels(c)+" | SMD"+smd+" | t="+(idx+9));xlabel('x1');ylabel('x2');
    end
 end
 sgtitle('F = -UF    |    circles: training samples    x: center    red star: prediction')
 store(f,fullfile(dest,"regions_SMD"+smd))
end
tables=struct();
for k=["summary","wilcoxon_holm","geometry_problem","quality_problem","termination","convergence"]
 tables.(k)=readtable(fullfile(out,k+".csv"),'TextType','string');
end
save(fullfile(out,'center_summary.mat'),'tables');
end
function store(f,file)
exportgraphics(f,file+".png",'Resolution',130);savefig(f,file+".fig");close(f);
end
