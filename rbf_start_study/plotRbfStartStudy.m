function plotRbfStartStudy(out)
off=fullfile(out,'frozen'); on=fullfile(out,'full');
for dir={off,on}
    dest=fullfile(dir{1},'figures'); if ~isfolder(dest),mkdir(dest);end
end
frozen=readtable(fullfile(off,'search_overall.csv'),'TextType','string');
z=frozen(frozen.stage=="all",:); vars=z.variant;
f=figure('Visible','off','Position',[60 60 1100 640]); tiledlayout(f,2,2);
ax=nexttile; bars=[5*ones(3,1),z.pre_dedup,z.distinct,z.retained];
plot(ax,1:4,bars','-o','LineWidth',1.8); xticks(1:4);xticklabels({'Starts','Valid','Distinct','Retained'}); legend(vars);ylabel('Count per state');grid on
ax=nexttile; bar(ax,categorical(vars),[z.count0_rate,z.count1_rate,z.count2_rate,z.count3_rate],'stacked'); legend('0','1','2','3','Location','eastoutside');ylabel('Fraction of states')
ax=nexttile; bar(ax,categorical(vars),[z.duplicate_rate,z.duplicate_conv_rate,z.duplicate_unconverged_rate]);legend('All','Both stationary','Neither stationary');ylabel('Duplicate endpoint fraction')
q=readtable(fullfile(off,'termination_overall.csv'),'TextType','string');q=q(q.stage=="all",:);
ax=nexttile;bar(ax,categorical(q.variant),[q.stationary,q.evaluation_limit,q.iteration_limit,q.step_or_line_search_stalled],'stacked');
legend('Stationary','90 calls','30 updates','Stalled','Location','eastoutside');ylabel('Fraction of starts')
store(f,off,'funnel_and_termination');
rr=readtable(fullfile(off,'search_run.csv'),'TextType','string');rr=rr(rr.stage=="all",:);
f=figure('Visible','off','Position',[50 50 1080 530]); tiledlayout(1,2);
for col=["start_mean","retained"]
    ax=nexttile;hold on
    for j=1:3
        b=rr(rr.variant=="B"+j,:);boxchart(ax,b.SMD+(j-2)*.23,b.(col),'BoxWidth',.2,'DisplayName',"B"+j);
    end
    xlabel('SMD');ylabel(strrep(col,'_',' '));xticks(1:8);legend;grid on
end
store(f,off,'start_distance_distribution');
% The first seed's frozen state closest to the midpoint, chosen without using outcomes.
for smd=[1 7 8]
    a=load(fullfile(off,sprintf('SMD%d_run01.mat',smd)));
    [~,sel]=min(abs(cellfun(@(s)s.progress,a.states)-.5)); s=a.states{sel};
    [xx,yy]=meshgrid(linspace(-1,1,110)); Z=[xx(:),yy(:)];
    resp=nonlinearInjectionResponse(s.model,Z); physical=s.reference+s.scale*Z;
    resp(vecnorm(Z,2,2)>1 | any(physical<s.region.lower | physical>s.region.upper,2))=NaN;
    f=figure('Visible','off','Position',[40 40 1250 465]);tiles=tiledlayout(f,1,3);
    for j=1:3
        ax=nexttile; contourf(ax,xx,yy,reshape(resp,size(xx)),20,'LineStyle','none');hold on;colorbar;axis equal
        plot(s.pool(:,1),s.pool(:,2),'.','Color',[.65 .65 .65],'MarkerSize',3);
        plot(s.model.centres(:,1),s.model.centres(:,2),'k.','MarkerSize',8);
        m=s.("B"+j); colors=lines(5);
        for h=1:5
            path=m.starts(h).path;plot(path(:,1),path(:,2),'-','Color',colors(h,:),'LineWidth',1.6);
            plot(path(1,1),path(1,2),'o','Color',colors(h,:),'MarkerFaceColor','white');
            plot(path(end,1),path(end,2),'x','Color',colors(h,:),'LineWidth',2);
        end
        title("B"+j+"   retained "+numel(m.acceptedStarts));xlabel('z1');ylabel('z2')
    end
    title(tiles,sprintf('SMD%d, run 1, generation %d | starts (o), accepted paths, endpoints (x)',smd,s.generation));
    store(f,off,"paths_SMD"+smd)
end
q=readtable(fullfile(on,'prediction_quality_problem.csv'),'TextType','string');
f=figure('Visible','off','Position',[40 40 1120 800]);tiles=tiledlayout(3,2);
for j=1:3
    for col=["parent_rate","rank"]
        ax=nexttile; hold on
        for h=1:3
            v=q(q.variant=="B"+j & q.model_rank==h,:);plot(v.SMD,v.(col),'-o','DisplayName',"P"+h);
        end
        xticks(1:8);grid on;legend;title("B"+j+"   "+strrep(col,'_',' '));xlabel('SMD')
    end
end
title(tiles,'Injected candidates | parent selection and actual population rank');
store(f,on,'candidate_quality')
T=readtable(fullfile(on,'terminal_summary.csv'),'TextType','string');
names=["A0","A1","B1","B2","B3"];
for col=["upper_error","lower_error","UFE","LFE","runtime_seconds"]
    f=figure('Visible','off','Position',[50 50 900 480]);ax=axes(f);hold on
    for name=names
        b=T(T.variant==name,:);plot(ax,b.SMD,b.(col),'-o','LineWidth',1.5,'DisplayName',name);
    end
    if contains(col,'error'),ax.YScale='log';end
    legend;grid on;xticks(1:8);xlabel('SMD');ylabel("Median "+strrep(col,'_',' '));store(f,on,"terminal_"+col)
end
for metric=["UFE","LFE"]
    f=figure('Visible','off','Position',[50 50 1280 680]);tiles=tiledlayout(2,4);
    for smd=1:8
        G=readtable(fullfile(on,sprintf('generations_SMD%d.csv',smd)),'TextType','string');
        group=findgroups(G.variant,G.run_no);
        lo=max(splitapply(@min,G.(metric),group));hi=min(splitapply(@max,G.(metric),group));budget=linspace(lo,hi,80);
        ax=nexttile;hold on
        for name=names
            y=nan(20,numel(budget));
            for r=1:20
                b=G(G.variant==name & G.run_no==r,:);
                y(r,:)=interp1(b.(metric),b.upper_error,budget,'previous');
            end
            semilogy(ax,budget,max(realmin,median(y,1)),'DisplayName',name,'LineWidth',1.3);
        end
        ax.YScale='log';grid on;title("SMD"+smd)
    end
    l=legend(ax,'Orientation','horizontal');l.Layout.Tile='south';xlabel(tiles,metric);ylabel(tiles,'Median incumbent upper error');
    title(tiles,'Common observed budgets across five strategies and all 20 seeds');
    store(f,on,"convergence_"+metric)
end
end
function store(f,dir,name)
dest=fullfile(dir,'figures',name);
savefig(f,dest+".fig");exportgraphics(f,dest+".png",'Resolution',145);close(f)
end
