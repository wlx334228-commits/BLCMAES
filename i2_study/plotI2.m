function plotI2()
root=fullfile(fileparts(fileparts(mfilename('fullpath'))),'results_i2');
c=readtable(fullfile(root,'curve_medians.csv'),'TextType','string');
for axisName=["UFE","LFE","TFE"]
    f=figure('Visible','off','Position',[100 100 1580 1040]);
    tiledlayout(4,4,'TileSpacing','compact','Padding','compact');
    for s=1:8
        for metric=["upper_error","lower_error"]
            ax=nexttile;hold(ax,'on');grid(ax,'on');
            for tag=["A0","A1","I2"]
                x=c(c.SMD==s & c.budget==axisName & c.variant==tag & c.observed==20,:);
                plot(ax,x.checkpoint,max(x.(metric),1e-16),'LineWidth',1.6,'DisplayName',tag);
            end
            if metric=="upper_error",label="上层误差";else,label="下层误差";end
            title(ax,"SMD"+s+" · "+label);xlabel(ax,axisName);set(ax,'YScale','log');
            if s==1 && metric=="upper_error",legend(ax,'Location','best');end
        end
    end
    sgtitle("20 个种子均有实测记录的预算区间 · 误差中位数");
    exportgraphics(f,fullfile(root,"curve_"+axisName+".png"),'Resolution',135);close(f);
end
for seed=[1 41 108 148]
    s=ceil(seed/20);r=seed-20*(s-1);
    a=load(fullfile(root,sprintf('SMD%d_I2_run%02d.mat',s,r)));
    g=a.ins.predictionInjectionLog;h=g(end).next_prediction_model.finalTree;
    split=find(arrayfun(@(e)~isempty(e.next_prediction_model.splits),g));
    valid=find([g.next_prediction_valid]);valid=valid(valid<numel(g));
    ts=unique([10;split(:);valid(:);(10:numel(g)-1)'],'stable');
    chosen=unique([10;split(:);valid(end)],'stable');
    if numel(chosen)<3
        chosen=unique([chosen;round(numel(g)/2);ts],'stable');
    end
    chosen=sort(chosen(1:min(3,end)));
    f=figure('Visible','off','Position',[60 100 1490 890]);
    tiledlayout(2,3,'TileSpacing','compact','Padding','compact');
    for row=1:2
        for t=chosen'
            ax=nexttile;hold(ax,'on');m=g(t).next_prediction_model;
            use=h.generation<=t;good=use & logical(h.label);
            scatter(ax,h.X(use,1),h.X(use,2),14,[.55 .64 .72],'filled','DisplayName','历史样本');
            scatter(ax,h.X(good,1),h.X(good,2),24,[.02 .44 .41],'filled','DisplayName','当代前两名');
            for b=m.nodes
                if b.axis==0,continue;end
                if b.axis==1,x=[b.cut b.cut];y=[b.lb(2),b.ub(2)];
                else,y=[b.cut b.cut];x=[b.lb(1),b.ub(1)];end
                plot(ax,x,y,'Color',[.1 .19 .38],'LineWidth',1.4,'HandleVisibility','off');
            end
            plot(ax,m.center(1),m.center(2),'k+','MarkerSize',10,'DisplayName','采样均值');
            plot(ax,m.points(:,1),m.points(:,2),'p','MarkerFaceColor',[1 .54 .1], ...
                'MarkerEdgeColor',[.6 .2 0],'MarkerSize',14,'DisplayName','下一代注入点');
            lo=a.BI.u_lb;hi=a.BI.u_ub;
            if row==2
                recent=h.X(use & h.generation>t-5,:);
                span=max([abs(recent-m.center);abs(m.points-m.center)],[],'all');
                span=max(1.2*span,1e-10);
                lo=max(lo,m.center-span);hi=min(hi,m.center+span);
            end
            xlim(ax,[lo(1) hi(1)]);ylim(ax,[lo(2) hi(2)]);grid(ax,'on');
            xlabel(ax,'x_1');ylabel(ax,'x_2');
            title(ax,sprintf('第 %d 代 · %d 叶 · %d 个预测点',t,nnz([m.nodes.axis]==0),size(m.points,1)));
            if row==1 && t==chosen(1),legend(ax,'Location','best','FontSize',8);end
        end
    end
    sgtitle(sprintf('SMD%d · 种子 %d ｜ 上排为原始空间，下排放大近五代搜索区域',s,seed));
    exportgraphics(f,fullfile(root,sprintf('tree_SMD%d_seed%d.png',s,seed)),'Resolution',135);close(f);
end
end
