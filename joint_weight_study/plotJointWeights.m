function plotJointWeights(root,V,suffix)
if nargin<1,root='results_joint_weights';end
if nargin<2,V=["A0","G1","G2","D3","H1","H2"];end
if nargin<3,suffix="";end
colors=lines(numel(V));
for mode=["early","fixed"]
    src=fullfile(root,mode,'analysis');
    c=readtable(fullfile(src,'convergence.csv'),'TextType','string');
    for b=["UFE","LFE","TFE"]
        f=figure('Visible','off','Position',[100,80,1450,880]);
        tiledlayout(4,4,'TileSpacing','compact','Padding','compact');
        for s=1:8
            for metric=["upper_error","lower_error"]
                ax=nexttile;hold(ax,'on');
                for k=1:numel(V)
                    x=c(c.SMD==s & c.variant==V(k) & c.budget==b & c.observed==20,:);
                    plot(ax,x.checkpoint,max(x.(metric),1e-16),'Color',colors(k,:),'LineWidth',1.3,'DisplayName',V(k));
                end
                if metric=="upper_error",label="上层误差";else,label="下层误差";end
                title(ax,"SMD"+s+" · "+label);xlabel(ax,b);set(ax,'YScale','log');grid(ax,'on');
                if s==1 && metric=="upper_error",legend(ax,'Location','best','FontSize',7,'NumColumns',2);end
            end
        end
        if mode=="early",name="原早停";else,name="固定预算";end
        sgtitle(name+" · 20 个种子均有记录的预算区间｜终值误差中位数，显示下限 1e-16");
        exportgraphics(f,fullfile(src,"convergence_"+b+suffix+".png"),'Resolution',130);close(f);
    end
end
end
