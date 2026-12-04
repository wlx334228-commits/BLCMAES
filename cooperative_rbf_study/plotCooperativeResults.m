function plotCooperativeResults(out)
C=readtable(fullfile(out,'convergence.csv'),'TextType','string');
names=["A0","A1","C1","C2","D1","D2","D3"];palette=lines(7);dest=fullfile(out,'figures');if ~isfolder(dest),mkdir(dest);end
for b=["UFE","LFE"]
 for metric=["upper_error","lower_error"]
    f=figure('Visible','off','Position',[20 20 1320 680]);tiledlayout(2,4,'TileSpacing','compact');
    for i=1:8
        ax=nexttile;hold on
        for k=1:numel(names)
            rows=C.SMD==i & C.variant==names(k) & C.budget==b & C.runs_observed>=10;
            plot(ax,C.checkpoint(rows),C.(metric)(rows),'LineWidth',1.4,'Color',palette(k,:),'DisplayName',names(k));
        end
        title("SMD"+i);xlabel(b);grid on;set(ax,'YScale','log');if i==1,legend('FontSize',7);end
    end
    sgtitle(strrep(metric,'_',' ')+" | median among observed runs (at least 10)");
    file=fullfile(dest,b+"_"+metric);exportgraphics(f,file+".png",'Resolution',145);savefig(f,file+".fig");close(f)
 end
end
cmp=readtable(fullfile(out,'complementarity_problem.csv'));
f=figure('Visible','off','Position',[30 30 1080 440]);tiledlayout(1,2);
nexttile;bar(cmp.SMD,cmp{:,["parent_10_conditional","parent_01_conditional","parent_11_conditional","parent_00_conditional"]},'stacked');
legend('Only C1','Only C2','Both','Neither','Location','southoutside','NumColumns',2);
ylabel('Fraction of dual-injection generations with an update');xlabel('SMD');ylim([0 1]);
nexttile;bar(cmp.SMD,cmp{:,["wins_C1_conditional","wins_C2_conditional","wins_tie_conditional"]},'stacked');
legend('C1 higher UF','C2 higher UF','Tie','Location','southoutside','NumColumns',2);
ylabel('Fraction of dual-injection generations');xlabel('SMD');ylim([0 1]);
exportgraphics(f,fullfile(dest,'actual_complementarity.png'),'Resolution',145);savefig(f,fullfile(dest,'actual_complementarity.fig'));close(f)
files=["runs","summary","termination","wilcoxon_holm","convergence","complementarity_run","complementarity_problem","source_denominators","point_quality_run","model_cost_problem","prediction_points"];
summary=struct();for name=files,summary.(name)=readtable(fullfile(out,name+".csv"),'TextType','string');end
save(fullfile(out,'cooperative_rbf_summary.mat'),'summary');
end
