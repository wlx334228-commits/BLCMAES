function plotMultiPoint(out)
C=readtable(fullfile(out,'convergence.csv'),'TextType','string');
names=["A0","A1","C1","C2","D1","D2","D3","D4"];
palette=[.48 .48 .48;.05 .05 .05;.10 .55 .65;.43 .68 .17;.72 .53 .18;.58 .40 .68;.07 .28 .74;.80 .16 .14];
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
D=readtable(fullfile(out,'injection_distribution_problem.csv'),'TextType','string');D=D(D.stage=="all",:);
P=readtable(fullfile(out,'point_quality_overall.csv'),'TextType','string');P=P(P.stage=="all",:);
K=readtable(fullfile(out,'return_by_count_overall.csv'),'TextType','string');K=K(K.stage=="all"&K.injected>=2,:);
f=figure('Visible','off','Position',[20 20 1280 390]);tiledlayout(1,3,'Padding','compact');
nexttile;bar(D.SMD,D{:,["k1","k2","k3","k4","k5","k6"]},'stacked');ylim([0 1]);xlabel('SMD');ylabel('Fraction of eligible generations');
legend('1','2','3','4','5','6','Location','southoutside','NumColumns',6);title('Actual injections');
nexttile;bar(categorical(P.point),[P.parent,P.generation_best]);ylim([0 1]);title('Evaluated model points');legend('Selected parent','Generation best','Location','southoutside');
nexttile;plot(K.injected,[K.pred_parent_weight,K.gain_0_positive,K.gain_5_positive],'-o','LineWidth',1.7);grid on;ylim([0 1]);xlabel('Actual injections');title('Observed weight and progress');legend('Predicted-parent weight','Improved this generation','Improved within next 5','Location','southoutside');
store(f,fullfile(dest,'injection_quality'));
files=["summary","runs","wilcoxon_holm","injection_distribution_problem","point_quality_problem","extra_vs_first_problem","cross_model_problem","model_funnel_problem","return_by_count_problem","convergence","termination"];
tables=struct();for key=files,tables.(key)=readtable(fullfile(out,key+".csv"),'TextType','string');end
save(fullfile(out,'D4_comparison.mat'),'tables');
end
function store(f,file)
exportgraphics(f,file+".png",'Resolution',140);savefig(f,file+".fig");close(f);
end
