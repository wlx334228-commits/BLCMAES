function plotWeights(out)
analysis=fullfile(out,'analysis');figs=fullfile(analysis,'figures');if ~isfolder(figs),mkdir(figs);end
curves=readtable(fullfile(analysis,'convergence.csv'),'TextType','string');
V=["A0","G1","G2","G3","G4"];colors=lines(5);
for budget=["UFE","LFE","TFE"]
    for metric=["upper_error","lower_error"]
        f=canvas();
        for s=1:8
            nexttile;hold on
            for k=1:5
                x=curves(curves.SMD==s & curves.variant==V(k) & curves.budget==budget & curves.n_observed>=10,:);
                plot(x.checkpoint,x.(metric),'Color',colors(k,:),'DisplayName',V(k),'LineWidth',1.3);
            end
            set(gca,'YScale','log');title("SMD"+s);xlabel(budget);grid on
            if s==1,legend('Location','best','FontSize',7);end
        end
        sgtitle(strrep(metric,'_',' ')+" | median at observed budgets (at least 10 runs)");
        exportgraphics(f,fullfile(figs,metric+"_by_"+budget+".png"),'Resolution',130);close(f)
    end
end
for metric=["means","sigma_before","upper_diversity"]
    f=canvas();
    for s=1:8
        g=readtable(fullfile(out,sprintf('generations_SMD%d.csv',s)),'TextType','string');
        nexttile;hold on
        for k=1:5
            x=g(g.variant==V(k),:);
            if metric=="means"
                x=x(x.run_no==1,:);plot(x.ux_before,x.uy_before,'Color',colors(k,:),'LineWidth',1,'DisplayName',V(k));
                scatter(x.ux_before(end),x.uy_before(end),25,colors(k,:),'filled','HandleVisibility','off');
            else
                [group,t]=findgroups(x.generation);med=splitapply(@median,x.(metric),group);
                keep=splitapply(@numel,x.generation,group)>=10;
                plot(t(keep),med(keep),'Color',colors(k,:),'LineWidth',1.4,'DisplayName',V(k));
            end
        end
        if metric=="means",axis equal;xlabel('Upper mean x_1');ylabel('Upper mean x_2');
        else,set(gca,'YScale','log');xlabel('Generation');end
        grid on;title("SMD"+s);if s==1,legend('Location','best','FontSize',7);end
    end
    if metric=="means",sgtitle('Upper mean trajectory | matched run 1 | dot: last sampling mean');
    else,sgtitle(strrep(metric,'_',' ')+" | median of at least 10 observed runs");end
    exportgraphics(f,fullfile(figs,metric+".png"),'Resolution',130);close(f)
end
end
function f=canvas()
f=figure('Visible','off','Position',[0 0 1200 650]);tiledlayout(2,4,'TileSpacing','compact');
end
