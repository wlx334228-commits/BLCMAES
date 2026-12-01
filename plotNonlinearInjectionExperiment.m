function plotNonlinearInjectionExperiment(r,out)
dir=fullfile(out,'figures'); if ~isfolder(dir), mkdir(dir); end
variants=r.configuration.variants; colors=lines(numel(variants)); pbs=r.configuration.problems;
labels={'Upper error','Lower error','UFE','LFE','Runtime (s)'};
metrics=["upper_error","lower_error","UFE","LFE","runtime_seconds"];
for m=1:numel(metrics)
    f=figure('Visible','off','Position',[20 20 1280 650]);
    tiles=tiledlayout(f,2,ceil(numel(pbs)/2),'TileSpacing','compact'); ylabel(tiles,labels{m});
    for smd=pbs
        ax=nexttile(tiles); hold(ax,'on');
        for v=1:numel(variants)
            x=r.runs.(metrics(m))(r.runs.SMD==smd & r.runs.variant==variants(v));
            q=prctile(x,[25 50 75]);
            errorbar(ax,v,q(2),q(2)-q(1),q(3)-q(2),'o','Color',colors(v,:), ...
                'MarkerFaceColor',colors(v,:),'LineWidth',1.4);
        end
        if m<=2, ax.YScale='log'; end
        xticks(ax,1:6); xticklabels(ax,variants); xlim(ax,[.5 6.5]); grid(ax,'on'); title(ax,sprintf('SMD%d',smd));
    end
    title(tiles,labels{m}+" — median and interquartile range"); store(f,dir,metrics(m));
end
G=r.generations;
for budget=["UFE","LFE"]
    f=figure('Visible','off','Position',[20 20 1350 720]); tiles=tiledlayout(f,2,ceil(numel(pbs)/2),'TileSpacing','compact');
    for smd=pbs
        ax=nexttile(tiles); hold(ax,'on'); subset=G(G.SMD==smd,:);
        initial=splitapply(@min,subset.(budget),findgroups(subset.variant,subset.run_no));
        gridX=linspace(max(initial),max(subset.(budget)),160);
        for v=1:numel(variants)
            g=subset(subset.variant==variants(v),:);
            vals=NaN(r.configuration.numberOfRuns,numel(gridX));
            for j=1:r.configuration.numberOfRuns
                z=g(g.run_no==j,:); x=z.(budget); y=z.upper_error;
                % Last available incumbent at each budget; retain the actual
                % terminal incumbent after early stopping (no new evaluations).
                if numel(x)==1, vals(j,:)=y; else
                    vals(j,:)=interp1(x,y,min(gridX,x(end)),'previous');
                end
            end
            semilogy(ax,gridX,max(realmin,median(vals,1)),'Color',colors(v,:),'LineWidth',1.4);
        end
        ax.YScale='log'; grid(ax,'on'); title(ax,sprintf('SMD%d',smd));
    end
    l=legend(ax,variants,'Orientation','horizontal'); l.Layout.Tile='south';
    title(tiles,"Incumbent upper error — median across runs"); xlabel(tiles,budget); ylabel(tiles,'Absolute upper error');
    store(f,dir,"convergence_"+budget);
end
end
function store(f,dir,name)
savefig(f,fullfile(dir,name+".fig")); exportgraphics(f,fullfile(dir,name+".png"),'Resolution',145); close(f);
end
