function stable_figure(folder)
% Use the same plotScatterBar implementation as the manuscript.
project = fileparts(fileparts(fileparts(mfilename('fullpath'))));
addpath(fullfile(project,'..','NeuroDAP','Methods'));
rng(666367);
data = readtable(fullfile(folder,'A_stable_cells.csv'),TextType="string");
groups = ["stable","random"];
colors = [198 156 109; 105 114 132]/255;
names = ["Stable","Random"];
fig = figure(Visible='off',Position=[50 50 1300 390],Color='white');
cleanup = onCleanup(@()close(fig));
tiledlayout(fig,1,3,'Padding','compact','TileSpacing','compact');
edges = linspace(-1,1,14);
for panel=1:3
    nexttile; hold on
    for j=1:2
        g = data(data.group==groups(j),:);
        col = colors(j,:);
        label = sprintf('%s  (%d cells)',names(j),height(g));
        if panel==1
            histogram(g.SI,edges,'Normalization','probability','EdgeColor','none',...
                'FaceColor',col,'FaceAlpha',0.65,'DisplayName',label);
        elseif panel==2
            n = height(g);
            stairs([-1;sort(g.SI);1],[0;(1:n)'/n;1],Color=col,LineWidth=2,DisplayName=label);
        else
            plotScatterBar(j,g.total,color=col,dotSize=32,LineWidth=1.6);
        end
    end
    if panel==1
        title('Cell SI distribution'); ylabel('Fraction of cells');
        legend('Location','northwest','Box','off'); ylim([0,0.30]);
    elseif panel==2
        title('Cumulative distribution'); ylabel('Fraction at or below SI');
        legend('Location','southeast','Box','off'); ylim([0 1]);
    else
        title('Summed current magnitude'); ylabel('|EPSC| + |IPSC| (pA)');
        xticks([1,2]); xticklabels(names); xlim([0.4 2.6]);
    end
    if panel<3
        xlabel('Whole-cell SI'); xlim([-1 1]);
    end
    set(gca,'Box','off','TickDir','out','FontSize',12,'LineWidth',1)
end
exportgraphics(fig,fullfile(folder,'A_stable.png'),'Resolution',155);
end
