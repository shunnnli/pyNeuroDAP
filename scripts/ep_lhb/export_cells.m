root = fullfile(pwd,'Results','ep_lhb');
addpath(fullfile(pwd,'..','NeuroDAP','Methods'))
load(fullfile(root,'cache','combined_cells_20250722.mat'),'combined_cells')
disp(combined_cells.Properties.VariableNames)
E=getCellStats(combined_cells,'exci',type='min',average=true);
I=getCellStats(combined_cells,'inhi',type='max',average=true);
cells=combined_cells(:,{'Animal','Task','Cell','Analyze'});
cells.E=abs(vertcat(E.response));
cells.I=abs(vertcat(I.response));
writetable(cells, fullfile(root,'whole.csv'))
