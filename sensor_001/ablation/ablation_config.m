function cfg = ablation_config(networkName)
% Two-budget, paired 20-seed ablation using the paper's network settings.
    if nargin < 1 || isempty(networkName)
        networkName = 'Net3';
    end
    here = fileparts(mfilename('fullpath'));
    base = fileparts(here);
    addpath(base);
    paper = experiment_config();
    match = find(strcmp({paper.Networks.Name},networkName),1);
    assert(~isempty(match),'Unknown network: %s',networkName);
    net = paper.Networks(match);
    budgets = [5 15];
    if strcmp(networkName,'Hanoi_temp'); budgets = [3 8]; end
    assert(all(ismember(budgets,net.KList)), ...
        'The selected budgets are absent from the paper configuration');
    cfg = struct();
    cfg.DataFile = net.DataFile;
    cfg.Budgets = budgets;
    cfg.TargetTime = net.TargetTime;
    cfg.Seeds = paper.Seeds;
    cfg.N = paper.N;
    cfg.MaxIter = paper.MaxIter;
    cfg.Lambda = paper.Lambda;
    cfg.W = paper.W;
    cfg.Tau = paper.Tau;
    cfg.Bins = paper.Bins;
    cfg.Variants = {
        'BAOO_Full',@my_BAOO;
        'BAOO_wo_Flip',@BAOO_wo_Flip;
        'BAOO_wo_Roll',@BAOO_wo_Roll;
        'BAOO_wo_Eject',@BAOO_wo_Eject;
        'BAOO_wo_Greedy',@BAOO_wo_Greedy
    };
    % Keep the original Net3 config structure compatible with saved runs.
    if ~strcmp(networkName,'Net3')
        cfg.NetworkName = networkName;
    end
end
