function cfg = cross_time_config(sourceDir)
% Evaluate existing BAOO layouts at 06:00, 12:00, and 18:00.
    here = fileparts(mfilename('fullpath'));
    base = fileparts(here);
    addpath(base);
    paper = experiment_config();
    cfg = struct();
    if nargin < 1 || isempty(sourceDir)
        sourceDir = fullfile(base,'result','mat');
        if exist(fullfile(sourceDir,'Net3__K5__BAOO.mat'),'file')~=2
            runs = dir(fullfile(base,'result','run_*','merged','mat', ...
                'Net3__K5__BAOO.mat'));
            assert(~isempty(runs), ...
                'No BAOO results found. Run main.m first or pass sourceDir.');
            [~,order] = sort([runs.datenum],'descend');
            sourceDir = runs(order(1)).folder;
        end
    end
    cfg.SourceDir = sourceDir;
    cfg.Networks = paper.Networks;
    for i = 1:numel(cfg.Networks)
        switch cfg.Networks(i).Name
            case 'Net3'
                cfg.Networks(i).ValidationTimes = [7 13 19];
                cfg.Networks(i).DetectionThreshold = 0.007;
                cfg.Networks(i).PressureToM = 0.7032496;
            case 'Hanoi_temp'
                cfg.Networks(i).ValidationTimes = [13 25 37];
                cfg.Networks(i).DetectionThreshold = 0.010;
                cfg.Networks(i).PressureToM = 1.0;
            case 'CY_DMA'
                cfg.Networks(i).ValidationTimes = [13 25 37];
                cfg.Networks(i).DetectionThreshold = 0.050;
                cfg.Networks(i).PressureToM = 1.0;
        end
        cfg.Networks(i).ClockTimes = {'06:00','12:00','18:00'};
    end
    cfg.Seeds = paper.Seeds;
    cfg.Lambda = paper.Lambda;
    cfg.W = paper.W;
    cfg.Tau = paper.Tau;
    cfg.Bins = paper.Bins;
end
