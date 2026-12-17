function cfg = experiment_config()
% Fixed 20-run configuration for the manuscript experiments.
    root = fileparts(mfilename('fullpath'));
    cfg.RootDir = root;
    cfg.Networks = [
        struct('Name','Net3', 'DataFile',fullfile(root,'data','Net3_data_set.mat'), ...
            'InpFile',fullfile(root,'networks','Net3.inp'), 'KList',[5 10 15], 'TargetTime',13);
        struct('Name','Hanoi_temp', 'DataFile',fullfile(root,'data','Hanoi_temp_data_set.mat'), ...
            'InpFile',fullfile(root,'networks','Hanoi_temp.inp'), 'KList',[3 5 8], 'TargetTime',13);
        struct('Name','CY_DMA', 'DataFile',fullfile(root,'data','CY_DMA_data_set.mat'), ...
            'InpFile',fullfile(root,'networks','CY_DMA.inp'), 'KList',[5 10 15], 'TargetTime',25)
    ];
    cfg.Algorithms = {
        'BAOO',@my_BAOO; 'BAOO_S',@BAOO_S; 'BAOO_T1',@BAOO_T1;
        'BDE_S',@BDE_S; 'BDE_T1',@BDE_T1;
        'BPSO_S',@BPSO_S; 'BPSO_T1',@BPSO_T1;
        'BGWO_S',@BGWO_S; 'BGWO_T1',@BGWO2a_T1;
        'GA',@GA; 'BGSK',@BGSK
    };
    cfg.AlgorithmOrder = cfg.Algorithms(:,1)';
    cfg.SAlgorithms = {'BAOO_S';'BDE_S';'BPSO_S';'BGWO_S'};
    cfg.TAlgorithms = {'BAOO_T1';'BDE_T1';'BPSO_T1';'BGWO_T1'};
    cfg.PairFamilies = {
        'BAOO','BAOO_S','BAOO_T1';
        'BDE','BDE_S','BDE_T1';
        'BPSO','BPSO_S','BPSO_T1';
        'BGWO','BGWO_S','BGWO_T1'
    };
    cfg.SeedBase = 2026079;
    cfg.NumSeeds = 20;
    cfg.Seeds = cfg.SeedBase + (0:cfg.NumSeeds-1)';
    cfg.N = 30;
    cfg.MaxIter = 30;
    cfg.Lambda = [1 1];
    cfg.W = 0.5;
    cfg.Tau = 0.001;
    cfg.Bins = 5;
    cfg.CoverageThresholds = [0.01 0.015 0.02 0.05];
end
