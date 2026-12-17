function outRoot = main(cfg,outRoot)
% Run all 11 algorithms for the configured seeds.
    root = fileparts(mfilename('fullpath'));
    oldPath = path;
    pathCleanup = onCleanup(@() path(oldPath)); %#ok<NASGU>
    addpath(fullfile(root,'algs'), fullfile(root,'fitness'), fullfile(root,'utils'));
    if nargin < 1 || isempty(cfg)
        cfg = experiment_config();
    end
    assert(numel(cfg.Seeds) == cfg.NumSeeds, 'Seed count mismatch');
    assert(~isempty(which('signrank')), ...
        'Statistics and Machine Learning Toolbox (signrank) is required');
    for ni = 1:numel(cfg.Networks)
        assert(exist(cfg.Networks(ni).DataFile,'file') == 2, ...
            'Missing dataset: %s',cfg.Networks(ni).DataFile);
        assert(exist(cfg.Networks(ni).InpFile,'file') == 2, ...
            'Missing network: %s',cfg.Networks(ni).InpFile);
    end
    for ai = 1:size(cfg.Algorithms,1)
        assert(~isempty(which(func2str(cfg.Algorithms{ai,2}))), ...
            'Missing algorithm: %s',cfg.Algorithms{ai,1});
    end
    if nargin < 2 || isempty(outRoot)
        outRoot = fullfile(root,'result', ...
            ['run_' char(datetime('now','Format','yyyyMMdd_HHmmss'))]);
    end
    if exist(outRoot,'dir')
        saved = load(fullfile(outRoot,'config.mat'),'cfg');
        assert(isequaln(saved.cfg,cfg), 'Existing run has a different configuration');
    else
        mkdir(fullfile(outRoot,'merged','mat'));
        mkdir(fullfile(outRoot,'comparison'));
        mkdir(fullfile(outRoot,'figures'));
        save(fullfile(outRoot,'config.mat'),'cfg');
    end
    diary(fullfile(outRoot,'run_log.txt'));
    diaryCleanup = onCleanup(@() diary('off')); %#ok<NASGU>
    for ni = 1:numel(cfg.Networks)
        net = cfg.Networks(ni);
        D = load(net.DataFile);
        S = D.S; R = D.R;
        assert(net.TargetTime <= size(S,3), 'Target time exceeds dataset');
        Dim = numel(D.sensorNodeIDs);
        if isfield(D,'Adj')
            Adj = D.Adj;
        else
            Adj = build_adjacency(net.InpFile,D.sensorNodeIDs);
        end
        pre = entropy_precompute(S,R,net.TargetTime, ...
            struct('bins',cfg.Bins,'tau',cfg.Tau));
        for ki = 1:numel(net.KList)
            K = net.KList(ki);
            fh = @(X) batch_objective(X,pre,K,cfg.Lambda,cfg.W);
            for ai = 1:size(cfg.Algorithms,1)
                name = cfg.Algorithms{ai,1};
                alg = cfg.Algorithms{ai,2};
                file = fullfile(outRoot,'merged','mat', ...
                    sprintf('%s__K%d__%s.mat',net.Name,K,name));
                if exist(file,'file')
                    loaded = load(file,'res');
                    assert(isequal(loaded.res.seeds(:),cfg.Seeds(:)), ...
                        'Existing result has different seeds: %s',file);
                    fprintf('Skipping completed %s K=%d %s\n',net.Name,K,name);
                    continue;
                end
                F = zeros(cfg.NumSeeds,1); HL=F; RD=F; NS=F; AC=F; runtime=F;
                bins = cell(cfg.NumSeeds,1);
                curves = zeros(cfg.NumSeeds,cfg.MaxIter);
                for r = 1:cfg.NumSeeds
                    rng(cfg.Seeds(r),'twister');
                    timer = tic;
                    best = zeros(1,Dim);
                    curve = zeros(1,cfg.MaxIter);
                    evalc('[best, F(r), curve] = alg(cfg.N,Dim,cfg.MaxIter,fh);');
                    runtime(r) = toc(timer);
                    best = best(:)';
                    assert(numel(best)==Dim && all(best==0 | best==1), ...
                        'Invalid layout from %s',name);
                    assert(numel(curve)==cfg.MaxIter, 'Invalid curve from %s',name);
                    HL(r) = localization_entropy(best,pre);
                    RD(r) = redundancy(best,pre);
                    NS(r) = sum(best);
                    [~,st] = fitness_topo(best,K,S,R,net.TargetTime,1,Adj,true);
                    AC(r) = st.acc;
                    bins{r} = best;
                    curves(r,:) = curve(:)';
                end
                res = struct('dataset',net.Name,'K',K,'algName',name, ...
                    'fitness',F,'Hloc',HL,'Red',RD,'nSel',NS, ...
                    'accuracy',AC,'bestBin',{bins},'curves',curves, ...
                    'time',runtime,'seeds',cfg.Seeds);
                save(file,'res');
                fprintf('%s K=%d %s: mean F=%.6f, mean n=%.2f\n', ...
                    net.Name,K,name,mean(F),mean(NS));
            end
        end
    end
    analyze_results(cfg,outRoot);
    fprintf('Completed: %s\n',outRoot);
end

function F = batch_objective(X,pre,K,lambda,w)
    if isrow(X)
        F = fitness_entropy_abs(X,pre,K,lambda,w);
    else
        F = arrayfun(@(i) fitness_entropy_abs(X(i,:),pre,K,lambda,w), ...
            (1:size(X,1))');
    end
end
