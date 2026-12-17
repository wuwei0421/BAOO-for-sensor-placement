function outRoot = run_ablation(cfg,outRoot)
% Run one trial per variant, budget, and seed; resume completed combinations.
    here = fileparts(mfilename('fullpath'));
    base = fileparts(here);
    oldPath = path;
    cleanupPath = onCleanup(@() path(oldPath)); %#ok<NASGU>
    addpath(base,here,fullfile(base,'algs'),fullfile(base,'fitness'));
    if nargin < 1 || isempty(cfg); cfg = ablation_config(); end
    if isfield(cfg,'NetworkName')
        networkName = cfg.NetworkName;
    else
        networkName = 'Net3';
    end
    assert(any(strcmp(networkName,{'Net3','CY_DMA','Hanoi_temp'})), ...
        'Unsupported ablation network');
    assert(exist(cfg.DataFile,'file')==2,'Missing %s dataset',networkName);
    assert(numel(unique(cfg.Seeds))==numel(cfg.Seeds),'Seeds must be unique');
    if nargin < 2 || isempty(outRoot)
        outRoot = fullfile(here,'result', ...
            ['run_' char(datetime('now','Format','yyyyMMdd_HHmmss'))]);
    end
    if exist(outRoot,'dir')
        saved = load(fullfile(outRoot,'config.mat'),'cfg');
        savedVariants = saved.cfg.Variants;
        newVariants = cfg.Variants;
        sameAlgorithms = isequal(savedVariants(:,1),newVariants(:,1)) && ...
            all(cellfun(@(a,b) strcmp(func2str(a),func2str(b)), ...
            savedVariants(:,2),newVariants(:,2)));
        assert(isequaln(rmfield(saved.cfg,'Variants'),rmfield(cfg,'Variants')) && ...
            sameAlgorithms,'Existing run has a different configuration');
    else
        mkdir(fullfile(outRoot,'mat'));
        save(fullfile(outRoot,'config.mat'),'cfg');
    end
    diary(fullfile(outRoot,'run_log.txt'));
    cleanupDiary = onCleanup(@() diary('off')); %#ok<NASGU>
    D = load(cfg.DataFile);
    S = D.S; R = D.R;
    Dim = numel(D.sensorNodeIDs);
    expectedDim = 92;
    if strcmp(networkName,'CY_DMA'); expectedDim = 90; end
    if strcmp(networkName,'Hanoi_temp'); expectedDim = 31; end
    assert(Dim==expectedDim && size(S,1)==Dim && size(S,2)==Dim, ...
        'Unexpected junction count in %s data',networkName);
    assert(cfg.TargetTime <= size(S,3), ...
        'Target time exceeds dataset for %s',networkName);
    pre = entropy_precompute(S,R,cfg.TargetTime, ...
        struct('bins',cfg.Bins,'tau',cfg.Tau));
    for ki = 1:numel(cfg.Budgets)
        K = cfg.Budgets(ki);
        fh = @(X) fitness_entropy_abs(X,pre,K,cfg.Lambda,cfg.W);
        for vi = 1:size(cfg.Variants,1)
            name = cfg.Variants{vi,1};
            alg = cfg.Variants{vi,2};
            file = fullfile(outRoot,'mat',sprintf('%s__K%d__%s.mat',networkName,K,name));
            if exist(file,'file')
                old = load(file,'res');
                assert(isequal(old.res.seeds(:),cfg.Seeds(:)), ...
                    'Seed mismatch in saved result: %s',file);
                fprintf('Skipping completed %s K=%d\n',name,K);
                continue;
            end
            nr = numel(cfg.Seeds);
            fitness = zeros(nr,1); nSel=fitness; Hloc=fitness;
            Red=fitness; runtime=fitness;
            bestBin = cell(nr,1);
            curves = zeros(nr,cfg.MaxIter);
            for ri = 1:nr
                rng(cfg.Seeds(ri),'twister');
                best = zeros(1,Dim); curve = zeros(1,cfg.MaxIter);
                timer = tic;
                evalc('[best,fitness(ri),curve] = alg(cfg.N,Dim,cfg.MaxIter,fh);');
                runtime(ri) = toc(timer);
                best = best(:)';
                assert(numel(best)==Dim && all(best==0 | best==1), ...
                    'Invalid binary layout from %s',name);
                assert(numel(curve)==cfg.MaxIter && isfinite(fitness(ri)), ...
                    'Invalid result from %s',name);
                nSel(ri) = sum(best);
                Hloc(ri) = localization_entropy(best,pre);
                Red(ri) = redundancy(best,pre);
                bestBin{ri} = best;
                curves(ri,:) = curve(:)';
                fprintf('%s K=%d seed=%d F=%.6f n=%d\n', ...
                    name,K,cfg.Seeds(ri),fitness(ri),nSel(ri));
            end
            res = struct('dataset',networkName,'K',K,'algName',name, ...
                'seeds',cfg.Seeds,'fitness',fitness,'nSel',nSel, ...
                'Hloc',Hloc,'Red',Red,'bestBin',{bestBin}, ...
                'curves',curves,'time',runtime, ...
                'evaluationBudget',cfg.N*(cfg.MaxIter+1));
            save(file,'res');
        end
    end
    fprintf('Ablation results saved to %s\n',outRoot);
end
