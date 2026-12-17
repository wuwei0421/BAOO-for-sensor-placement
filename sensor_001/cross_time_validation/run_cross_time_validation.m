function outRoot = run_cross_time_validation(cfg,outRoot)
% Keep the 20 saved BAOO layouts fixed; evaluate at three hydraulic snapshots.
    here = fileparts(mfilename('fullpath'));
    base = fileparts(here);
    oldPath = path;
    cleanupPath = onCleanup(@() path(oldPath)); %#ok<NASGU>
    addpath(base,here,fullfile(base,'fitness'),fullfile(base,'utils'));
    if nargin < 1 || isempty(cfg); cfg = cross_time_config(); end
    if nargin < 2 || isempty(outRoot)
        outRoot = fullfile(here,'result','cross_time_20seeds');
    end
    assert(exist(cfg.SourceDir,'dir')==7,'Missing paper 20-seed results');
    if ~exist(outRoot,'dir'); mkdir(outRoot); end
    assert(exist(fullfile(outRoot,'per_seed.csv'),'file')~=2, ...
        'Output already contains per_seed.csv; select a new output directory');
    save(fullfile(outRoot,'config.mat'),'cfg');

    runRows = cell(0,14);
    levelRows = cell(0,12);
    for ni = 1:numel(cfg.Networks)
        net = cfg.Networks(ni);
        D = load(net.DataFile,'S','R','sensorNodeIDs');
        S = D.S; R = D.R;
        nLeak = size(S,1); dim = numel(D.sensorNodeIDs);
        assert(size(S,2)==dim && size(R,1)==nLeak && size(R,2)==dim, ...
            'Dataset dimensions do not match for %s',net.Name);
        assert(all(net.ValidationTimes<=size(S,3)) && ...
            any(net.ValidationTimes==net.TargetTime), ...
            'Invalid validation times for %s',net.Name);
        Adj = build_adjacency(net.InpFile,D.sensorNodeIDs);
        Dhop = distances(graph(Adj));
        preByTime = cell(1,numel(net.ValidationTimes));
        for ti = 1:numel(net.ValidationTimes)
            preByTime{ti} = entropy_precompute(S,R,net.ValidationTimes(ti), ...
                struct('bins',cfg.Bins,'tau',cfg.Tau));
        end
        for ki = 1:numel(net.KList)
            K = net.KList(ki);
            source = fullfile(cfg.SourceDir, ...
                sprintf('%s__K%d__BAOO.mat',net.Name,K));
            loaded = load(source,'res');
            res = loaded.res;
            assert(strcmp(res.dataset,net.Name) && res.K==K && ...
                isequal(res.seeds(:),cfg.Seeds(:)) && ...
                numel(res.bestBin)==numel(cfg.Seeds), ...
                'Saved BAOO result does not match the protocol: %s',source);
            for ri = 1:numel(cfg.Seeds)
                x = res.bestBin{ri}(:)';
                assert(numel(x)==dim && all(x==0 | x==1) && sum(x)==K, ...
                    'Invalid saved layout: %s seed %d',source,cfg.Seeds(ri));
                for ti = 1:numel(net.ValidationTimes)
                    t = net.ValidationTimes(ti);
                    pre = preByTime{ti};
                    Hloc = localization_entropy(x,pre);
                    Red = redundancy(x,pre);
                    F = fitness_entropy_abs(x,pre,K,cfg.Lambda,cfg.W);
                    if t==net.TargetTime
                        assert(abs(F-res.fitness(ri))<1e-10, ...
                            'Target-time objective mismatch: %s seed %d', ...
                            source,cfg.Seeds(ri));
                    end
                    [coverage,exact,hop1,hop2,hop3] = ...
                        evaluate_at_time(x,S,R,t,net.DetectionThreshold, ...
                        net.PressureToM,Dhop);
                    isTarget = (t==net.TargetTime);
                    runRows(end+1,:) = {net.Name,K,cfg.Seeds(ri),t, ...
                        net.ClockTimes{ti},isTarget,K,F,Hloc,Red, ...
                        mean(coverage),mean(exact),mean(hop1),mean(hop2)}; %#ok<AGROW>
                    for lv = 1:numel(coverage)
                        levelRows(end+1,:) = {net.Name,K,cfg.Seeds(ri),t, ...
                            net.ClockTimes{ti},isTarget,lv,coverage(lv), ...
                            exact(lv),hop1(lv),hop2(lv),hop3(lv)}; %#ok<AGROW>
                    end
                end
            end
            fprintf('%s K=%d: evaluated %d fixed layouts at %d times\n', ...
                net.Name,K,numel(cfg.Seeds),numel(net.ValidationTimes));
        end
    end
    runTable = cell2table(runRows,'VariableNames', ...
        {'Network','K','Seed','TimeIndex','ClockTime','IsTarget','n', ...
        'F','Hloc','Red','Detection','Exact','Hop1','Hop2'});
    levelTable = cell2table(levelRows,'VariableNames', ...
        {'Network','K','Seed','TimeIndex','ClockTime','IsTarget', ...
        'LeakLevel','Detection','Exact','Hop1','Hop2','Hop3'});
    writetable(runTable,fullfile(outRoot,'per_seed.csv'));
    writetable(levelTable,fullfile(outRoot,'per_level.csv'));
    fprintf('Cross-time results saved to %s\n',outRoot);
end

function [coverage,exact,hop1,hop2,hop3] = ...
        evaluate_at_time(x,S,R,t,epsilon,pressureToM,Dhop)
% Same threshold and cosine/topology rules as make_s_t_report.m.
    selected = find(x==1);
    nLeak = size(S,1);
    nLevel = size(R,4);
    Rt = reshape(R(:,selected,t,:),nLeak,numel(selected),nLevel);
    maxima = reshape(max(Rt,[],2),nLeak,nLevel);
    coverage = mean(maxima*pressureToM>=epsilon,1);
    Sf = reshape(S(:,selected,t),nLeak,[]);
    Sn = vecnorm(Sf,2,2)';
    exact = zeros(1,nLevel); hop1=exact; hop2=exact; hop3=exact;
    for lv = 1:nLevel
        Rf = reshape(R(:,selected,t,lv),nLeak,[]);
        Rn = vecnorm(Rf,2,2);
        cosine = (Rf*Sf')./(Rn*Sn+1e-12);
        [~,pred] = max(cosine,[],2);
        distance = Dhop(sub2ind([nLeak nLeak],(1:nLeak)',pred));
        exact(lv) = mean(distance<=0);
        hop1(lv) = mean(distance<=1);
        hop2(lv) = mean(distance<=2);
        hop3(lv) = mean(distance<=3);
    end
end
