function analyze_results(cfg,outRoot)
% Summarize a completed 20-run experiment and generate comparison figures.
    matDir = fullfile(outRoot,'merged','mat');
    cmpDir = fullfile(outRoot,'comparison');
    names = cfg.AlgorithmOrder(:);
    nAlg = numel(names);
    rankSum = zeros(nAlg,1);
    pairRows = {};
    rankRows = {};
    nSettings = 0;
    for ni = 1:numel(cfg.Networks)
        net = cfg.Networks(ni);
        for ki = 1:numel(net.KList)
            K = net.KList(ki);
            values = zeros(cfg.NumSeeds,nAlg);
            for ai = 1:nAlg
                file = fullfile(matDir,sprintf('%s__K%d__%s.mat',net.Name,K,names{ai}));
                loaded = load(file,'res');
                assert(isequal(loaded.res.seeds(:),cfg.Seeds(:)), ...
                    'Seed mismatch in %s',file);
                values(:,ai) = loaded.res.fitness(:);
            end
            ranks = rank_each_row(values);
            rankSum = rankSum + mean(ranks,1)';
            nSettings = nSettings + 1;
            for ai = 1:nAlg
                rankRows(end+1,:) = {net.Name,K,names{ai},mean(ranks(:,ai))}; %#ok<AGROW>
            end
            refIndex = find(strcmp(names,'BAOO'),1);
            others = setdiff(1:nAlg,refIndex,'stable');
            p = zeros(numel(others),1);
            for j = 1:numel(others)
                if all(abs(values(:,refIndex)-values(:,others(j))) <= 1e-12)
                    p(j) = 1;
                else
                    p(j) = signrank(values(:,refIndex),values(:,others(j)));
                end
            end
            adjusted = holm_adjust(p);
            for j = 1:numel(others)
                delta = mean(values(:,refIndex)-values(:,others(j)));
                if adjusted(j) < 0.05
                    if delta < 0; outcome = 'BAOO better';
                    else; outcome = 'Comparator better'; end
                else
                    outcome = 'No significant difference';
                end
                pairRows(end+1,:) = {net.Name,K,names{others(j)},p(j), ...
                    adjusted(j),outcome}; %#ok<AGROW>
            end
        end
    end
    rankTable = table(names,rankSum/nSettings, ...
        'VariableNames',{'Algorithm','MeanSeedRank'});
    writetable(rankTable,fullfile(cmpDir,'mean_rank_overall.csv'));
    settingTable = cell2table(rankRows,'VariableNames', ...
        {'Dataset','K','Algorithm','MeanSeedRank'});
    writetable(settingTable,fullfile(cmpDir,'mean_rank_by_setting.csv'));
    pairTable = cell2table(pairRows,'VariableNames', ...
        {'Dataset','K','Comparator','PValue','HolmAdjustedP','Outcome'});
    writetable(pairTable,fullfile(cmpDir,'pairwise_baoo_wilcoxon.csv'));
    counts = zeros(nAlg-1,3);
    comparators = names(~strcmp(names,'BAOO'));
    labels = {'BAOO better','No significant difference','Comparator better'};
    for j = 1:numel(comparators)
        selected = strcmp(pairTable.Comparator,comparators{j});
        for k = 1:3
            counts(j,k) = sum(selected & strcmp(pairTable.Outcome,labels{k}));
        end
    end
    countTable = table(comparators,counts(:,1),counts(:,2),counts(:,3), ...
        'VariableNames',{'Comparator','BAOOBetter', ...
        'NoSignificantDifference','ComparatorBetter'});
    writetable(countTable,fullfile(cmpDir,'pairwise_baoo_counts.csv'));
    make_s_t_report(cfg,outRoot);
end

function ranks = rank_each_row(values)
    [nr,nc] = size(values);
    ranks = zeros(nr,nc);
    for r = 1:nr
        [sorted,order] = sort(values(r,:));
        j = 1;
        while j <= nc
            k = j;
            while k < nc && abs(sorted(k+1)-sorted(j)) <= 1e-12
                k = k+1;
            end
            ranks(r,order(j:k)) = (j+k)/2;
            j = k+1;
        end
    end
end

function adjusted = holm_adjust(p)
    m = numel(p);
    [ordered,idx] = sort(p(:));
    corrected = cummax((m:-1:1)'.*ordered);
    adjusted = zeros(m,1);
    adjusted(idx) = min(1,corrected);
end
