function make_s_t_report(cfg, outRoot)
% MAKE_S_T_REPORT  Build merged tables and S/T comparison figures.

    mergedDir = fullfile(outRoot, 'merged', 'mat');
    cmpDir = fullfile(outRoot, 'comparison');
    figDir = fullfile(outRoot, 'figures');
    algNames = cfg.AlgorithmOrder(:);
    nAlg = numel(algNames);
    epsList = cfg.CoverageThresholds;

    summaryRows = {};
    coverageRows = {};
    localizationRows = {};
    perLeakRows = {};

    pairColors = [
        0.12 0.47 0.71;
        0.85 0.33 0.10;
        0.47 0.67 0.19;
        0.49 0.18 0.56
        ];

    for ni = 1:numel(cfg.Networks)
        net = cfg.Networks(ni);
        D = load(net.DataFile);
        Sref = D.S;
        Rref = D.R;
        if isfield(D, 'Adj')
            Adj = D.Adj;
        else
            Adj = build_adjacency(net.InpFile, D.sensorNodeIDs);
        end
        Rt = squeeze(Rref(:, :, net.TargetTime, :));
        if ndims(Rt) == 2
            Rt = reshape(Rt, size(Rt, 1), size(Rt, 2), 1);
        end
        nLeak = size(Sref, 1);
        nLevel = size(Rt, 3);
        Dhop = distances(graph(Adj));

        figF = figure('Visible', 'off', 'Position', [80 80 1250 720]);
        figN = figure('Visible', 'off', 'Position', [80 80 1250 720]);
        figC = figure('Visible', 'off', 'Position', [80 80 1250 720]);

        for kk = 1:numel(net.KList)
            K = net.KList(kk);
            meanF = zeros(nAlg, 1);
            meanN = zeros(nAlg, 1);
            meanCurves = zeros(nAlg, cfg.MaxIter);

            for a = 1:nAlg
                algName = algNames{a};
                res = load(fullfile(mergedDir, ...
                    sprintf('%s__K%d__%s.mat', net.Name, K, algName))).res;

                F = res.fitness(:);
                H = res.Hloc(:);
                Red = res.Red(:);
                N = res.nSel(:);
                Acc = res.accuracy(:);
                Tm = res.time(:);

                meanF(a) = mean(F);
                meanN(a) = mean(N);
                meanCurves(a, :) = mean(res.curves, 1);

                transferType = get_transfer_type(algName, cfg);
                summaryRows(end+1, :) = {net.Name, K, algName, transferType, ...
                    mean(F), std(F), mean(H), std(H), mean(Red), std(Red), ...
                    mean(N), std(N), mean(abs(N - K)), ...
                    mean(Acc), std(Acc), mean(Tm), std(Tm)}; %#ok<AGROW>

                cov = zeros(cfg.NumSeeds, numel(epsList));
                locCov = zeros(cfg.NumSeeds, 4);
                leakAcc = zeros(cfg.NumSeeds, nLevel);

                for r = 1:cfg.NumSeeds
                    b = res.bestBin{r};
                    [~, st] = fitness_topo(b, K, Sref, Rref, ...
                        net.TargetTime, 1, Adj, true);
                    leakAcc(r, :) = st.acc_level(:)';

                    sel = find(b == 1);
                    if isempty(sel)
                        cov(r, :) = 0;
                        locCov(r, :) = 0;
                        continue;
                    end

                    mxv = reshape(max(Rt(:, sel, :), [], 2), [], nLevel);
                    for e = 1:numel(epsList)
                        cov(r, e) = mean(mxv(:) >= epsList(e));
                    end

                    Sf = squeeze(Sref(:, sel, net.TargetTime));
                    Sn = vecnorm(Sf, 2, 2)';
                    lc = zeros(nLevel, 4);
                    for lv = 1:nLevel
                        Rf = reshape(Rref(:, sel, net.TargetTime, lv), nLeak, []);
                        Rn = vecnorm(Rf, 2, 2);
                        cs = (Rf * Sf') ./ (Rn * Sn + 1e-12);
                        [~, pred] = max(cs, [], 2);
                        dh = Dhop(sub2ind([nLeak nLeak], (1:nLeak)', pred));
                        lc(lv, :) = [mean(dh <= 0), mean(dh <= 1), ...
                            mean(dh <= 2), mean(dh <= 3)];
                    end
                    locCov(r, :) = mean(lc, 1);
                end

                for e = 1:numel(epsList)
                    coverageRows(end+1, :) = {net.Name, K, algName, ...
                        epsList(e), mean(cov(:, e)), std(cov(:, e))}; %#ok<AGROW>
                end
                for h = 1:4
                    localizationRows(end+1, :) = {net.Name, K, algName, ...
                        h - 1, mean(locCov(:, h)), std(locCov(:, h))}; %#ok<AGROW>
                end
                for lv = 1:nLevel
                    perLeakRows(end+1, :) = {net.Name, K, algName, lv, ...
                        mean(leakAcc(:, lv)), std(leakAcc(:, lv))}; %#ok<AGROW>
                end
            end

            figure(figF);
            subplot(1, numel(net.KList), kk);
            pairVals = zeros(4, 2);
            for f = 1:4
                sIdx = find(strcmp(algNames, cfg.PairFamilies{f, 2}));
                tIdx = find(strcmp(algNames, cfg.PairFamilies{f, 3}));
                pairVals(f, :) = [meanF(sIdx), meanF(tIdx)];
            end
            bar(pairVals);
            set(gca, 'XTickLabel', cfg.PairFamilies(:, 1));
            ylabel('Mean F');
            title(sprintf('%s, K=%d', net.Name, K));
            legend({'S', 'T1'}, 'Location', 'best');
            grid on;

            figure(figN);
            subplot(1, numel(net.KList), kk);
            pairN = zeros(4, 2);
            for f = 1:4
                sIdx = find(strcmp(algNames, cfg.PairFamilies{f, 2}));
                tIdx = find(strcmp(algNames, cfg.PairFamilies{f, 3}));
                pairN(f, :) = [meanN(sIdx), meanN(tIdx)];
            end
            bar(pairN);
            hold on;
            yline(K, 'k--', 'LineWidth', 1.1);
            hold off;
            set(gca, 'XTickLabel', cfg.PairFamilies(:, 1));
            ylabel('Mean selected sensors');
            title(sprintf('%s, K=%d', net.Name, K));
            legend({'S', 'T1', 'Target K'}, 'Location', 'best');
            grid on;

            figure(figC);
            subplot(1, numel(net.KList), kk);
            hold on;
            for f = 1:4
                sIdx = find(strcmp(algNames, cfg.PairFamilies{f, 2}));
                tIdx = find(strcmp(algNames, cfg.PairFamilies{f, 3}));
                plot(meanCurves(sIdx, :), '--', 'Color', pairColors(f, :), ...
                    'LineWidth', 1.3);
                plot(meanCurves(tIdx, :), '-', 'Color', pairColors(f, :), ...
                    'LineWidth', 1.5);
            end
            hold off;
            xlabel('Iteration');
            ylabel('Mean best F');
            title(sprintf('%s, K=%d', net.Name, K));
            grid on;
        end

        saveas(figF, fullfile(figDir, sprintf('pair_meanF_%s.png', net.Name)));
        saveas(figN, fullfile(figDir, sprintf('pair_budget_%s.png', net.Name)));
        saveas(figC, fullfile(figDir, sprintf('pair_convergence_%s.png', net.Name)));
        close(figF);
        close(figN);
        close(figC);
    end

    summaryTable = cell2table(summaryRows, 'VariableNames', ...
        {'Dataset', 'K', 'Algorithm', 'TransferType', ...
         'MeanF', 'StdF', 'MeanHloc', 'StdHloc', ...
         'MeanRed', 'StdRed', 'MeanN', 'StdN', 'MeanBudgetError', ...
         'MeanTopoAcc', 'StdTopoAcc', 'MeanTime', 'StdTime'});
    writetable(summaryTable, fullfile(cmpDir, 'merged_summary_entropy.csv'));

    coverageTable = cell2table(coverageRows, 'VariableNames', ...
        {'Dataset', 'K', 'Algorithm', 'Epsilon', 'MeanCoverage', 'StdCoverage'});
    writetable(coverageTable, fullfile(cmpDir, 'coverage.csv'));

    localizationTable = cell2table(localizationRows, 'VariableNames', ...
        {'Dataset', 'K', 'Algorithm', 'Hops', 'MeanCoverage', 'StdCoverage'});
    writetable(localizationTable, fullfile(cmpDir, 'localization_coverage.csv'));

    perLeakTable = cell2table(perLeakRows, 'VariableNames', ...
        {'Dataset', 'K', 'Algorithm', 'LeakLevel', 'MeanAccuracy', 'StdAccuracy'});
    writetable(perLeakTable, fullfile(cmpDir, 'per_leak_accuracy.csv'));

    rankTable = readtable(fullfile(cmpDir, 'mean_rank_overall.csv'));
    figR = figure('Visible', 'off', 'Position', [80 80 1000 430]);
    bar(rankTable.MeanSeedRank);
    set(gca, 'XTick', 1:height(rankTable), ...
        'XTickLabel', rankTable.Algorithm, 'XTickLabelRotation', 30);
    ylabel('Mean rank across seeds and settings');
    title('Merged algorithm ranking');
    grid on;
    saveas(figR, fullfile(figDir, 'mean_rank_overall.png'));
    close(figR);

    fprintf('Report tables and figures completed.\n');
end

function transferType = get_transfer_type(algName, cfg)
    if any(strcmp(algName, cfg.SAlgorithms(:, 1)))
        transferType = 'S';
    elseif any(strcmp(algName, cfg.TAlgorithms(:, 1)))
        transferType = 'T1';
    else
        transferType = 'none';
    end
end
