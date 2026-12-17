function [F, stats] = fitness_topo(X, K, S, R, target_time, w, Adj, quiet)
% fitness_topo  基于管网拓扑邻近度分级评分的泄漏定位适应度
%
% 适应度：F = |n - K|*w + 1 - acc
%   n   - 选中传感器数
%   w   - 传感器数量惩罚权重（默认 1；压超选可调大，如 5~10）
%   acc - 平均定位评分（对全部泄漏节点、全部泄漏程度取平均）
%
% 定位评分（按预测节点与真实泄漏节点的最短路径距离）：
%   距离 0（精确命中）  -> 1 分
%   距离 1（一阶邻近）  -> 0.5 分
%   距离 2（二阶邻近）  -> 0.2 分
%   距离 >=3 或不连通    -> 0 分
% 一阶邻近：由一根管道直接相连；二阶邻近：中间隔一个节点。
%
% 输入：
%   X           - 0/1 传感器方案（1×dim，或种群矩阵 n_pop×dim）
%   K           - 传感器目标数量
%   S, R        - 灵敏度指纹库 / 测试样本集，同 fitness.m
%   target_time - 指定时间点（1 ~ 时间步数）
%   w           - 数量惩罚权重（默认 1）
%   Adj         - Junction 节点邻接矩阵（用 utils\build_adjacency.m 生成，
%                 行列顺序须与 sensorNodeIDs / leakNodeIDs 一致）
%   quiet       - 可选，true 时不打印细节（供扩展函数内部调用），默认 false
% 输出：
%   F           - 适应度（n_pop×1，越小越好）
%   stats       - 细节统计（仅当 X 为单个方案时返回结构体，否则返回 []）：
%                 acc / acc_level / n_exact / n_hop1 / n_hop2 / n_miss /
%                 p_exact / p_hop1 / p_hop2 / p_miss（逐泄漏程度，1×n_level）

    if nargin < 6 || isempty(w)
        w = 1;
    end
    if nargin < 7 || isempty(Adj)
        error('fitness_topo 需要邻接矩阵 Adj，请先用 utils\\build_adjacency.m 生成');
    end
    if nargin < 8 || isempty(quiet)
        quiet = false;
    end

    %% ========== 1. 维度获取与合法性校验 ==========
    [n_leak, n_sensor_all, n_time] = size(S);
    [~, ~, ~, n_level] = size(R);
    [n_pop, ~] = size(X);
    eps_val = 1e-12;

    if target_time < 1 || target_time > n_time
        error('指定时间点超出范围，有效范围为 1 到 %d', n_time);
    end
    if size(X, 2) ~= n_sensor_all
        error('种群X的传感器维度与指纹库S不匹配');
    end
    if size(Adj, 1) ~= n_leak || size(Adj, 2) ~= n_leak
        error('邻接矩阵 Adj 维度与泄漏节点数不匹配，请用数据集里的 sensorNodeIDs 构建');
    end

    %% ========== 2. 拓扑距离与分级得分表 ==========
    % D(i,j) = 节点 i 到节点 j 的最短路径距离（不连通为 inf）
    D = distances(graph(Adj));
    grade = zeros(size(D));          % 距离 0 -> 1, 1 -> 0.5, 2 -> 0.2, 其余 -> 0
    grade(D == 0) = 1;
    grade(D == 1) = 0.5;
    grade(D == 2) = 0.2;

    %% ========== 3. 遍历种群，计算分级定位评分 ==========
    F = zeros(n_pop, 1);
    stats = [];

    for pop_idx = 1:n_pop
        selected_idx = find(X(pop_idx, :) == 1);
        n_selected = numel(selected_idx);

        % 边界：未选中任何传感器，无法定位
        if n_selected == 0
            F(pop_idx) = K * w + 1;
            if n_pop == 1
                stats = makeStats(n_level, n_leak, 0);
                if ~quiet
                    printStats(stats, n_leak, n_selected, K, w, F(pop_idx));
                end
            end
            continue;
        end

        S_feat = squeeze(S(:, selected_idx, target_time));
        S_norm = vecnorm(S_feat, 2, 2);

        total_score = 0;
        acc_level = zeros(1, n_level);
        n_exact = zeros(1, n_level);
        n_hop1  = zeros(1, n_level);
        n_hop2  = zeros(1, n_level);
        n_miss  = zeros(1, n_level);

        for lv = 1:n_level
            R_feat = squeeze(R(:, selected_idx, target_time, lv));
            R_norm = vecnorm(R_feat, 2, 2);

            % 余弦相似度矩阵：行=真实泄漏样本，列=指纹库候选节点
            cos_sim = (R_feat * S_feat') ./ (R_norm * S_norm' + eps_val);
            [~, pred] = max(cos_sim, [], 2);

            % 按拓扑距离分级计分
            lin = sub2ind([n_leak, n_leak], (1:n_leak)', pred);
            score = grade(lin);          % n_leak×1，每行 0 / 0.2 / 0.5 / 1
            acc_lv = mean(score);
            acc_level(lv) = acc_lv;
            total_score = total_score + acc_lv;

            if n_pop == 1
                n_exact(lv) = sum(score == 1);
                n_hop1(lv)  = sum(score == 0.5);
                n_hop2(lv)  = sum(score == 0.2);
                n_miss(lv)  = n_leak - n_exact(lv) - n_hop1(lv) - n_hop2(lv);
            end
        end

        acc_mean = total_score / n_level;
        F(pop_idx) = abs(n_selected - K) * w + 1 - acc_mean;

        if n_pop == 1
            stats = makeStats(n_level, n_leak, acc_mean, acc_level, ...
                n_exact, n_hop1, n_hop2, n_miss);
            if ~quiet
                printStats(stats, n_leak, n_selected, K, w, F(pop_idx));
            end
        end
    end
end

%% ================= 辅助：组装 stats =================
function stats = makeStats(n_level, n_leak, acc_mean, acc_level, ...
        n_exact, n_hop1, n_hop2, n_miss)
    if nargin < 4   % 空方案（未选中传感器）
        acc_level = zeros(1, n_level);
        n_exact = zeros(1, n_level);
        n_hop1  = zeros(1, n_level);
        n_hop2  = zeros(1, n_level);
        n_miss  = n_leak * ones(1, n_level);
    end
    stats = struct();
    stats.acc      = acc_mean;
    stats.acc_level = acc_level;
    stats.n_exact  = n_exact;
    stats.n_hop1   = n_hop1;
    stats.n_hop2   = n_hop2;
    stats.n_miss   = n_miss;
    stats.p_exact  = n_exact / n_leak;
    stats.p_hop1   = n_hop1 / n_leak;
    stats.p_hop2   = n_hop2 / n_leak;
    stats.p_miss   = n_miss / n_leak;
end

%% ================= 辅助：打印细节 =================
function printStats(stats, n_leak, n_selected, K, w, F)
    n_level = numel(stats.acc_level);
    fprintf('\n===== fitness_topo 定位细节（选中 %d 个传感器, K=%d, w=%g）=====\n', ...
        n_selected, K, w);
    for lv = 1:n_level
        fprintf('  泄漏程度 %d: 精确 %d (%.1f%%), 一阶 %d (%.1f%%), 二阶 %d (%.1f%%), 未命中 %d (%.1f%%), 得分准确率 %.4f\n', ...
            lv, ...
            stats.n_exact(lv), 100*stats.p_exact(lv), ...
            stats.n_hop1(lv),  100*stats.p_hop1(lv), ...
            stats.n_hop2(lv),  100*stats.p_hop2(lv), ...
            stats.n_miss(lv),  100*stats.p_miss(lv), ...
            stats.acc_level(lv));
    end
    fprintf('  总体: 平均得分准确率 acc = %.4f, F = |n-K|*w + 1 - acc = %.4f\n', ...
        stats.acc, F);
end
