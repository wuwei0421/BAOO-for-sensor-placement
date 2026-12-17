function [Best_X, Best_Score, convergence_curve] = BPSO_S(pop_size, dim, iter_max, fhd)
% BPSO_S  Binary Particle Swarm Optimization（S型传递函数版本）
%
% 接口与 GA / BAOO / my_DAOO 统一：fhd 只接收一个解 X（1×dim），
% 输出适应度（越小越好）。
%
% 输入：
%   pop_size - 粒子数（种群规模）
%   dim      - 维度（候选传感器总数）
%   iter_max - 最大迭代次数
%   fhd      - 适应度函数句柄
% 输出：
%   Best_X            - 最优二进制解（1=布置传感器）
%   Best_Score        - 最优适应度
%   convergence_curve - 每代最优适应度记录
%
% 参考文献：
%   Kennedy, J., Eberhart, R.C. (1997). A discrete binary version of the
%     particle swarm algorithm. IEEE SMC'97.
%   Mirjalili, S., Lewis, A. (2013). S-shaped versus V-shaped transfer
%     functions for binary particle swarm optimization.
%     Swarm and Evolutionary Computation, 9, 1-14.

    %% ================= 参数 =================
    w_start = 0.9;    % 惯性权重（线性递减起点）
    w_end   = 0.4;    % 惯性权重（线性递减终点）
    c1 = 2.0;         % 个体学习因子（pbest）
    c2 = 2.0;         % 社会学习因子（gbest）
    Vmax = 6;         % 速度上限（sigmoid 饱和阈值）

    %% ================= 初始化 =================
    X = randi([0 1], pop_size, dim);      % 位置（二进制）
    V = zeros(pop_size, dim);             % 速度（连续）
    Fit = zeros(pop_size, 1);

    for i = 1:pop_size
        Fit(i) = fhd(X(i,:));
    end

    pbest = X;                            % 个体历史最优位置
    pbest_fit = Fit;                      % 个体历史最优适应度

    [Best_Score, g_idx] = min(Fit);
    Best_X = X(g_idx,:);

    convergence_curve = zeros(1, iter_max);

    %% ================= 主循环 =================
    for t = 1:iter_max

        % 惯性权重线性递减：前期全局搜索强，后期局部细化
        w = w_start - (w_start - w_end) * t / iter_max;

        for i = 1:pop_size

            % ------------------------------------------------
            % 1. 速度更新
            % ------------------------------------------------
            r1 = rand(1, dim);
            r2 = rand(1, dim);
            V(i,:) = w * V(i,:) ...
                   + c1 * r1 .* (pbest(i,:) - X(i,:)) ...
                   + c2 * r2 .* (Best_X - X(i,:));

            % 速度限幅
            V(i,:) = max(-Vmax, min(Vmax, V(i,:)));

            % ------------------------------------------------
            % 2. S型传递函数：sigmoid 概率决定 0/1
            % ------------------------------------------------
            prob = 1 ./ (1 + exp(-V(i,:)));
            X(i,:) = double(rand(1, dim) < prob);

            % ------------------------------------------------
            % 3. 评估并更新 pbest / gbest
            % ------------------------------------------------
            fit_i = fhd(X(i,:));

            if fit_i < pbest_fit(i)
                pbest_fit(i) = fit_i;
                pbest(i,:) = X(i,:);
            end

            if fit_i < Best_Score
                Best_Score = fit_i;
                Best_X = X(i,:);
            end

        end

        convergence_curve(t) = Best_Score;
        fprintf('BPSO Iteration %d/%d: Best Fitness = %.8f\n', ...
            t, iter_max, Best_Score);

    end

end
