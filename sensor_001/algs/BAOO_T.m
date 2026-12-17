%% =========================================================
% Binary Animated Oat Optimization Algorithm (BAOO_T)
% Taper-shaped 传递函数版本（默认 T4）
%
% 结构：在连续域 [-A, A] 上运行原 AOO 的三种行为
%   1. 风/水流驱动的全局探索（Wind/Water exploration）
%   2. 吸湿芒滚动局部开采（Hygroscopic awn rolling）
%   3. 障碍物弹射（Obstacle ejection）
% 再用 Taper-shaped 传递函数 T_k 把连续位置逐维确定性映射为
% 二进制解，与 BDE（T-NBDE）使用同一套映射约定：
%       T_k(x) = (|x|/A)^p,   x_ij = 1 当且仅当 T_s >= T_k(x)
% 其中 T4: p = 1/4（默认），T1: p=1/2，T2: p=1，T3: p=1/3。
%
% 与 BAOO_S 的关键区别：
%   - 二值化是确定性的（T_s >= T_k(x) 直接判 0/1），不再每次抽随机数
%   - 连续域 [-5, 5]（与 BDE 的 A=5 一致），避免 sigmoid 饱和
%   - 不做基数约束，传感器数量由适应度中的软惩罚决定
%
% 接口与其它算法一致：fhd 只接收一个解 X（1×dim 二进制），
% 输出适应度（越小越好）。
%
% 输入：
%   pop_size - 种群规模
%   dim      - 维度（候选传感器总数）
%   iter_max - 最大迭代次数
%   fhd      - 适应度函数句柄
%   tfIdx    - 可选，Taper 传递函数编号 1~4，默认 4（T4）
% 输出：
%   Best_X            - 最优二进制解（1=布置传感器）
%   Best_Score        - 最优适应度
%   convergence_curve - 每代最优适应度
%
% 参考文献：
%   He, Y., Zhang, F., Mirjalili, S., Zhang, T. (2022).
%     Novel binary differential evolution algorithm based on Taper-shaped
%     transfer functions for binary optimization problems.
%     Swarm and Evolutionary Computation, 69, 101022.
%% =========================================================

function [Best_X, Best_Score, convergence_curve] = ...
    BAOO_T(pop_size, dim, iter_max, fhd, tfIdx)

    %% ================= 参数 =================
    A   = 5.0;   % 连续域半径 [-A, A]，与 BDE 一致
    T_s = 0.5;   % 映射阈值

    if nargin < 5 || isempty(tfIdx)
        tfIdx = 4;   % 默认 T4（BDE 实验中表现最佳）
    end
    tfIdx = max(1, min(4, round(tfIdx)));
    root_order = [2, 1, 3, 4];
    p = 1 / root_order(tfIdx);

    taper = @(y) (abs(y) / A) .^ p;

    %% ================= 初始化 =================
    % 连续种群在 [-A, A] 均匀随机
    X = -A + 2 * A * rand(pop_size, dim);

    % 确定性 Taper 二值化
    X_bin = double(T_s >= taper(X));

    Pop_Fit = zeros(pop_size, 1);
    for i = 1:pop_size
        Pop_Fit(i) = fhd(X_bin(i, :));
    end

    [Best_Score, best_idx] = min(Pop_Fit);
    Best_X = X_bin(best_idx, :);
    bestX  = X(best_idx, :);      % 连续域全局最优

    convergence_curve = zeros(1, iter_max);

    %% ================= 主循环 =================
    for t = 1:iter_max

        c = (1 - t / iter_max)^3;              % AOO 时间衰减因子
        P = levyFlight(pop_size, dim, 1.5);    % Levy 飞行

        for i = 1:pop_size

            r = rand;

            %% 行为1：风/水流驱动的全局探索
            if r > 0.5

                W = (c / pi) * (2 * rand(1, dim) - 1) .* A;

                if mod(i, max(1, round(pop_size / 10))) == 0
                    cont_new = mean(X, 1) + W;      % 种群中心扩散
                elseif mod(i, max(1, round(pop_size / 10))) == 1
                    cont_new = bestX + W;           % 向最优解探索
                else
                    cont_new = X(i, :) + W;         % 自身随机游走
                end

            %% 行为2/3：滚动 / 弹射
            else

                r2 = rand;

                m = 0.5 * r / dim;
                L = pop_size * r / dim;
                e = 0.5 * r / dim;

                if r2 > 0.5

                    % ---------------- 滚动 ----------------
                    A_step = A - abs(A * t * sin(2 * pi * r) / iter_max);
                    r_dim = -A_step + 2 * A_step .* rand(1, dim);
                    R_step = (m * e + L^2) * r_dim / dim;
                    cont_new = bestX + R_step + c * P(i, :) .* bestX;

                else

                    % ---------------- 弹射 ----------------
                    B_step = A - abs(A * t * cos(2 * pi * r) / iter_max);
                    k = 0.5 + 0.5 * r;
                    x_len = 3 * r / dim;
                    theta = pi * r;
                    alpha = (1 / pi) * exp(-t / 7);
                    r_dim = -B_step + 2 * B_step .* rand(1, dim);
                    J = (2 * k * x_len^2 * sin(2 * theta)) / (m * 9.8) ...
                        * r_dim / dim * (1 - alpha);
                    cont_new = bestX + J + c * P(i, :) .* bestX;

                end
            end

            % 边界截断
            cont_new = max(-A, min(A, cont_new));

            % 确定性 Taper 二值化
            bin_new = double(T_s >= taper(cont_new));

            % 贪婪选择（最小化）
            fit_new = fhd(bin_new);
            if fit_new < Pop_Fit(i)
                X(i, :) = cont_new;
                X_bin(i, :) = bin_new;
                Pop_Fit(i) = fit_new;

                if fit_new < Best_Score
                    Best_Score = fit_new;
                    Best_X = bin_new;
                    bestX = cont_new;
                end
            end
        end

        convergence_curve(t) = Best_Score;
        fprintf('BAOO_T Iteration %d/%d: Best Fitness = %.8f\n', ...
            t, iter_max, Best_Score);
    end
end

%% ================= Levy Flight =================
function z = levyFlight(n, m, beta)
    sigma = (gamma(1 + beta) * sin(pi * beta / 2) ...
        / (gamma((1 + beta) / 2) * beta * 2^((beta - 1) / 2)))^(1 / beta);
    u = randn(n, m) * sigma;
    v = randn(n, m);
    z = 0.01 * u ./ (abs(v).^(1 / beta));
end
