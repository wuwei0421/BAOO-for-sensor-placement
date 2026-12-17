function [Best_X, Best_Score, convergence_curve] = BDE(pop_size, dim, iter_max, fhd, tfIdx)
% BDE  Binary Differential Evolution based on Taper-shaped transfer functions (T-NBDE)
%
% 算法思想（He, Zhang, Mirjalili & Zhang, 2022）：
%   在连续域 [-A, A] 上做标准 DE/rand/1/bin 变异与交叉，得到连续试验向量 Z；
%   再用 Taper-shaped 传递函数 T_k 把 Z 逐维映射为二进制解 U；
%   以贪婪策略选择：最小化问题下，若 f(U) < f(X_i)，则 Y_i <- Z、X_i <- U。
%
% 四种 Taper 传递函数（A>0，x in [-A,A]）：
%   T1(x) = sqrt(|x|/A)        （论文 Table 2，等价于 (|x|/A)^(1/2)）
%   T2(x) = |x|/A
%   T3(x) = (|x|/A)^(1/3)
%   T4(x) = (|x|/A)^(1/4)
% 映射规则（论文式(6)）：T_s >= T_k(y_ij) 时 x_ij = 1，否则 x_ij = 0。
%
% 接口与 GA / BPSO 等统一：fhd 只接收一个解 X（1×dim 二进制），
% 输出适应度（越小越好）。
%
% 输入：
%   pop_size - 种群规模
%   dim      - 维度（候选传感器总数）
%   iter_max - 最大迭代次数
%   fhd      - 适应度函数句柄
%   tfIdx    - 可选，使用的 Taper 传递函数编号 1~4，默认 4
%              （论文实验中 T4-NBDE 对 KPC 表现最佳）
% 输出：
%   Best_X            - 最优二进制解（1=布置传感器）
%   Best_Score        - 最优适应度
%   convergence_curve - 每代最优适应度记录
%
% 参考文献：
%   He, Y., Zhang, F., Mirjalili, S., Zhang, T. (2022).
%     Novel binary differential evolution algorithm based on Taper-shaped
%     transfer functions for binary optimization problems.
%     Swarm and Evolutionary Computation, 69, 101022.
%     DOI: 10.1016/j.swevo.2021.101022

    %% ================= 参数（论文第 6 节 Table 3） =================
    A    = 5.0;   % 个体分量定义域 [-A, A]
    F_S  = 0.5;   % 缩放因子
    CR   = 0.3;   % 交叉概率
    T_s  = 0.5;   % 映射阈值

    if nargin < 5 || isempty(tfIdx)
        tfIdx = 2;   % 默认使用 T4-NBDE
    end
    tfIdx = max(1, min(4, round(tfIdx)));

    % 各传递函数对应的开方次数：T1=√(2 次方根)、T2=线性(1)、T3=∛、T4=⁴√
    root_order = [2, 1, 3, 4];
    p = 1 / root_order(tfIdx);   % 指数：T_k(x) = (|x|/A)^p

    %% ================= 局部传递函数 =================
    taper = @(y) (abs(y) / A) .^ p;

    %% ================= 初始化 =================
    % 连续个体 Y 在 [-A, A] 上均匀随机生成
    Y = -A + 2 * A * rand(pop_size, dim);

    % 用 Taper 传递函数映射为二进制解：T_s >= T_k(y) 时取 1
    X = double(T_s >= taper(Y));

    Fit = zeros(pop_size, 1);
    for i = 1:pop_size
        Fit(i) = fhd(X(i,:));
    end

    [Best_Score, g_idx] = min(Fit);
    Best_X = X(g_idx,:);

    convergence_curve = zeros(1, iter_max);

    %% ================= 主循环 =================
    for t = 1:iter_max

        for i = 1:pop_size

            % ------------------------------------------------
            % 1. DE/rand/1 变异：选 3 个互异且不等于 i 的个体
            % ------------------------------------------------
            candidates = setdiff(1:pop_size, i);
            idx = candidates(randperm(numel(candidates), 3));
            r1 = idx(1); r2 = idx(2); r3 = idx(3);

            Z = Y(r1,:) + F_S * (Y(r2,:) - Y(r3,:));

            % 越界分量截断回 [-A, A]（传递函数定义域）
            Z = max(-A, min(A, Z));

            % ------------------------------------------------
            % 2. 二项交叉（binomial crossover）
            % ------------------------------------------------
            jrand = randi(dim);                       % 保证至少一维来自变异向量
            mask = rand(1, dim) < CR;
            mask(jrand) = true;
            Z = mask .* Z + (~mask) .* Y(i,:);

            % ------------------------------------------------
            % 3. Taper 传递函数映射为二进制试验解 U
            % ------------------------------------------------
            U = double(T_s >= taper(Z));

            % ------------------------------------------------
            % 4. 贪婪选择（最小化：f(U) < f(X_i) 才接受）
            % ------------------------------------------------
            fU = fhd(U);
            if fU < Fit(i)
                Y(i,:) = Z;
                X(i,:) = U;
                Fit(i) = fU;

                if fU < Best_Score
                    Best_Score = fU;
                    Best_X = U;
                end
            end

        end

        convergence_curve(t) = Best_Score;
        fprintf('BDE Iteration %d/%d: Best Fitness = %.8f\n', ...
            t, iter_max, Best_Score);

    end

end
