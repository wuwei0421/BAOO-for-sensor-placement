function [Best_X, Best_Score, convergence_curve] = BPSO_T1(pop_size, dim, iter_max, fhd)
% BPSO_T1  连续位置 PSO + Taper T1 传递函数(方案 A)
%
% 与 BPSO 的区别:把"二进制位置 + sigmoid 随机阈值"改为
%   - 连续位置 Y ∈ [-A, A],PSO 在连续域上更新 Y;
%   - 用 Taper T1 把 Y 确定性映射为二进制解用于评估。
% PSO 参数与原 BPSO 保持一致:惯性权重 0.9→0.4 线性递减,c1 = c2 = 2。
%
% Taper T1(A = 5, T_s = 0.5):
%   x = 1 当且仅当 T_s >= (|y|/A)^(1/2)   <=>   |y| <= A*T_s^2 = 1.25
%   => 均匀初始化下"取 1"密度 = 25%
%
% 参考文献:
%   He, Y., et al. (2022). Novel binary DE based on Taper-shaped transfer
%   functions. Swarm and Evolutionary Computation, 69, 101022.

    if nargin < 4 || isempty(fhd)
        error('BPSO_T1: 需要传入适应度句柄 fhd');
    end

    %% 参数
    A = 5.0;            % 连续位置定义域 [-A, A]
    T_s = 0.5;          % 映射阈值
    p = 1/2;            % T1 指数
    taper = @(y) (abs(y) / A) .^ p;

    w_start = 0.9;  w_end = 0.4;   % 惯性权重线性递减
    c1 = 2.0;  c2 = 2.0;
    Vmax = A;                       % 速度限幅

    %% 初始化(连续位置,与 BDE/BAOO_T 同为 [-A,A] 均匀)
    Y = -A + 2*A*rand(pop_size, dim);
    V = zeros(pop_size, dim);

    X = double(T_s >= taper(Y));    % 确定性 T1 二值化
    Fit = zeros(pop_size, 1);
    for i = 1:pop_size
        Fit(i) = fhd(X(i,:));
    end

    pbest = Y;  pbestF = Fit;
    [Best_Score, g] = min(Fit);
    gbest  = Y(g,:);
    Best_X = X(g,:);

    convergence_curve = zeros(1, iter_max);

    %% 主循环
    for t = 1:iter_max
        w = w_start - (w_start - w_end) * t / iter_max;
        for i = 1:pop_size
            r1 = rand(1, dim);  r2 = rand(1, dim);
            V(i,:) = w*V(i,:) + c1*r1.*(pbest(i,:) - Y(i,:)) + c2*r2.*(gbest - Y(i,:));
            V(i,:) = max(-Vmax, min(Vmax, V(i,:)));

            Y(i,:) = Y(i,:) + V(i,:);
            Y(i,:) = max(-A, min(A, Y(i,:)));

            b = double(T_s >= taper(Y(i,:)));
            f = fhd(b);

            if f < pbestF(i)
                pbestF(i) = f;  pbest(i,:) = Y(i,:);
            end
            if f < Best_Score
                Best_Score = f;  gbest = Y(i,:);  Best_X = b;
            end
        end
        convergence_curve(t) = Best_Score;
        fprintf('BPSO_T1 Iteration %d/%d: Best Fitness = %.8f\n', t, iter_max, Best_Score);
    end
end
