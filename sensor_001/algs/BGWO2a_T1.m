function [Best_X, Best_Score, convergence_curve] = BGWO2a_T1(pop_size, dim, iter_max, fhd)
% BGWO2a_T1  连续位置 GWO + Taper T1 传递函数(方案 A)
%
% 与 BGWO2a 的区别:把"二进制位置 + 平移 sigmoid 随机阈值"改为
%   - 连续位置 Y ∈ [-A, A],灰狼在连续域上更新 Y(标准 GWO 三狼引导);
%   - 用 Taper T1 把 Y 确定性映射为二进制解用于评估。
%
% Taper T1(A = 5, T_s = 0.5):
%   x = 1 当且仅当 T_s >= (|y|/A)^(1/2)   <=>   |y| <= A*T_s^2 = 1.25
%   => 均匀初始化下"取 1"密度 = 25%
%
% 参考文献:
%   He, Y., et al. (2022). Novel binary DE based on Taper-shaped transfer
%   functions. Swarm and Evolutionary Computation, 69, 101022.

    if nargin < 4 || isempty(fhd)
        error('BGWO2a_T1: 需要传入适应度句柄 fhd');
    end

    %% 参数
    A = 5.0;            % 连续位置定义域 [-A, A]
    T_s = 0.5;          % 映射阈值
    p = 1/2;            % T1 指数
    taper = @(y) (abs(y) / A) .^ p;

    %% 初始化
    Y = -A + 2*A*rand(pop_size, dim);
    Fit = zeros(1, pop_size);
    for i = 1:pop_size
        Fit(i) = fhd(double(T_s >= taper(Y(i,:))));
    end

    [~, idx] = sort(Fit);
    w1 = Y(idx(1),:);  w2 = Y(idx(2),:);  w3 = Y(idx(3),:);
    f1 = Fit(idx(1));  f2 = Fit(idx(2));  f3 = Fit(idx(3));

    convergence_curve = zeros(1, iter_max);

    %% 主循环(标准连续 GWO)
    for t = 1:iter_max
        a = 2 - 2 * t / iter_max;

        for i = 1:pop_size
            r1 = rand(1,dim); r2 = rand(1,dim);
            A1 = 2*a.*r1 - a;  C1 = 2*r2;
            D1 = abs(C1.*w1 - Y(i,:));  P1 = w1 - A1.*D1;

            r1 = rand(1,dim); r2 = rand(1,dim);
            A2 = 2*a.*r1 - a;  C2 = 2*r2;
            D2 = abs(C2.*w2 - Y(i,:));  P2 = w2 - A2.*D2;

            r1 = rand(1,dim); r2 = rand(1,dim);
            A3 = 2*a.*r1 - a;  C3 = 2*r2;
            D3 = abs(C3.*w3 - Y(i,:));  P3 = w3 - A3.*D3;

            Y(i,:) = (P1 + P2 + P3) / 3;
            Y(i,:) = max(-A, min(A, Y(i,:)));

            b = double(T_s >= taper(Y(i,:)));
            f = fhd(b);

            if f < f1
                f3 = f2; w3 = w2;  f2 = f1; w2 = w1;  f1 = f; w1 = Y(i,:);
            elseif f < f2
                f3 = f2; w3 = w2;  f2 = f;  w2 = Y(i,:);
            elseif f < f3
                f3 = f;  w3 = Y(i,:);
            end
        end

        convergence_curve(t) = f1;
        fprintf('BGWO2a_T1 Iteration %d/%d: Best Fitness = %.8f\n', t, iter_max, f1);
    end

    Best_X = double(T_s >= taper(w1));
    Best_Score = f1;
end
