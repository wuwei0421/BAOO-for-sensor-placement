function [Best_X, Best_Score, convergence_curve, Time] = BGWO_S(pop_size, dim, iter_max, fhd)
% BGWO_S  Binary Grey Wolf Optimizer（S型传递函数版本）
%
% 接口与 BAOO_soft / GA 保持一致，适应度函数只接收一个参数：
%     feval(fhd, X)
%
% 输入：
%   pop_size    - 狼群规模（种群规模）
%   dim         - 二进制变量维度（候选传感器总数）
%   iter_max    - 最大迭代次数
%   fhd         - 适应度函数句柄，输入为单个二进制解 X（1×dim），输出适应度（越小越好）。
%                 K/S/R/target_time 等参数应在调用方通过匿名函数封装进句柄
%
% 输出：
%   Best_X            - 最优二进制解（1 = 布置传感器）
%   Best_Score        - 最优适应度（越小越好）
%   convergence_curve - 每轮迭代后的最优适应度记录
%   Time              - 运行时间（秒）

tic;

    %% 初始化种群
    popold = zeros(pop_size, dim);
    for i = 1:pop_size
        popold(i, :) = randi([0 1], 1, dim);
    end
    X = popold;

    %% 初始适应度
    fit = zeros(1, pop_size);
    for i = 1:pop_size
        fit(i) = feval(fhd, X(i, :));
    end

    %% 排序并确定 alpha、beta、delta 狼
    [~, idx] = sort(fit);
    Xalpha = X(idx(1), :); Xbeta = X(idx(2), :); Xdelta = X(idx(3), :);
    Falpha = fit(idx(1)); Fbeta = fit(idx(2)); Fdelta = fit(idx(3));

    convergence_curve = zeros(1, iter_max);

    %% ================= 主迭代 =================
    t = 1;
    while t <= iter_max
        %% 收敛因子 a（保持原实现，未改动）
        a = 2 * (t / iter_max);

        for i = 1:pop_size
            for d = 1:dim
                % 参数 C
                C1 = 2 * rand(); C2 = 2 * rand(); C3 = 2 * rand();
                % Dalpha, Dbeta & Ddelta
                Dalpha = abs(C1 * Xalpha(d) - X(i, d)); Dbeta = abs(C2 * Xbeta(d) - X(i, d));
                Ddelta = abs(C3 * Xdelta(d) - X(i, d));
                % 参数 A
                A1 = 2 * a * rand() - a;
                % Bstep
                Bstep1 = transfer(A1 * Dalpha); Bstep2 = transfer(A1 * Dbeta);
                Bstep3 = transfer(A1 * Ddelta);
                % 狼位置更新
                X1 = jBGWOupdate(Xalpha(d), Bstep1); X2 = jBGWOupdate(Xbeta(d), Bstep2);
                X3 = jBGWOupdate(Xdelta(d), Bstep3);
                % 交叉更新
                X(i, d) = jCrossoverBGWO(X1, X2, X3);
            end
        end

        for i = 1:pop_size
            % 适应度
            fit(i) = feval(fhd, X(i, :));
            % 更新 alpha、beta & delta
            if fit(i) < Falpha
                Falpha = fit(i); Xalpha = X(i, :);
            end
            if fit(i) < Fbeta && fit(i) > Falpha
                Fbeta = fit(i); Xbeta = X(i, :);
            end
            if fit(i) < Fdelta && fit(i) > Falpha && fit(i) > Fbeta
                Fdelta = fit(i); Xdelta = X(i, :);
            end
        end

        convergence_curve(t) = Falpha;
        fprintf('iter:%d, BGWO_S Best Cost:%f\n', t, Falpha)
        t = t + 1;
    end

    Time = toc;
    Best_X = Xalpha;
    Best_Score = Falpha;
end

function Y = jCrossoverBGWO(X1, X2, X3)
% Crossover
    r = rand();
    if r < 1/3
        Y = X1;
    elseif r < 2/3 && r >= 1/3
        Y = X2;
    else
        Y = X3;
    end
end

function Y = jBGWOupdate(X, Bstep)
% Position update
    if (X + Bstep) >= 1
        Y = 1;
    else
        Y = 0;
    end
end

function Bstep = transfer(x)
    % Cstep（S 型传递函数）
    s = 1 / (1 + exp(-10 * (x - 0.5)));
    % Bstep
    if s >= rand()
        Bstep = 1;
    else
        Bstep = 0;
    end
end
