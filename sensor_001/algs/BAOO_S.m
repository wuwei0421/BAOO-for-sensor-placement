function [bestBin, bestFitness, convergenceCurve] = BAOO_S(N, Dim, MaxIter, fitnessFunc)
% 二进制动燕麦优化算法 (S型传递函数版本)
% 输入:
%   N           - 种群规模，建议取10的倍数，如30/50
%   Dim         - 问题维度（管网节点数，即传感器候选位置数）
%   MaxIter     - 最大迭代次数
%   fitnessFunc - 适应度函数句柄，输入二进制解（行向量或矩阵），输出适应度。
%                 K/S/R/target_time 等参数在调用方通过匿名函数封装进句柄
% 输出:
%   bestBin         - 最优二进制解（传感器布置方案）
%   bestFitness     - 最优适应度值
%   convergenceCurve - 收敛曲线

%% 1. 初始化
beta = 1.5;          % Levy飞行参数
g = 9.8;             % 重力加速度，弹射模式缩放系数
UB = 10 * ones(1, Dim);  % 连续位置上界，控制S函数不饱和
LB = -10 * ones(1, Dim); % 连续位置下界

% 初始化连续种群
X = rand(N, Dim) .* (UB - LB) + LB;
% 映射为二进制解
X_bin = sigmoid(X) > rand(N, Dim);

% 计算初始适应度
% fitness = zeros(N, 1);
% for i = 1:N
%     fitness(i) = fitnessFunc(X_bin(i, :));
% end
fitness = fitnessFunc(X_bin);

disp('种群fitness: ')
disp(fitness)

% 记录全局最优
[bestFitness, bestIdx] = min(fitness);  % 最小化问题，最大化则改为max
bestX = X(bestIdx, :);
bestBin = X_bin(bestIdx, :);
convergenceCurve = zeros(1, MaxIter);

%% 2. 迭代主循环
for t = 1:MaxIter
    c = 1 - (t / MaxIter)^3;  % 动态调整因子
    
    for i = 1:N
        r = rand();
        % 计算核心参数
        m = 0.5 * r / Dim;
        L = N * r / Dim;
        e = 0.5 * r / Dim;
        
        r1 = rand();
        if r1 > 0.5
            %% 探索阶段
            r_dim = rand(1, Dim);
            W = (c / pi) * (2 * r_dim - 1) .* UB;
            
            if mod(i, round(N/10)) == 0
                % 种群均值扩散
                X_new = mean(X, 1) + W;
            elseif mod(i, round(N/10)) == 1
                % 向最优解探索
                X_new = bestX + W;
            else
                % 自身随机游走
                X_new = X(i, :) + W;
            end
            
        else
            %% 开发阶段
            r2 = rand();
            levy = levyFlight(Dim, beta);
            
            if r2 > 0.5
                % 滚动模式
                A = UB - abs(UB * t * sin(2*pi*r) / MaxIter);
                r_dim_A = -A + 2*A.*rand(1, Dim);
                R_step = (m*e + L^2) * r_dim_A / Dim;
                X_new = bestX + R_step + c * levy .* bestX;
            else
                % 弹射模式
                B = UB - abs(UB * t * cos(2*pi*r) / MaxIter);
                k = 0.5 + 0.5*r;
                x_len = 3 * r / Dim;
                theta = pi * r;
                alpha = (1/pi) * exp(-t/7);
                
                r_dim_B = -B + 2*B.*rand(1, Dim);
                J = (2*k*x_len^2*sin(2*theta)) / (m*g) ...
                    * r_dim_B / Dim * (1 - alpha);
                X_new = bestX + J + c * levy .* bestX;
            end
        end
        
        % 边界处理
        X_new = max(X_new, LB);
        X_new = min(X_new, UB);
        
        % 映射为二进制解
        new_bin = sigmoid(X_new) > rand(1, Dim);
        new_fit = fitnessFunc(new_bin);
        
        % 优胜劣汰
        if new_fit < fitness(i)  % 最小化问题，最大化则改为>
            X(i, :) = X_new;
            X_bin(i, :) = new_bin;
            fitness(i) = new_fit;
            
            % 更新全局最优
            if new_fit < bestFitness
                bestFitness = new_fit;
                bestX = X_new;
                bestBin = new_bin;
            end
        end
    end
    
    convergenceCurve(t) = bestFitness;
    % disp('种群fitness: ')
    % disp(fitness)
    % 可选：打印迭代信息
    fprintf('迭代 %d/%d，最优适应度: %.4f\n', t, MaxIter, bestFitness);
end

end

%% 辅助函数：Sigmoid传递函数
function s = sigmoid(x)
    s = 1 ./ (1 + exp(-x));
end

%% 辅助函数：Levy飞行
function levy = levyFlight(Dim, beta)
    sigma = (gamma(1+beta) * sin(pi*beta/2) ...
        / (gamma((1+beta)/2) * beta * 2^((beta-1)/2)))^(1/beta);
    u = randn(1, Dim) * sigma;
    v = randn(1, Dim);
    levy = 0.01 * u ./ (abs(v).^(1/beta));
end
