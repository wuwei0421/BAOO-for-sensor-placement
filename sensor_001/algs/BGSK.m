function [Best_X, Best_Score, convergence_curve, Time] = BGSK(pop_size, dim, iter_max, fhd)
% BGSK  Biogeography-inspired Gained-Sharing Knowledge (二进制版本)
%
% 接口与 BAOO_soft / GA 保持一致，适应度函数只接收一个参数：
%     feval(fhd, X)
%
% 输入：
%   pop_size    - 种群规模
%   dim         - 二进制变量维度（候选传感器总数）
%   iter_max    - 最大迭代次数；函数评价预算 = pop_size * iter_max
%   fhd         - 适应度函数句柄，输入为单个二进制解 X（1×dim），输出适应度（越小越好）。
%                 K/S/R/target_time 等参数应在调用方通过匿名函数封装进句柄
%
% 输出：
%   Best_X            - 最优二进制解（1 = 布置传感器）
%   Best_Score        - 最优适应度（越小越好）
%   convergence_curve - 每轮迭代后的最优适应度记录
%   Time              - 运行时间（秒）

tic;

    max_nfes = pop_size * iter_max;   % 总函数评价预算，与 GA/BAOO 相同量级

    lu = [0 * ones(1, dim); 1 * ones(1, dim)];

    %% ================= 初始化主种群 =================
    for i = 1:pop_size
        popold(i, :) = randi([0 1], 1, dim);
    end
    pop = popold;   % the old population becomes the current population

    %% ================= 初始适应度 =================
    for i = 1:pop_size
        fitness(i) = feval(fhd, pop(i, :));
    end
    fitness = fitness';

    nfes = 0;
    bsf_fit_var = 1e+300;

    for i = 1:pop_size
        nfes = nfes + 1;
        if nfes > max_nfes; break; end
        if fitness(i) < bsf_fit_var
            bsf_fit_var = fitness(i);
            bsf_solution = pop(i, :);
        end
    end
    fprintf('NFES:%d, O_BGSK:%f\n', nfes, bsf_fit_var)

    knowledge_factor = 10 * ones(pop_size, 1);   % THE KNOWLEDGE FACTOR

    convergence_curve = bsf_fit_var;   % 记录初始最优

    %% ================= 主循环 =================
    while nfes < max_nfes
        D_Gained_Shared_Junior = ceil((dim) * (1 - nfes / max_nfes).^knowledge_factor);   % used with reduction
        D_Gained_Shared_Senior = dim - D_Gained_Shared_Junior;
        pop = popold;   % the old population becomes the current population

        [valBest, indBest] = sort(fitness, 'ascend');
        [Rg1, Rg2, Rg3] = Gained_Shared_Junior_R1R2R3(indBest);

        [R1, R2, R3] = Gained_Shared_Senior_R1R2R3(indBest);
        R01 = 1:pop_size;
        Gained_Shared_Junior = zeros(pop_size, dim);
        ind1 = fitness(R01) > fitness(Rg3);
        Kr = 0.95;
        if (sum(ind1) > 0)
            if (pop(Rg1(ind1), :) == pop(Rg2(ind1), :))
                Gained_Shared_Junior(ind1, :) = pop(Rg3(ind1), :);
            else
                Gained_Shared_Junior(ind1, :) = pop(Rg1(ind1), :);
            end
        end

        ind1 = ~ind1;
        if (sum(ind1) > 0)
            if (pop(Rg1(ind1), :) ~= pop(Rg2(ind1), :) == pop(Rg3(ind1), :))
                Gained_Shared_Junior(ind1, :) = pop(Rg1(ind1), :);
            else
                Gained_Shared_Junior(ind1, :) = pop(ind1, :);
            end
        end

        R0 = 1:pop_size;
        Gained_Shared_Senior = zeros(pop_size, dim);
        ind = fitness(R0) > fitness(R2);
        if (sum(ind) > 0)
            if (pop(R1(ind), :) == pop(R3(ind), :))
                Gained_Shared_Senior(ind, :) = pop(R2(ind), :);
            else
                Gained_Shared_Senior(ind, :) = pop(R1(ind), :);
            end
        end

        ind = ~ind;
        if (sum(ind) > 0)
            if (pop(R1(ind), :) ~= pop(R3(ind), :) == pop(R2(ind), :))
                Gained_Shared_Senior(ind, :) = pop(R1(ind), :);
            else
                Gained_Shared_Senior(ind, :) = pop(ind, :);
            end
        end

        Gained_Shared_Junior = boundConstraint(Gained_Shared_Junior, pop, lu);
        Gained_Shared_Senior = boundConstraint(Gained_Shared_Senior, pop, lu);

        D_Gained_Shared_Junior_mask = rand(pop_size, dim) <= (D_Gained_Shared_Junior(:, ones(1, dim)) ./ dim);
        D_Gained_Shared_Senior_mask = ~D_Gained_Shared_Junior_mask;

        D_Gained_Shared_Junior_rand_mask = rand(pop_size, dim) <= Kr * ones(pop_size, dim);
        D_Gained_Shared_Junior_mask = and(D_Gained_Shared_Junior_mask, D_Gained_Shared_Junior_rand_mask);

        D_Gained_Shared_Senior_rand_mask = rand(pop_size, dim) <= Kr * ones(pop_size, dim);
        D_Gained_Shared_Senior_mask = and(D_Gained_Shared_Senior_mask, D_Gained_Shared_Senior_rand_mask);
        ui = pop;

        ui(D_Gained_Shared_Junior_mask) = Gained_Shared_Junior(D_Gained_Shared_Junior_mask);
        ui(D_Gained_Shared_Senior_mask) = Gained_Shared_Senior(D_Gained_Shared_Senior_mask);

        children_fitness = [];
        for i = 1:pop_size
            children_fitness(i) = feval(fhd, ui(i, :));
        end
        children_fitness = children_fitness';

        for i = 1:pop_size
            nfes = nfes + 1;
            if children_fitness(i) < bsf_fit_var
                bsf_fit_var = children_fitness(i);
                bsf_solution = ui(i, :);
            end
        end

        [fitness, Child_is_better_index] = min([fitness, children_fitness], [], 2);

        popold = round(pop);
        popold(Child_is_better_index == 2, :) = ui(Child_is_better_index == 2, :);

        convergence_curve(end + 1) = bsf_fit_var;

        fprintf('NFES:%d, BGSK Best Cost:%f\n', nfes, bsf_fit_var)
    end

    fprintf('===BGSK===\n');
    Time = toc;
    Best_X = bsf_solution;
    Best_Score = bsf_fit_var;
end
