function F = fitness_entropy_abs(X, pre, K, lambda, w)
% fitness_entropy_abs  信息论目标 + 绝对值数量约束
%
%   F = λ1·Hloc + λ2·Red + w·|n − K|
%
% 数量项为绝对值形式(与项目原来 fitness_topo 里 |n−K|·w 一致);
% |n−K| 是整数计数,故即便 w 取 0.5,偏离 1 个也要付 0.5 的代价,
% 相对于 [0,1] 的两个信息项已经很强,会把 n 压到 K 附近。
%
% 输入:
%   X       - 1×N 行向量 或 n_pop×N 矩阵(0/1)
%   pre     - entropy_precompute 的输出
%   K       - 目标传感器数
%   lambda  - [λ1 λ2](默认 [1 1])
%   w       - 数量项权重(默认 0.5,与原来一致)
% 输出:
%   F       - 适应度(n_pop×1,越小越好)

    if nargin < 4 || isempty(lambda)
        lambda = [1 1];
    end
    if nargin < 5 || isempty(w)
        w = 0.5;
    end
    if isvector(X)
        X = X(:).';
    end

    Hl = localization_entropy(X, pre);
    Rd = redundancy(X, pre);
    n  = sum(X ~= 0, 2);

    F = lambda(1) * Hl + lambda(2) * Rd + w * abs(n - K);
end
