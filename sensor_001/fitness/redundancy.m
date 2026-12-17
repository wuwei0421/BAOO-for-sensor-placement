function Rd = redundancy(X, pre)
% redundancy  信息重复(冗余)项 Red ∈ [0,1]
%
% 把每个选中传感器的响应记录 ρ_j = S(:,j,t)(对全部模拟漏损事件的反应)
% 看成一条"观察记录",两两用归一化互信息 NMI 度量相似度:
%   完全相同 → 1(彻底冗余);完全独立 → 0(完全互补)。
% 对所有选中传感器两两配对取平均即 Red。
%
% 输入:
%   X   - 布点解,1×N 行向量 或 n_pop×N 矩阵(0/1)
%   pre - entropy_precompute 的输出(含预计算的 NMI 矩阵)
% 输出:
%   Rd  - 冗余项(n_pop×1);选中数 < 2 时定义为 0

    M = pre.NMI;
    if isvector(X)
        X = X(:).';
    end
    n_pop = size(X, 1);
    Rd = zeros(n_pop, 1);

    for r = 1:n_pop
        sel = find(X(r, :) == 1);
        n = numel(sel);
        if n < 2
            Rd(r) = 0;
            continue;
        end
        sub = M(sel, sel);
        % 全部有序对之和,减去对角(n 个 1),再除以 n(n-1) → 两两平均
        Rd(r) = (sum(sub(:)) - n) / (n * (n - 1));
    end
    Rd = min(1, max(0, Rd));
end
