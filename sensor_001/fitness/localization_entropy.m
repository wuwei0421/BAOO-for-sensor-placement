function Hn = localization_entropy(X, pre)
% localization_entropy  归一化定位熵 Ĥ_loc ∈ [0,1]
%
% 用测试样本 Rt 作观测、指纹库 St 作参照:对每个泄漏程度 l,
%   o_i = Rt(i, 𝒮, l) 为观测,其与各候选节点 k 的库模式 a_k = St(k, 𝒮, l) 的
%   余弦相似度经 softmax 得到候选节点上的后验分布 p_i(k),取其熵;
% 再对所有泄漏程度取平均、除以 log N 归一化。
% 熵越小 → 定位越确定。
%
% 输入: X 为 1×N 或 n_pop×N 的 0/1 解;pre 为 entropy_precompute 的输出
% 输出: Hn 为 n_pop×1;空集或退化时取 1(最不确定)

    St = pre.St;  Rt = pre.Rt;  N = pre.N;  tau = pre.tau;
    nlvl = size(Rt, 3);
    if isvector(X)
        X = X(:).';
    end
    n_pop = size(X, 1);
    Hn = ones(n_pop, 1);

    for r = 1:n_pop
        sel = find(X(r, :) == 1);
        n = numel(sel);
        if n == 0
            Hn(r) = 1;
            continue;
        end

        A  = St(:, sel);                 % [N x n] 库模式
        An = A ./ (vecnorm(A, 2, 2) + 1e-12);

        Htot = 0;
        for l = 1:nlvl
            O  = Rt(:, sel, l);          % [N x n] 观测
            On = O ./ (vecnorm(O, 2, 2) + 1e-12);
            C  = On * An.';              % [N x N] 余弦相似度
            Ssim = (C + 1) / 2;          % → [0,1]

            Z = Ssim / tau;
            Z = Z - max(Z, [], 2);
            P = exp(Z);
            P = P ./ sum(P, 2);
            P(P < 1e-12) = 1e-12;
            Htot = Htot + mean(-sum(P .* log(P), 2));
        end
        Hn(r) = (Htot / nlvl) / pre.logN;
    end
end
