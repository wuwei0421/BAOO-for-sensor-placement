function pre = entropy_precompute(S, R, target_time, opts)
% entropy_precompute  熵目标中"与解无关"的部分,预先计算一次
%
% 输入:
%   S           - 灵敏度指纹(库),大小 [n_leak x n_sensor x n_time]
%   R           - 测试样本(观测),大小 [n_leak x n_sensor x n_time x n_level]
%   target_time - 单个时间点(单时刻口径)
%   opts        - 可选结构体: .bins 分位数分箱数(默认 5), .tau softmax温度(默认 0.002)
% 输出 pre(供 localization_entropy / redundancy / fitness_entropy 使用):
%   N, St(库,NxN), Rt(观测,NxNxnlvl), logN, NMI(NxN), bins, tau, target_time
%
% 说明:定位熵用"测试样本 R 作观测、指纹库 S 作参照"(与真实定位一致);
%      冗余项用 S 的传感器记录(S(:,j))算两两 NMI。

    if nargin < 4 || isempty(opts)
        opts = struct();
    end
    if ~isfield(opts,'bins') || isempty(opts.bins)
        opts.bins = 5;
    end
    if ~isfield(opts,'tau') || isempty(opts.tau)
        opts.tau = 0.002;
    end

    [n_leak, n_sensor, n_time] = size(S);
    if n_leak ~= n_sensor
        error('entropy_precompute: S 的节点维需为方阵(n_leak == n_sensor)');
    end
    if target_time < 1 || target_time > n_time
        error('entropy_precompute: target_time 越界,有效范围 1..%d', n_time);
    end

    St = double(squeeze(S(:,:,target_time)));            % [N x N] 库
    Rt = double(squeeze(R(:,:,target_time,:)));          % [N x N x nlvl] 观测
    if ndims(Rt) == 2
        Rt = reshape(Rt, [size(Rt,1), size(Rt,2), 1]);
    end
    N  = n_leak;

    pre = struct();
    pre.N           = N;
    pre.St          = St;
    pre.Rt          = Rt;
    pre.logN        = log(N);
    pre.bins        = opts.bins;
    pre.tau         = opts.tau;
    pre.target_time = target_time;

    %% ---- 预计算 N x N 归一化互信息矩阵(传感器记录 ρ_j = St(:,j)) ----
    X = zeros(N, N);
    for j = 1:N
        X(:, j) = quantileBins(St(:, j), opts.bins);
    end
    NMI = eye(N);
    for j = 1:N
        for k = j+1:N
            v = nmiDiscrete(X(:,j), X(:,k), opts.bins);
            NMI(j,k) = v;
            NMI(k,j) = v;
        end
    end
    pre.NMI = NMI;
end

%% ===== 分位数分箱 =====
function bi = quantileBins(v, nbins)
    v = double(v(:));
    edges = quantile(v, linspace(0, 1, nbins + 1));
    edges = unique(edges(:)');
    if numel(edges) < 2
        bi = ones(numel(v), 1);
        return;
    end
    bi = discretize(v, edges);
    bi(isnan(bi)) = 1;
    bi = bi(:);
end

%% ===== 两个离散变量的归一化互信息 NMI ∈ [0,1] =====
function v = nmiDiscrete(x, y, nbins)
    x = x(:); y = y(:);
    n = numel(x);
    idx   = (x - 1) * nbins + y;
    joint = accumarray(idx, 1, [nbins*nbins, 1]) / n;
    px    = accumarray(x,   1, [nbins, 1]) / n;
    py    = accumarray(y,   1, [nbins, 1]) / n;

    Hx = -sum(px(px > 0) .* log(px(px > 0)));
    Hy = -sum(py(py > 0) .* log(py(py > 0)));

    Pxy = reshape(joint, [nbins, nbins]);
    I = 0;
    for a = 1:nbins
        for b = 1:nbins
            p = Pxy(a,b);
            if p > 0
                I = I + p * log(p / (px(a) * py(b)));
            end
        end
    end

    denom = (Hx + Hy) / 2;
    if denom <= 1e-12
        v = 1;
    else
        v = I / denom;
    end
    v = min(1, max(0, v));
end
