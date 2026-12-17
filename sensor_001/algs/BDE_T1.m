function [Best_X, Best_Score, convergence_curve] = BDE_T1(pop_size, dim, iter_max, fhd)
% BDE_T1  Binary DE with Taper-shaped transfer function, 固定 T1(p = 1/2)
%
% 与 BDE 完全相同,区别只在传递函数固定为 T1:
%   T_1(y) = (|y|/A)^(1/2),   A = 5, T_s = 0.5
%   x = 1 当且仅当 T_s >= T_1(y)   <=>   |y| <= A*T_s^2 = 1.25
%   => 均匀初始化下"取 1"密度 = 25%
%
% 注意:原 BDE 的默认 tfIdx = 2(代码里注释误写为 T4),本文件显式使用 T1。
% 实现上直接调用 BDE 并传 tfIdx = 1,保证与原实现逐行一致。
%
% 参考文献:
%   He, Y., Zhang, F., Mirjalili, S., Zhang, T. (2022). Novel binary DE based on
%   Taper-shaped transfer functions. Swarm and Evolutionary Computation, 69, 101022.

    if nargin < 4 || isempty(fhd)
        error('BDE_T1: 需要传入适应度句柄 fhd');
    end
    [Best_X, Best_Score, convergence_curve] = BDE(pop_size, dim, iter_max, fhd, 1);
end
