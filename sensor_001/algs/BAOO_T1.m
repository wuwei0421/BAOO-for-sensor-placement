function [Best_X, Best_Score, convergence_curve] = BAOO_T1(pop_size, dim, iter_max, fhd)
% BAOO_T1  Taper-shaped 传递函数版本(固定 T1,指数 p = 1/2)
%
% 与 BAOO_T 完全相同,区别只在传递函数固定为 T1:
%   T_1(y) = (|y|/A)^(1/2),   A = 5, T_s = 0.5
%   x = 1 当且仅当 T_s >= T_1(y)   <=>   |y| <= A*T_s^2 = 1.25
%   => 均匀初始化下"取 1"密度 = 25%
%
% 其余(三种 AOO 行为、连续域 [-A,A]、确定性二值化、贪婪选择)与原实现一致。
% 实现上直接调用 BAOO_T 并把 tfIdx 固定为 1,以保证与原实现逐行一致、避免复制笔误。
%
% 参考文献:
%   He, Y., Zhang, F., Mirjalili, S., Zhang, T. (2022). Novel binary DE based on
%   Taper-shaped transfer functions. Swarm and Evolutionary Computation, 69, 101022.

    if nargin < 4 || isempty(fhd)
        error('BAOO_T1: 需要传入适应度句柄 fhd');
    end
    [Best_X, Best_Score, convergence_curve] = BAOO_T(pop_size, dim, iter_max, fhd, 1);
end
