function [Best_X, Best_Score, convergence_curve] = BDE_S(pop_size, dim, iter_max, fhd)
% BDE_S  Binary differential evolution with an S-shaped transfer function.
%
% The DE/rand/1/bin search, continuous domain, and control parameters follow
% the Taper-based BDE implementation used in the paper. The transfer function
% is replaced by the standard S1 sigmoid probability:
%   S1(y) = 1 / (1 + exp(-y)),
% and a binary dimension is set to one with probability S1(y).

    if nargin < 4 || isempty(fhd)
        error('BDE_S: 需要传入适应度句柄 fhd');
    end

    A = 5.0;
    F_S = 0.5;
    CR = 0.3;

    Y = -A + 2*A*rand(pop_size, dim);
    X = double(rand(pop_size, dim) < sigmoid(Y));

    Fit = zeros(pop_size, 1);
    for i = 1:pop_size
        Fit(i) = fhd(X(i, :));
    end

    [Best_Score, gIdx] = min(Fit);
    Best_X = X(gIdx, :);
    convergence_curve = zeros(1, iter_max);

    for t = 1:iter_max
        for i = 1:pop_size
            candidates = setdiff(1:pop_size, i);
            idx = candidates(randperm(numel(candidates), 3));
            Z = Y(idx(1), :) + F_S * (Y(idx(2), :) - Y(idx(3), :));
            Z = max(-A, min(A, Z));

            jrand = randi(dim);
            mask = rand(1, dim) < CR;
            mask(jrand) = true;
            Z = mask .* Z + (~mask) .* Y(i, :);

            U = double(rand(1, dim) < sigmoid(Z));
            fU = fhd(U);

            if fU < Fit(i)
                Y(i, :) = Z;
                X(i, :) = U;
                Fit(i) = fU;

                if fU < Best_Score
                    Best_Score = fU;
                    Best_X = U;
                end
            end
        end

        convergence_curve(t) = Best_Score;
        fprintf('BDE_S Iteration %d/%d: Best Fitness = %.8f\n', ...
            t, iter_max, Best_Score);
    end
end

function s = sigmoid(x)
    s = 1 ./ (1 + exp(-x));
end
