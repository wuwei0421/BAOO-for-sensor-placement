function [Best_X,Best_Score,curve] = BAOO_ablation(pop_size,dim,iter_max,fhd,mode)
% One-mechanism removal from sensor_001/algs/my_BAOO.m.
% mode: no_flip, no_roll, no_eject, or no_greedy.
    valid = {'no_flip','no_roll','no_eject','no_greedy'};
    assert(any(strcmp(mode,valid)), 'Unknown ablation mode');
    X = randi([0 1],pop_size,dim);
    Pop_Fit = inf(pop_size,1);
    Best_Score = inf;
    Best_X = zeros(1,dim);
    for i = 1:pop_size
        Pop_Fit(i) = fhd(X(i,:));
        if Pop_Fit(i) < Best_Score
            Best_Score = Pop_Fit(i);
            Best_X = X(i,:);
        end
    end
    curve = zeros(1,iter_max);
    for t = 1:iter_max
        c = (1-t/iter_max)^3;
        X_mean = double(mean(X,1)>=0.5);
        X_new = X;
        for i = 1:pop_size
            if strcmp(mode,'no_flip')
                % Only the two fixed-cardinality swap operators remain.
                if rand > 0.5
                    R = max(1,round(0.2*dim*(1-t/iter_max)));
                    X_new(i,:) = local_swap(Best_X,R);
                else
                    X_new(i,:) = global_swap(Best_X);
                end
                continue;
            end
            r_behavior = rand;
            if r_behavior > 0.5
                r_ref = rand;
                if r_ref < 1/3
                    X_ref = X_mean;
                elseif r_ref < 2/3
                    X_ref = Best_X;
                else
                    X_ref = X(i,:);
                end
                X_new(i,:) = conditional_flip(X(i,:),X_ref,c);
            elseif strcmp(mode,'no_roll')
                X_new(i,:) = global_swap(Best_X);
            elseif strcmp(mode,'no_eject')
                R = max(1,round(0.2*dim*(1-t/iter_max)));
                X_new(i,:) = local_swap(Best_X,R);
            else
                if rand > 0.5
                    R = max(1,round(0.2*dim*(1-t/iter_max)));
                    X_new(i,:) = local_swap(Best_X,R);
                else
                    X_new(i,:) = global_swap(Best_X);
                end
            end
        end
        for i = 1:pop_size
            candidateFit = fhd(X_new(i,:));
            if strcmp(mode,'no_greedy') || candidateFit < Pop_Fit(i)
                X(i,:) = X_new(i,:);
                Pop_Fit(i) = candidateFit;
            end
            % Keep the best-ever layout, as in the full BAOO.
            if Pop_Fit(i) < Best_Score
                Best_Score = Pop_Fit(i);
                Best_X = X(i,:);
            end
        end
        curve(t) = Best_Score;
    end
end

function X_new = conditional_flip(X,X_ref,p_flip)
    X_new = X;
    diff_idx = find(X~=X_ref);
    if isempty(diff_idx)
        flip_idx = find(rand(1,numel(X))<p_flip);
    else
        flip_idx = diff_idx(rand(size(diff_idx))<p_flip);
    end
    X_new(flip_idx) = 1-X_new(flip_idx);
end

function X_new = local_swap(Best_X,R)
    X_new = Best_X;
    best_ones = find(Best_X==1);
    for k = 1:numel(best_ones)
        j = best_ones(k);
        lo = max(1,j-R); hi = min(numel(X_new),j+R);
        cand = setdiff(lo:hi,j);
        cand0 = cand(X_new(cand)==0);
        if ~isempty(cand0)
            p = cand0(randi(numel(cand0)));
            X_new(j)=0; X_new(p)=1;
        end
    end
end

function X_new = global_swap(Best_X)
    X_new = Best_X;
    best_ones = find(Best_X==1);
    for k = 1:numel(best_ones)
        zero_pool = find(X_new==0);
        if isempty(zero_pool); break; end
        p = zero_pool(randi(numel(zero_pool)));
        X_new(best_ones(k))=0; X_new(p)=1;
    end
end
