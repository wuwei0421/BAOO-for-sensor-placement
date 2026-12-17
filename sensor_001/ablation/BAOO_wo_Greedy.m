function [x,f,curve] = BAOO_wo_Greedy(N,Dim,MaxIter,fh)
    [x,f,curve] = BAOO_ablation(N,Dim,MaxIter,fh,'no_greedy');
end
