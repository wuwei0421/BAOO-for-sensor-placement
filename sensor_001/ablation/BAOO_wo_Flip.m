function [x,f,curve] = BAOO_wo_Flip(N,Dim,MaxIter,fh)
    [x,f,curve] = BAOO_ablation(N,Dim,MaxIter,fh,'no_flip');
end
