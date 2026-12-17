function [x,f,curve] = BAOO_wo_Roll(N,Dim,MaxIter,fh)
    [x,f,curve] = BAOO_ablation(N,Dim,MaxIter,fh,'no_roll');
end
