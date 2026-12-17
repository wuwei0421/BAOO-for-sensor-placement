function [x,f,curve] = BAOO_wo_Eject(N,Dim,MaxIter,fh)
    [x,f,curve] = BAOO_ablation(N,Dim,MaxIter,fh,'no_eject');
end
