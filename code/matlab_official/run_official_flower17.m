%% run_official_flower17.m
% 直接调用作者公开的 MATLAB 代码 (SimpleMKKMcodes) 在 Flower17 上复现论文结果,
% 用于与我们的 Python 实现交叉验证. 运行方式:
%   cd code/matlab_official
%   matlab -batch "run_official_flower17"
warning off;
code_dir = fileparts(mfilename('fullpath'));
addpath(genpath(code_dir));
addpath(fullfile(code_dir, 'shim'), '-begin');   % randsample 替代实现(本机无 Statistics Toolbox)
data_file = fullfile(code_dir, '..', 'flower17_Kmatrix.mat');
load(data_file, 'KH', 'Y');

Y = Y(:);
numclass = length(unique(Y));
numker = size(KH, 3);
num = size(KH, 1);
fprintf('Flower17: n=%d, kernels=%d, classes=%d\n', num, numker, numclass);

% ---- 与 Demo_of_SimpleMKKM.m 完全相同的预处理与参数 ----
KH = kcenter(KH);
KH = knorm(KH);
options.seuildiffsigma      = 1e-5;
options.goldensearch_deltmax = 1e-3;
options.numericalprecision  = 1e-16;
options.firstbasevariable   = 'first';
options.nbitermax           = 500;
options.seuil                = 0;
options.seuilitermax        = 10;
options.miniter             = 0;
options.threshold           = 1e-4;

%% ---- 对照 1: MKKM (作者仓库中的 mkkmeans_train) ----
tic;
[H0, theta0, obj0] = mkkmeans_train(KH, numclass);
t_mkkm = toc;
[rm0, rs0] = myNMIACCV2(H0, Y, numclass);
fprintf('\n[MKKM]      ACC %.2f +- %.2f | NMI %.2f +- %.2f | Purity %.2f +- %.2f | ARI %.2f +- %.2f\n', ...
    100*rm0(1), 100*rs0(1), 100*rm0(2), 100*rs0(2), 100*rm0(3), 100*rs0(3), 100*rm0(4), 100*rs0(4));
fprintf('[MKKM]      time %.2f s, iter=%d\n', t_mkkm, numel(obj0));

%% ---- 本文方法: SimpleMKKM ----
tic;
[H_normalized, Sigma, obj] = simpleMKKM(KH, numclass, options);
t_smkk = toc;
[res_mean, res_std] = myNMIACCV2(H_normalized, Y, numclass);
fprintf('\n[SimpleMKKM] ACC %.2f +- %.2f | NMI %.2f +- %.2f | Purity %.2f +- %.2f | ARI %.2f +- %.2f\n', ...
    100*res_mean(1), 100*res_std(1), 100*res_mean(2), 100*res_std(2), 100*res_mean(3), 100*res_std(3), 100*res_mean(4), 100*res_std(4));
fprintf('[SimpleMKKM] time %.2f s, iterations=%d\n', t_smkk, numel(obj));
fprintf('[SimpleMKKM] Sigma: '); fprintf('%.4f ', Sigma); fprintf('\n');
fprintf('[SimpleMKKM] Objective: '); fprintf('%.3f ', obj); fprintf('\n');

save(fullfile(code_dir, 'official_result_flower17.mat'), ...
     'Sigma', 'obj', 'res_mean', 'res_std', 't_smkk', 'theta0', 'rm0', 'rs0', 't_mkkm');
fprintf('\nsaved official_result_flower17.mat\n');