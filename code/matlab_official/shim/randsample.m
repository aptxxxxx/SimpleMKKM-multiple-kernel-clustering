function y = randsample(n, k)
% randsample 的最小替代实现 (无需 Statistics Toolbox):
% 从 1..n 中无放回随机抽取 k 个整数, 返回 k x 1 向量.
[~, idx] = sort(rand(n, 1));
y = idx(1:k);
end