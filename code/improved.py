"""
improved.py
===========
本文对 SimpleMKKM 的改进 (Fast-SimpleMKKM, 简称 F-SimpleMKKM), 包含三个部分:

  (1) 随机化截断特征分解 (Randomized top-k eigensolver, RSVD):
      原算法每一步目标函数评估都要对 n x n 矩阵做特征分解 (O(n^3)).
      这里用 Halko-Martinsson-Tropp 的随机子空间迭代求最大的 k 个特征对:
          Omega ~ N(0,1)^{n x (k+l)},  Y = (K K)^q K Omega,  QR 分解得 Q,
          在低维空间 B = Q^T K Q 上做小规模特征分解.
      复杂度 O(n^2 (k+l) q), 且使用固定随机种子(公共随机数), 保证同一 K 的结果可复现.

  (2) 自适应早停 (adaptive stopping):
      原实现以 max_p |gamma_p^{t} - gamma_p^{t-1}| < 1e-5 为停止条件, 但目标函数
      J(gamma) 在十轮左右已几乎不变. 改为 |J_t - J_{t-1}| / |J_{t-1}| < eps_rel, 减少冗余迭代.

  (3) 目标引导的充分重启 (inertia-guided restarts, IGR):
      收敛后得到的嵌入 H 上做 k-means 是非凸问题, 默认 Replicates=10 的随机初始化
      会带来约 ±1.7% 的 ACC 波动. 在嵌入空间做 T 次独立 k-means, 以核 k-means 目标
      (等价于嵌入空间惯性 sum_i ||h_i - mu_{c(i)}||^2) 最小者作为最终划分.
"""
import time
import numpy as np
from sklearn.cluster import KMeans

from simplemkk import (kcenter, knorm, combine_kernels, kernel_kmeans_eig,
                       objective, gradient, simplemkk_update)


# ----------------------------------------------------------------------------
# (1) 随机化截断特征分解
# ----------------------------------------------------------------------------
def rsvd_topk(K, k, oversample=10, n_iter=5, omega=None):
    """返回 (top-k 特征值降序, 对应特征向量 n x k).  K 对称."""
    n = K.shape[0]
    l = min(k + oversample, n)
    if omega is None:
        rng = np.random.default_rng(0)
        omega = rng.standard_normal((n, l))
    Y = K @ omega
    for _ in range(n_iter):
        Y = K @ (K @ Y)                 # 对称矩阵: (K K)^q K Omega
    Q, _ = np.linalg.qr(Y)
    B = Q.T @ (K @ Q)
    B = 0.5 * (B + B.T)
    w, v = np.linalg.eigh(B)
    idx = np.argsort(w)[::-1][:k]
    return w[idx], Q @ v[:, idx]


class RSVDSolver:
    """封装成与 kernel_kmeans_eig 相同的接口, 供 simplemkk_update 调用.
    公共随机数: 所有目标评估使用同一个 Omega, 使目标函数曲线平滑可比."""
    def __init__(self, n, k, oversample=10, n_iter=5, seed=0):
        rng = np.random.default_rng(seed)
        self.omega = rng.standard_normal((n, min(k + oversample, n)))
        self.k = k
        self.oversample = oversample
        self.n_iter = n_iter
        self.count = 0

    def __call__(self, K, k):
        self.count += 1
        w, V = rsvd_topk(K, k, self.oversample, self.n_iter, self.omega)
        return V, float(np.sum(w))


def _cost_solver(KH, step, desc, sigma, k, solver):
    s = sigma + step * desc
    K = combine_kernels(KH, s)
    H, obj = solver(K, k)
    return obj, H


def simplemkk_fast(KH, k, tol=1e-5, max_iter=500, rel_tol=None,
                   use_rsvd=True, oversample=10, n_iter=5, seed=0, verbose=False):
    """Fast-SimpleMKKM 的优化部分. rel_tol 不为 None 时启用自适应早停."""
    t0 = time.time()
    n, _, m = KH.shape
    solver = RSVDSolver(n, k, oversample, n_iter, seed) if use_rsvd else kernel_kmeans_eig
    sigma = np.ones(m) / m
    H, obj0 = solver(combine_kernels(KH, sigma), k)
    obj_hist = [obj0]
    grad = gradient(KH, H, sigma)
    it = 0
    while it < max_iter:
        it += 1
        sigma_old = sigma.copy()
        sigma, H, cost, _ = simplemkk_update(KH, sigma_old, grad, obj_hist[-1], k,
                                             eig_solver=solver)
        if H is None:
            H, cost = solver(combine_kernels(KH, sigma), k)
        obj_hist.append(cost)
        grad = gradient(KH, H, sigma)
        if verbose:
            print(f'  iter {it:3d}: obj={cost:.6f} max|dSigma|={np.max(np.abs(sigma-sigma_old)):.2e}')
        if rel_tol is not None and it >= 2:
            rel = abs(obj_hist[-1] - obj_hist[-2]) / max(abs(obj_hist[-2]), 1e-12)
            if rel < rel_tol:
                break
        if np.max(np.abs(sigma - sigma_old)) < tol:
            break
    H, obj_final = solver(combine_kernels(KH, sigma), k)
    return dict(sigma=sigma, H=H, obj=obj_hist, obj_final=obj_final,
                n_iter=it, time=time.time() - t0, n_eig=solver.count)


# ----------------------------------------------------------------------------
# (3) 目标引导的充分重启
# ----------------------------------------------------------------------------
def extract_labels_igr(H, k, n_restarts=200, seed=0):
    """在行归一化嵌入 H 上做 n_restarts 次 k-means, 取惯性(核 k-means 目标)最小者."""
    Hn = H / np.maximum(np.linalg.norm(H, axis=1, keepdims=True), 1e-12)
    km = KMeans(n_clusters=k, init='random', n_init=n_restarts, max_iter=100,
                random_state=seed, algorithm='lloyd')
    labels = km.fit_predict(Hn)
    return labels, float(km.inertia_)