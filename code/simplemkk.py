"""
simplemkk.py
============
SimpleMKKM (Simple Multiple Kernel K-means) 的 Python 实现。
对应论文: Xinwang Liu, SimpleMKKM: Simple Multiple Kernel K-means,
IEEE TPAMI, 2023, 45(4): 5174-5186 (arXiv:2005.04975).

本文件逐行对照作者公开的 MATLAB 代码 (simpleMKKM.m / simpleMKKMupdate.m /
simpleMKKMGrad.m / costSimpleMKKM.m / kcenter.m / knorm.m) 编写,
仅在工程细节上做了 numpy 向量化, 数学流程与原文一致。
"""
import numpy as np


# ----------------------------------------------------------------------------
# 1. 预处理: 核矩阵中心化 + 归一化 (对应 kcenter.m, knorm.m)
# ----------------------------------------------------------------------------
def kcenter(KH):
    """对每一个基核矩阵做中心化: K <- (I - 11^T/n) K (I - 11^T/n)."""
    KH = np.array(KH, dtype=np.float64, copy=True)
    n = KH.shape[0]
    m = KH.shape[2]
    for p in range(m):
        K = KH[:, :, p]
        row_mean = K.sum(axis=0) / n          # D
        total_mean = row_mean.sum() / n       # E
        K = K - row_mean[None, :] - row_mean[:, None] + total_mean
        K = 0.5 * (K + K.T)
        KH[:, :, p] = K + 1e-12 * np.eye(n)   # 与 MATLAB 代码一致, 防止数值奇异
    return KH


def knorm(KH):
    """核归一化: K_ij <- K_ij / sqrt(K_ii * K_jj), 使每个核对角线为 1."""
    KH = np.array(KH, dtype=np.float64, copy=True)
    m = KH.shape[2]
    for p in range(m):
        d = np.sqrt(np.diag(KH[:, :, p]))
        KH[:, :, p] = KH[:, :, p] / np.outer(d, d)
    return KH


def combine_kernels(KH, sigma):
    """组合核 K_gamma = sum_p sigma_p^2 K_p (论文式(4))."""
    w = sigma ** 2
    return np.tensordot(KH, w, axes=([2], [0]))


# ----------------------------------------------------------------------------
# 2. 给定 gamma 求 H: 核 k-means 的全局最优解 (mykernelkmeans.m)
# ----------------------------------------------------------------------------
def kernel_kmeans_eig(K, k):
    """max_H Tr(K H H^T) s.t. H^T H = I_k  ->  K 最大的 k 个特征向量.
    目标值 = 最大的 k 个特征值之和 (Ky Fan 定理).
    说明: 与作者 MATLAB 代码中的 eigs(K, k, 'LA') 一致, 只需最大的 k 个特征对,
    因此用带区间约束的 LAPACK evr 驱动 (等价于截断特征分解), 结果与全特征分解完全相同."""
    K = 0.5 * (K + K.T)
    n = K.shape[0]
    try:
        import scipy.linalg as sla
        vals, vecs = sla.eigh(K, subset_by_index=[n - k, n - 1], driver='evr')
    except Exception:
        vals, vecs = np.linalg.eigh(K)
        vals, vecs = vals[-k:], vecs[:, -k:]
    H = vecs                                # n x k
    obj = float(np.sum(vals))
    return H, obj


def objective(KH, sigma, k):
    K = combine_kernels(KH, sigma)
    H, obj = kernel_kmeans_eig(K, k)
    return H, obj


def gradient(KH, H, sigma):
    """定理 1: dJ/dgamma_p = 2 gamma_p Tr(K_p H H^T)."""
    m = KH.shape[2]
    KHt = KH.transpose(2, 0, 1).reshape(m, -1)     # (m, n*n)
    HH = (H @ H.T).ravel()
    return 2.0 * sigma * (KHt @ HH)


# ----------------------------------------------------------------------------
# 3. 约简梯度下降的一步更新 (simpleMKKMupdate.m 的移植)
# ----------------------------------------------------------------------------
def _cost(KH, step, desc, sigma, k, solver=None):
    s = sigma + step * desc
    K = combine_kernels(KH, s)
    if solver is None:
        H, obj = kernel_kmeans_eig(K, k)
    else:
        H, obj = solver(K, k)
    return obj, H


def simplemkk_update(KH, sigma, grad, cost_old, k,
                     numerical_precision=1e-16,
                     goldensearch_deltamax=1e-3,
                     goldensearchmax=1e-8,
                     max_step=0.1,
                     eig_solver=None):
    """返回 (sigma_new, H, cost_new, n_eig)。n_eig 记录本步特征分解次数(算复杂度用)."""
    gold = (np.sqrt(5.0) + 1.0) / 2.0
    solver = eig_solver
    sigma_new = sigma.copy()
    norm_grad = np.sqrt(grad @ grad)
    if norm_grad < 1e-30:
        if eig_solver is None:
            H, obj = objective(KH, sigma_new, k)
        else:
            H, obj = eig_solver(combine_kernels(KH, sigma_new), k)
        return sigma_new, H, obj, 1
    grad = grad / norm_grad
    n_eig = 0

    # ---- 约简梯度 + 下降方向 (论文式(7)(8)(9)) ----
    coord = int(np.argmax(sigma_new))              # 取 gamma 最大分量为基变量 u
    grad = grad - grad[coord]
    desc = -grad * ((sigma_new > 0) | (grad < 0))
    desc[coord] = -desc.sum()                      # 保证 sum(desc)=0 (等式约束)
    others = np.ones(len(sigma_new), dtype=bool)
    others[coord] = False

    stepmin, costmin, costmax = 0.0, cost_old, 0.0
    ind = np.where(desc < 0)[0]
    if ind.size == 0:
        return sigma_new, None, cost_old, n_eig
    stepmax = float(np.min(-sigma_new[ind] / desc[ind]))   # 不破坏非负性
    deltmax = stepmax
    stepmax = min(stepmax, max_step)

    # ---- 投影梯度: 沿下降方向尽量走, 直到目标不再下降 ----
    Hstar = None
    while costmax < costmin:
        costmax, Hstar = _cost(KH, stepmax, desc, sigma_new, k, solver)
        n_eig += 1
        if costmax < costmin:
            costmin = costmax
            sigma_new = sigma_new + stepmax * desc
            sigma_new[sigma_new < numerical_precision] = 0.0   # 数值清理
            sigma_new = sigma_new / sigma_new.sum()
            desc = desc * ((sigma_new > numerical_precision) | (desc > 0))
            desc[coord] = -desc[others].sum()
            ind = np.where(desc < 0)[0]
            if ind.size > 0:
                stepmax = float(np.min(-sigma_new[ind] / desc[ind]))
                deltmax = stepmax
                costmax = 0.0
            else:
                stepmax = 0.0
                deltmax = 0.0

    # ---- 黄金分割线搜索 ----
    Step = [stepmin, stepmax]
    Cost = [costmin, costmax]
    coord_min = int(np.argmin(Cost))
    while (stepmax - stepmin) > goldensearch_deltamax * abs(deltmax) and stepmax > np.finfo(float).eps:
        stepmedr = stepmin + (stepmax - stepmin) / gold
        stepmedl = stepmin + (stepmedr - stepmin) / gold
        costmedr, Hstarr = _cost(KH, stepmedr, desc, sigma_new, k, solver)
        costmedl, Hstarl = _cost(KH, stepmedl, desc, sigma_new, k, solver)
        n_eig += 2
        Step = [stepmin, stepmedl, stepmedr, stepmax]
        Cost = [costmin, costmedl, costmedr, costmax]
        coord_min = int(np.argmin(Cost))
        if coord_min == 0:
            stepmax, costmax, Hstar = stepmedl, costmedl, Hstarl
        elif coord_min == 1:
            stepmax, costmax, Hstar = stepmedr, costmedr, Hstarr
        elif coord_min == 2:
            stepmin, costmin, Hstar = stepmedl, costmedl, Hstarl
        else:
            stepmin, costmin, Hstar = stepmedr, costmedr, Hstarr

    cost_new = Cost[coord_min]
    step = Step[coord_min]
    if cost_new < cost_old:
        sigma_new = sigma_new + step * desc
    return sigma_new, Hstar, cost_new, n_eig


# ----------------------------------------------------------------------------
# 4. 主算法 (Algorithm 1)
# ----------------------------------------------------------------------------
def simplemkk(KH, k, tol=1e-5, max_iter=500, verbose=False):
    """SimpleMKKM.

    返回 dict: sigma(核权重), H(嵌入), obj(每轮目标值), n_eig(总特征分解次数), time
    """
    import time
    t0 = time.time()
    m = KH.shape[2]
    sigma = np.ones(m) / m                       # 初始化 gamma_p = 1/m
    H, obj0 = objective(KH, sigma, k)
    obj_hist = [obj0]
    n_eig = 1
    grad = gradient(KH, H, sigma)

    it = 0
    while it < max_iter:
        it += 1
        sigma_old = sigma.copy()
        sigma, H, cost, ne = simplemkk_update(KH, sigma_old, grad, obj_hist[-1], k)
        n_eig += ne
        if H is None:                            # 无可行下降方向
            H, cost = objective(KH, sigma, k)
            n_eig += 1
        obj_hist.append(cost)
        grad = gradient(KH, H, sigma)
        if verbose:
            print(f"  iter {it:3d}: obj={cost:.4f}  max|dSigma|={np.max(np.abs(sigma-sigma_old)):.2e}")
        if np.max(np.abs(sigma - sigma_old)) < tol:
            break
    # 最终 H 用收敛后的 sigma 重新精确计算一次
    H, obj_final = objective(KH, sigma, k)
    n_eig += 1
    return dict(sigma=sigma, H=H, obj=obj_hist, obj_final=obj_final,
                n_iter=it, n_eig=n_eig, time=time.time() - t0)