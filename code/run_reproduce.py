"""
run_reproduce.py
================
在 Flower17 上复现论文 (SimpleMKKM, TPAMI 2023) 的主要实验:
  1) Avg-KKM: 均匀组合核 + 核 k-means (对照);
  2) MKKM: 交替优化 (对照);
  3) SimpleMKKM: 本文方法.
同时保存目标函数收敛曲线、核权重、运行时间到 results/reproduce_flower17.json.
用法:  python run_reproduce.py
"""
import json
import os
import time
import numpy as np

from simplemkk import kcenter, knorm, simplemkk, kernel_kmeans_eig, combine_kernels
from evaluation import evaluate_embedding

HERE = os.path.dirname(os.path.abspath(__file__))
RES = os.path.join(HERE, '..', 'results')
os.makedirs(RES, exist_ok=True)


def avg_kkm(KH, k):
    """Avg-KKM: 均匀组合核的核 k-means."""
    m = KH.shape[2]
    sigma = np.ones(m) / m
    H, obj = kernel_kmeans_eig(combine_kernels(KH, sigma), k)
    return H, sigma


def mkkm(KH, k, max_iter=60, tol=1e-4, verbose=False):
    """MKKM (Huang et al., 2012): 交替优化 gamma 与 H.
       min_{gamma in Delta} sum_p gamma_p^2 Tr(K_p (I - H H^T))
       给定 H 时闭式解 gamma_p ∝ 1 / Tr(K_p (I - H H^T))."""
    m = KH.shape[2]
    gamma = np.ones(m) / m
    trK = np.array([np.trace(KH[:, :, p]) for p in range(m)])
    n = KH.shape[0]
    for it in range(max_iter):
        K = combine_kernels(KH, gamma)
        H, obj = kernel_kmeans_eig(K, k)
        HH = H @ H.T
        a = np.array([trK[p] - np.sum(KH[:, :, p] * HH) for p in range(m)])
        a = np.maximum(a, 1e-12)
        gamma_new = (1.0 / a) / np.sum(1.0 / a)
        if np.max(np.abs(gamma_new - gamma)) < tol:
            gamma = gamma_new
            break
        gamma = gamma_new
    K = combine_kernels(KH, gamma)
    H, obj = kernel_kmeans_eig(K, k)
    return H, gamma, it + 1


def main(n_repeats=20, seed=0):
    from datasets import load_flower17
    KH, Y = load_flower17(os.path.join(HERE, 'flower17_Kmatrix.mat'))
    n, _, m = KH.shape
    k = int(len(np.unique(Y)))
    print(f'Flower17: n={n}, kernels={m}, classes={k}')

    KHc = kcenter(KH)
    KHc = knorm(KHc)

    results = {}

    # ---- Avg-KKM ----
    t0 = time.time()
    H, sigma = avg_kkm(KHc, k)
    mean, std, _ = evaluate_embedding(H, Y, k, n_repeats=n_repeats, base_seed=seed)
    results['Avg-KKM'] = dict(mean=mean, std=std, time=time.time() - t0)
    print('Avg-KKM     ', {kk: round(v, 2) for kk, v in mean.items()}, {kk: round(v, 2) for kk, v in std.items()})

    # ---- MKKM ----
    t0 = time.time()
    H, gamma_mkkm, nit = mkkm(KHc, k)
    mean, std, _ = evaluate_embedding(H, Y, k, n_repeats=n_repeats, base_seed=seed)
    results['MKKM'] = dict(mean=mean, std=std, time=time.time() - t0, n_iter=int(nit),
                           gamma=gamma_mkkm.tolist())
    print('MKKM        ', {kk: round(v, 2) for kk, v in mean.items()}, {kk: round(v, 2) for kk, v in std.items()})

    # ---- SimpleMKKM ----
    t0 = time.time()
    out = simplemkk(KHc, k, tol=1e-5, max_iter=500, verbose=True)
    mean, std, recs = evaluate_embedding(out['H'], Y, k, n_repeats=n_repeats, base_seed=seed)
    results['SimpleMKKM'] = dict(mean=mean, std=std, time=time.time() - t0,
                                 time_opt=out['time'], n_iter=int(out['n_iter']), n_eig=int(out['n_eig']),
                                 sigma=out['sigma'].tolist(), obj=[float(x) for x in out['obj']],
                                 obj_final=float(out['obj_final']))
    print('SimpleMKKM  ', {kk: round(v, 2) for kk, v in mean.items()}, {kk: round(v, 2) for kk, v in std.items()})
    print('  sigma =', np.round(out['sigma'], 4))
    print('  obj   =', np.round(out['obj'], 3))

    with open(os.path.join(RES, 'reproduce_flower17.json'), 'w', encoding='utf-8') as f:
        json.dump(results, f, ensure_ascii=False, indent=2)
    print('saved ->', os.path.join(RES, 'reproduce_flower17.json'))


if __name__ == '__main__':
    main()