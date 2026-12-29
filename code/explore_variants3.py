"""explore_variants3.py — 对共识核 K_gamma 做后处理变换 (Flower17)."""
import os
import numpy as np

from simplemkk import kernel_kmeans_eig, combine_kernels, knorm, kcenter
from evaluation import evaluate_embedding
from datasets import load_flower17

HERE = os.path.dirname(os.path.abspath(__file__))
RES = os.path.join(HERE, '..', 'results')
KH, Y = load_flower17(os.path.join(HERE, 'flower17_Kmatrix.mat'))
k = 17
KHc = knorm(kcenter(KH))
z = np.load(os.path.join(RES, 'flower17_cache.npz'))
sigma, H = z['sigma'], z['H']
K = combine_kernels(KHc, sigma)

def rep(name, Kx):
    Hx, ob = kernel_kmeans_eig(Kx, k)
    mean, std, _ = evaluate_embedding(Hx, Y, k, n_repeats=20, base_seed=0)
    print(f'{name:40s} ACC {100*mean["ACC"]:5.2f}±{100*std["ACC"]:4.2f}  NMI {100*mean["NMI"]:5.2f}  Pur {100*mean["Purity"]:5.2f}  ARI {100*mean["ARI"]:5.2f}')

rep('K_gamma (baseline)', K)

# (a) Hadamard power sharpening + renormalize to unit diagonal
for p in [1.5, 2.0, 3.0]:
    Kp = np.abs(K) ** p
    d = np.sqrt(np.diag(Kp))
    rep(f'Hadamard power p={p}', Kp / np.outer(d, d))

# (b) kNN sparsification (keep top-s entries per row, symmetrize, renormalize)
def knn_sparsify(K, s):
    n = K.shape[0]
    A = K.copy()
    # 对角线置 -inf 避免选中自身
    np.fill_diagonal(A, -np.inf)
    idx = np.argpartition(-A, s, axis=1)[:, :s]
    M = np.zeros_like(K)
    rows = np.repeat(np.arange(n), s)
    M[rows, idx.ravel()] = 1.0
    M = np.maximum(M, M.T)
    Ks = K * M
    d = np.sqrt(np.maximum(np.diag(Ks), 1e-12))
    return Ks / np.outer(d, d)

for s in [10, 20, 40, 80]:
    rep(f'kNN sparsify s={s}', knn_sparsify(K, s))

# (c) matrix power / diffusion: K^2 normalized
K2 = K @ K
d = np.sqrt(np.diag(K2))
rep('K^2 normalized', K2 / np.outer(d, d))
K3 = K2 @ K
d = np.sqrt(np.diag(K3))
rep('K^3 normalized', K3 / np.outer(d, d))

# (d) diffusion maps style: D^-1 K, symmetrized power
deg = K.sum(1)
P = K / np.sqrt(np.outer(deg, deg))
for t in [2, 3]:
    Pt = np.linalg.matrix_power(P, t)
    rep(f't-step diffusion (P^{t})', Pt)