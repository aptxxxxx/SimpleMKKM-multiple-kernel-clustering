"""explore_variants.py — 在 Flower17 上快速比较若干改进候选 (使用缓存的 SimpleMKKM 解)."""
import os, json, time
import numpy as np
from scipy.cluster.hierarchy import linkage, fcluster
from scipy.spatial.distance import squareform
from scipy.optimize import linear_sum_assignment

from simplemkk import kcenter, knorm, simplemkk, kernel_kmeans_eig, combine_kernels
from evaluation import evaluate_embedding, all_metrics, embedding_to_labels, cluster_acc, nmi_score, purity_score
from datasets import load_flower17

HERE = os.path.dirname(os.path.abspath(__file__))
RES = os.path.join(HERE, '..', 'results')
KH, Y = load_flower17(os.path.join(HERE, 'flower17_Kmatrix.mat'))
k = 17
KHc = knorm(kcenter(KH))
m = KHc.shape[2]

cache = os.path.join(RES, 'flower17_cache.npz')
if os.path.exists(cache):
    z = np.load(cache)
    sigma, H, obj = z['sigma'], z['H'], z['obj']
else:
    out = simplemkk(KHc, k, tol=1e-5, verbose=False)
    sigma, H, obj = out['sigma'], out['H'], np.array(out['obj'])
    np.savez(cache, sigma=sigma, H=H, obj=obj)
print('sigma', np.round(sigma, 4))

def rep(name, labels_list_eval=None, H=None, seed=0, n_repeats=20):
    mean, std, _ = evaluate_embedding(H, Y, k, n_repeats=n_repeats, base_seed=seed)
    print(f'{name:34s} ACC {100*mean["ACC"]:5.2f}±{100*std["ACC"]:4.2f}  NMI {100*mean["NMI"]:5.2f}  Pur {100*mean["Purity"]:5.2f}  ARI {100*mean["ARI"]:5.2f}')
    return mean, std

print('--- V0 baseline ---')
rep('V0 SimpleMKKM', H=H)

print('--- V1 kernel weight sharpening (post-hoc) ---')
for tau in [0.5, 1.5, 2.0, 3.0]:
    w = (sigma ** 2) ** tau
    w = w / w.sum()
    Kt = np.tensordot(KHc, w, axes=([2], [0]))
    Ht, ob = kernel_kmeans_eig(Kt, k)
    rep(f'V1 sharpening tau={tau}', H=Ht)

print('--- V3 pseudo-label kernel re-alignment (1 step) ---')
lab, _ = embedding_to_labels(H, k, seed=0)
Z = np.eye(k)[lab]
YY = Z @ Z.T
KHt = KHc.transpose(2, 0, 1).reshape(m, -1)
a = KHt @ YY.ravel()                     # <K_p, YY>
print(' alignment a =', np.round(a, 1))
for power in [1.0, 2.0]:
    g = np.maximum(a, 0) ** power
    g = g / g.sum()
    Kt = np.tensordot(KHc, g ** 2, axes=([2], [0]))
    Ht, ob = kernel_kmeans_eig(Kt, k)
    rep(f'V3 realign power={power}', H=Ht)
    print('   g=', np.round(g, 4))