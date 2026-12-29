"""explore_variants4.py — 嵌入 H 的使用方式 (Flower17)."""
import os
import numpy as np
from sklearn.cluster import KMeans

from simplemkk import kernel_kmeans_eig, combine_kernels, knorm, kcenter
from evaluation import all_metrics, evaluate_embedding
from datasets import load_flower17

HERE = os.path.dirname(os.path.abspath(__file__))
RES = os.path.join(HERE, '..', 'results')
KH, Y = load_flower17(os.path.join(HERE, 'flower17_Kmatrix.mat'))
k = 17
KHc = knorm(kcenter(KH))
z = np.load(os.path.join(RES, 'flower17_cache.npz'))
sigma, H = z['sigma'], z['H']
K = combine_kernels(KHc, sigma)
vals, vecs = np.linalg.eigh(0.5 * (K + K.T))
lam = vals[-k:][::-1]; Hfull = vecs[:, -k:][:, ::-1]
print('top-k eigenvalues:', np.round(lam, 3))

def eval_feat(name, F, n_rep=20, norm=True):
    if norm:
        F = F / np.maximum(np.linalg.norm(F, axis=1, keepdims=True), 1e-12)
    accs, nmis, purs, aris = [], [], [], []
    for s in range(n_rep):
        km = KMeans(n_clusters=k, init='random', n_init=10, max_iter=100, random_state=s)
        lab = km.fit_predict(F)
        m = all_metrics(Y, lab)
        accs.append(m['ACC']); nmis.append(m['NMI']); purs.append(m['Purity']); aris.append(m['ARI'])
    print(f'{name:34s} ACC {100*np.mean(accs):5.2f}±{100*np.std(accs):4.2f}  NMI {100*np.mean(nmis):5.2f}  Pur {100*np.mean(purs):5.2f}  ARI {100*np.mean(aris):5.2f}')

eval_feat('row-normalized H (baseline)', Hfull)
eval_feat('H (no row normalization)', Hfull, norm=False)
for alpha in [0.25, 0.5, 1.0]:
    eval_feat(f'H * lambda^{alpha}', Hfull * (lam ** alpha)[None, :])
for alpha in [0.25, 0.5]:
    eval_feat(f'H * lambda^{alpha} (no rownorm)', Hfull * (lam ** alpha)[None, :], norm=False)
# projection matrix rows P = H H^T
P = Hfull @ Hfull.T
eval_feat('rows of P=HH^T', P)
# column-centered eigenspace (remove mean of rows)
Hc = Hfull - Hfull.mean(0, keepdims=True)
eval_feat('H - mean(H)', Hc)