"""explore_variants2.py — 聚类提取阶段的改进候选 (Flower17)."""
import os
import numpy as np
from scipy.cluster.hierarchy import linkage, fcluster
from scipy.spatial.distance import squareform
from sklearn.cluster import KMeans

from evaluation import all_metrics, evaluate_embedding, embedding_to_labels

HERE = os.path.dirname(os.path.abspath(__file__))
RES = os.path.join(HERE, '..', 'results')
from datasets import load_flower17
KH, Y = load_flower17(os.path.join(HERE, 'flower17_Kmatrix.mat'))
k = 17
z = np.load(os.path.join(RES, 'flower17_cache.npz'))
sigma, H = z['sigma'], z['H']
Hn = H / np.maximum(np.linalg.norm(H, axis=1, keepdims=True), 1e-12)

def show(name, labels):
    m = all_metrics(Y, labels)
    print(f'{name:38s} ACC {100*m["ACC"]:5.2f}  NMI {100*m["NMI"]:5.2f}  Pur {100*m["Purity"]:5.2f}  ARI {100*m["ARI"]:5.2f}')

# ---- single run statistics ----
accs = []
for s in range(50):
    lab, _ = embedding_to_labels(H, k, seed=s)
    accs.append(all_metrics(Y, lab)['ACC'])
accs = np.array(accs)
print(f'single k-means x50: ACC mean {100*accs.mean():.2f} std {100*accs.std():.2f} min {100*accs.min():.2f} max {100*accs.max():.2f}')

# ---- consensus clustering ----
def consensus(Hn, k, T=50, seed0=0, method='average'):
    n = Hn.shape[0]
    C = np.zeros((n, n), dtype=np.float32)
    for t in range(T):
        km = KMeans(n_clusters=k, init='random', n_init=1, max_iter=100, random_state=seed0 + t)
        lab = km.fit_predict(Hn)
        Z = np.zeros((n, k), dtype=np.float32)
        Z[np.arange(n), lab] = 1
        C += Z @ Z.T
    C /= T
    D = 1.0 - C
    np.fill_diagonal(D, 0.0)
    D = np.maximum((D + D.T) / 2, 0)
    Zlink = linkage(squareform(D, checks=False), method=method)
    lab = fcluster(Zlink, t=k, criterion='maxclust') - 1
    return lab, C

for T in [20, 50]:
    lab, C = consensus(Hn, k, T=T, seed0=0)
    show(f'consensus(avg-link) T={T}', lab)

# consensus on co-association matrix via spectral embedding (eigen of C) + kmeans
def consensus_spectral(C, k, seed=0):
    n = C.shape[0]
    d = C.sum(1)
    Dm = np.diag(1.0 / np.sqrt(d + 1e-12))
    L = Dm @ C @ Dm
    w, v = np.linalg.eigh(L)
    U = v[:, -k:]
    Un = U / np.maximum(np.linalg.norm(U, axis=1, keepdims=True), 1e-12)
    km = KMeans(n_clusters=k, init='random', n_init=10, max_iter=100, random_state=seed)
    return km.fit_predict(Un)

lab2 = consensus_spectral(C, k)
show('consensus(spectral on C) T=50', lab2)

# ---- spectral rotation ----
def spectral_rotation(Hn, k, seed=0, iters=20):
    n = Hn.shape[0]
    km = KMeans(n_clusters=k, init='random', n_init=10, max_iter=100, random_state=seed)
    lab = km.fit_predict(Hn)
    for _ in range(iters):
        Z = np.zeros((n, k)); Z[np.arange(n), lab] = 1.0
        cnt = Z.sum(0); cnt[cnt == 0] = 1
        Zn = Z / np.sqrt(cnt)
        M = Hn.T @ Zn
        U, _, Vt = np.linalg.svd(M)
        Q = U @ Vt
        Hrot = Hn @ Q
        km = KMeans(n_clusters=k, init='random', n_init=5, max_iter=100, random_state=seed + 1)
        lab_new = km.fit_predict(Hrot)
        if np.array_equal(lab_new, lab):
            break
        lab = lab_new
    return lab

for s in [0, 1, 2]:
    show(f'spectral rotation seed={s}', spectral_rotation(Hn, k, seed=s))