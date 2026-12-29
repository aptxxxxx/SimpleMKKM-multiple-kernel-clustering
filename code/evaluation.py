"""
evaluation.py
=============
聚类评价指标与"嵌入 -> 簇标签"的提取流程, 与作者 MATLAB 代码
(myNMIACCV2.m / bestMap.m / MutualInfo.m / purFuc.m / adjrandindex.m) 一致:
  - 嵌入 H 先按行 L2 归一化;
  - 在其上跑 k-means (litekmeans, Replicates=10, MaxIter=100);
  - 用匈牙利算法做簇标签与真实标签的最优一一匹配, 计算 ACC;
  - NMI = MI / max(H(Y), H(C)) (以 2 为底);
  - Purity, ARI 为常用定义.
"""
import numpy as np
from scipy.optimize import linear_sum_assignment
from sklearn.metrics import normalized_mutual_info_score, adjusted_rand_score
from sklearn.cluster import KMeans


def cluster_acc(y_true, y_pred):
    """匈牙利匹配后的聚类准确率."""
    y_true = np.asarray(y_true).astype(int)
    y_pred = np.asarray(y_pred).astype(int)
    classes = np.unique(y_true)
    preds = np.unique(y_pred)
    n = max(len(classes), len(preds))
    W = np.zeros((n, n), dtype=np.int64)
    row = {c: i for i, c in enumerate(classes)}
    col = {c: i for i, c in enumerate(preds)}
    for t, p in zip(y_true, y_pred):
        W[row[t], col[p]] += 1
    r, c = linear_sum_assignment(-W)
    return W[r, c].sum() / len(y_true)


def purity_score(y_true, y_pred):
    y_true = np.asarray(y_true).astype(int)
    y_pred = np.asarray(y_pred).astype(int)
    total = 0
    for c in np.unique(y_pred):
        labels, counts = np.unique(y_true[y_pred == c], return_counts=True)
        total += counts.max()
    return total / len(y_true)


def nmi_score(y_true, y_pred):
    return normalized_mutual_info_score(y_true, y_pred, average_method='max')


def ari_score(y_true, y_pred):
    return adjusted_rand_score(y_true, y_pred)


def all_metrics(y_true, y_pred):
    return dict(ACC=cluster_acc(y_true, y_pred), NMI=nmi_score(y_true, y_pred),
                Purity=purity_score(y_true, y_pred), ARI=ari_score(y_true, y_pred))


def embedding_to_labels(H, k, seed=None, max_iter=100, n_init=10):
    """行归一化 + k-means (等价于 litekmeans(H_normalized, k, 'Replicates',10))."""
    H = np.asarray(H, dtype=np.float64)
    Hn = H / np.maximum(np.linalg.norm(H, axis=1, keepdims=True), 1e-12)
    km = KMeans(n_clusters=k, init='random', n_init=n_init, max_iter=max_iter,
                random_state=seed, algorithm='lloyd')
    labels = km.fit_predict(Hn)
    return labels, km.inertia_


def evaluate_embedding(H, y, k, n_repeats=20, base_seed=0, n_init=10):
    """按论文协议重复 n_repeats 次 (每次 k-means 内部 Replicates=10), 返回均值/标准差."""
    records = []
    for r in range(n_repeats):
        labels, _ = embedding_to_labels(H, k, seed=base_seed + r, n_init=n_init)
        records.append(all_metrics(y, labels))
    keys = ['ACC', 'NMI', 'Purity', 'ARI']
    mean = {kk: float(np.mean([d[kk] for d in records])) for kk in keys}
    std = {kk: float(np.std([d[kk] for d in records])) for kk in keys}
    return mean, std, records