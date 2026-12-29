"""
datasets.py
===========
数据读取与多核数据构造.
  - Flower17: 作者公开的 7 个基核矩阵 (datasets/flower17_Kmatrix.mat), 1360 样本 17 类.
  - 其余多核数据集 (Digits-MK / Faces-MK) 由 scikit-learn 自带数据构造, 用于检验改进方法的泛化性.
"""
import os
import numpy as np


def load_flower17(path):
    """读取 flower17_Kmatrix.mat (v7.3 / v7 均可), 返回 KH: (n, n, m), Y: (n,) 取值 0..k-1."""
    if not os.path.exists(path):
        raise FileNotFoundError(path)
    try:
        import h5py
        with h5py.File(path, 'r') as f:
            KH = f['KH'][:]          # 存储顺序为 (m, n, n)
            Y = f['Y'][:]
    except OSError:
        import scipy.io as sio
        d = sio.loadmat(path)
        KH, Y = d['KH'], d['Y']
    KH = np.asarray(KH, dtype=np.float64).transpose(1, 2, 0)   # -> (n, n, m)
    Y = np.asarray(Y).ravel().astype(int)
    Y = Y - Y.min()
    return KH, Y


# ----------------------------------------------------------------------------
# 自建多核数据集: 多个视图/多种特征 -> 每种特征上取若干核函数 -> 堆叠为多核
# ----------------------------------------------------------------------------
def _rbf(X, gamma):
    sq = np.sum(X ** 2, axis=1)
    D = sq[:, None] + sq[None, :] - 2.0 * X @ X.T
    D = np.maximum(D, 0.0)
    return np.exp(-gamma * D)


def _poly(X, deg, c0=1.0):
    K = (X @ X.T + c0) ** deg
    return K / (np.max(np.abs(K)) + 1e-12)


def _cosine(X):
    Xn = X / np.maximum(np.linalg.norm(X, axis=1, keepdims=True), 1e-12)
    return Xn @ Xn.T


def _dct_basis(n):
    """n x n 的 DCT-II 正交基 (用于提取频域特征)."""
    k = np.arange(n)[:, None]
    i = np.arange(n)[None, :]
    B = np.cos(np.pi * (i + 0.5) * k / n) * np.sqrt(2.0 / n)
    B[0, :] = B[0, :] / np.sqrt(2.0)
    return B


def build_digits_mk(n_kernels_per_view=None, seed=0):
    """Digits-MK: sklearn digits (1797 样本, 64 维, 10 类).

    构造 3 个"视图":
      v1 原始像素灰度 (8x8 展开);
      v2 梯度方向直方图 (4 个方向 x 4x4 空间网格 = 64 维);
      v3 DCT 频域系数 (丢弃直流, 取 63 维).
    每个视图上取 RBF 核 (3 个带宽: 0.5x, 1x, 2x 的中位数距离) + 2 次多项式核 + 余弦核, 共 5 核,
    3 个视图共 15 个基核.
    """
    from sklearn.datasets import load_digits
    data = load_digits()
    imgs = data.images.astype(np.float64)            # (n, 8, 8), 取值 0..16
    y = data.target.astype(int)
    n = imgs.shape[0]
    imgs = imgs / 16.0

    # 视图 1: 原始像素
    f1 = imgs.reshape(n, -1)

    # 视图 2: 梯度方向直方图 (简单 HOG)
    gx = np.zeros_like(imgs); gy = np.zeros_like(imgs)
    gx[:, :, 1:-1] = imgs[:, :, 2:] - imgs[:, :, :-2]
    gy[:, 1:-1, :] = imgs[:, 2:, :] - imgs[:, :-2, :]
    mag = np.sqrt(gx ** 2 + gy ** 2)
    ang = (np.arctan2(gy, gx) + np.pi) % np.pi          # [0, pi)
    bins = np.floor(ang / (np.pi / 4)).astype(int) % 4
    hog = np.zeros((n, 4, 4, 4))
    for bi in range(4):
        for r in range(4):
            for c in range(4):
                m = (bins[:, 2 * r:2 * r + 2, 2 * c:2 * c + 2] == bi)
                hog[:, bi, r, c] = (mag[:, 2 * r:2 * r + 2, 2 * c:2 * c + 2] * m).sum(axis=(1, 2))
    f2 = hog.reshape(n, -1)

    # 视图 3: DCT 频域系数
    B = _dct_basis(8)
    f3 = np.einsum('ij,njk,lk->nil', B, imgs, B).reshape(n, -1)[:, 1:]

    views = [f1, f2, f3]
    kernels = []
    mids = []
    for X in views:
        X = X - X.mean(axis=0, keepdims=True)
        X = X / (X.std() + 1e-12)
        sq = np.sum(X ** 2, axis=1)
        D = np.maximum(sq[:, None] + sq[None, :] - 2 * X @ X.T, 0)
        med = np.median(D[D > 0])
        mids.append(med)
        for c in (0.5, 1.0, 2.0):
            kernels.append(_rbf(X, c / med))
        kernels.append(_poly(X / np.sqrt(X.shape[1]), 2))
        kernels.append(_cosine(X))
    KH = np.stack(kernels, axis=2)
    return KH, y


def build_faces_mk(seed=0):
    """Faces-MK: 若本地存在 Olivetti 人脸数据则构造多核数据; 否则返回 None.
    图像 92x112, 400 样本 40 类. 3 个视图: 原图下采样, 局部二值化梯度, DCT 低频."""
    import os
    from sklearn.datasets import fetch_olivetti_faces
    cache = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'olivetti_cache')
    try:
        data = fetch_olivetti_faces(data_home=cache, shuffle=False, random_state=seed)
    except Exception as e:  # 数据不可得时跳过
        print('fetch_olivetti_faces 失败:', e)
        return None
    imgs = data.images.astype(np.float64)
    y = data.target.astype(int)
    n = imgs.shape[0]
    f1 = imgs[:, ::2, ::2].reshape(n, -1)
    gx = np.zeros_like(imgs); gy = np.zeros_like(imgs)
    gx[:, :, 1:-1] = imgs[:, :, 2:] - imgs[:, :, :-2]
    gy[:, 1:-1, :] = imgs[:, 2:, :] - imgs[:, :-2, :]
    mag = np.sqrt(gx ** 2 + gy ** 2)
    f2 = mag.reshape(n, -1)
    B1, B2 = _dct_basis(64), _dct_basis(64)
    small = imgs.reshape(n, 64, -1).mean(axis=2) if imgs.shape[1] == 64 and imgs.shape[2] == 64 else None
    # 统一缩到 64x64 便于 DCT
    from PIL import Image
    im64 = np.stack([np.asarray(Image.fromarray((im * 255).astype(np.uint8)).resize((64, 64)), dtype=np.float64) / 255.0 for im in imgs])
    f3 = np.einsum('ij,njk,lk->nil', B1, im64, B2).reshape(n, -1)[:, 1:256]
    views = [f1, f2, f3]
    kernels = []
    for X in views:
        X = X - X.mean(axis=0, keepdims=True)
        X = X / (X.std() + 1e-12)
        sq = np.sum(X ** 2, axis=1)
        D = np.maximum(sq[:, None] + sq[None, :] - 2 * X @ X.T, 0)
        med = np.median(D[D > 0])
        for c in (0.5, 1.0, 2.0):
            kernels.append(_rbf(X, c / med))
        kernels.append(_poly(X / np.sqrt(X.shape[1]), 2))
        kernels.append(_cosine(X))
    KH = np.stack(kernels, axis=2)
    return KH, y


if __name__ == '__main__':
    KH, y = build_digits_mk()
    print('Digits-MK', KH.shape, 'classes', len(np.unique(y)))