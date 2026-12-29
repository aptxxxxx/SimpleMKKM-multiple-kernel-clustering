# -*- coding: utf-8 -*-
"""explore_shrinkage.py — 核权重向均匀分布收缩: gamma_alpha=(1-alpha)gamma*+alpha/m, 在 Flower17 与 Digits-MK 上测试."""
import os
import json
import numpy as np
from simplemkk import kcenter, knorm, kernel_kmeans_eig, combine_kernels
from evaluation import evaluate_embedding
from datasets import load_flower17, build_digits_mk

HERE = os.path.dirname(os.path.abspath(__file__))
RES = os.path.join(HERE, '..', 'results')
out = {}
for name in ['flower17', 'digits']:
    if name == 'flower17':
        KH, Y = load_flower17(os.path.join(HERE, 'flower17_Kmatrix.mat')); k = 17
        sig = np.load(os.path.join(RES, 'flower17_cache.npz'))['sigma']; nrep = 10
    else:
        KH, Y = build_digits_mk(); k = 10
        sig = np.load(os.path.join(RES, 'digits_cache.npz'))['sigma']; nrep = 5
    KHc = knorm(kcenter(KH)); m = len(sig); u = np.ones(m) / m
    rows = {}
    print('===', name)
    for a in [0, 0.05, 0.1, 0.2, 0.3, 0.5, 0.7, 1.0]:
        g = (1 - a) * sig + a * u
        H, obj = kernel_kmeans_eig(combine_kernels(KHc, g), k)
        mean, std, _ = evaluate_embedding(H, Y, k, n_repeats=nrep)
        rows[str(a)] = dict(J=float(obj), mean=mean, std=std)
        print('  alpha=%.2f  J=%8.3f  ACC %5.2f+-%4.2f  NMI %5.2f  ARI %5.2f' % (
            a, obj, 100 * mean['ACC'], 100 * std['ACC'], 100 * mean['NMI'], 100 * mean['ARI']))
    out[name] = rows
with open(os.path.join(RES, 'shrinkage.json'), 'w', encoding='utf-8') as f:
    json.dump(out, f, ensure_ascii=False, indent=2)
print('saved')