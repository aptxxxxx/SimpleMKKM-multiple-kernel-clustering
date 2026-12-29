"""
run_improve.py
==============
改进方法 (F-SimpleMKKM) 的实验:
  Part A  Flower17: 效率消融 (RSVD / 早停), 以及 IGR 重启次数敏感性.
  Part B  Digits-MK: 与 Avg-KKM / MKKM / SimpleMKKM 原方法对比.
结果保存到 results/improve_*.json
用法: python run_improve.py flower   |   python run_improve.py digits
"""
import json
import os
import sys
import time
import numpy as np

from simplemkk import kcenter, knorm, simplemkk, kernel_kmeans_eig, combine_kernels
from improved import simplemkk_fast, extract_labels_igr
from evaluation import evaluate_embedding, all_metrics

HERE = os.path.dirname(os.path.abspath(__file__))
RES = os.path.join(HERE, '..', 'results')
os.makedirs(RES, exist_ok=True)


def metrics_multi_seed(H, Y, k, n_restarts, seeds=(0, 1, 2, 3, 4, 5, 6, 7, 8, 9)):
    """IGR: 每个种子做 n_restarts 次 k-means 取惯性最小者, 统计多组种子的均值/标准差."""
    recs = []
    t0 = time.time()
    for s in seeds:
        lab, inertia = extract_labels_igr(H, k, n_restarts=n_restarts, seed=s)
        recs.append(all_metrics(Y, lab))
    dt = (time.time() - t0) / len(seeds)
    keys = ['ACC', 'NMI', 'Purity', 'ARI']
    return ({kk: float(np.mean([r[kk] for r in recs])) for kk in keys},
            {kk: float(np.std([r[kk] for r in recs])) for kk in keys}, dt)


def part_flower():
    from datasets import load_flower17
    KH, Y = load_flower17(os.path.join(HERE, 'flower17_Kmatrix.mat'))
    k = 17
    KHc = knorm(kcenter(KH))
    cache = np.load(os.path.join(RES, 'flower17_cache.npz'))
    sigma_exact, H_exact, obj_exact = cache['sigma'], cache['H'], cache['obj']
    out = {}

    print('=== A0: exact SimpleMKKM (cached) ===')
    mean, std, _ = evaluate_embedding(H_exact, Y, k, n_repeats=20, base_seed=0)
    out['exact'] = dict(mean=mean, std=std, obj_final=float(obj_exact[-1]), n_iter=int(len(obj_exact) - 1))
    print('   ', {kk: round(100 * v, 2) for kk, v in mean.items()})

    print('=== A1: RSVD 加速 (不早停) ===')
    r1 = simplemkk_fast(KHc, k, tol=1e-5, use_rsvd=True, oversample=10, n_iter=5, verbose=True)
    mean, std, _ = evaluate_embedding(r1['H'], Y, k, n_repeats=20, base_seed=0)
    out['rsvd'] = dict(mean=mean, std=std, time_opt=r1['time'], n_iter=int(r1['n_iter']), n_eig=int(r1['n_eig']),
                       obj=[float(x) for x in r1['obj']], obj_final=float(r1['obj_final']),
                       sigma=r1['sigma'].tolist(),
                       sigma_maxdiff=float(np.max(np.abs(r1['sigma'] - sigma_exact))))
    print('    time %.1fs  iter %d  n_eig %d  obj %.6f  max|dsigma|=%.2e' % (
        r1['time'], r1['n_iter'], r1['n_eig'], r1['obj_final'], out['rsvd']['sigma_maxdiff']))
    print('   ', {kk: round(100 * v, 2) for kk, v in mean.items()})

    print('=== A2: RSVD + 自适应早停 (rel_tol=1e-5) ===')
    r2 = simplemkk_fast(KHc, k, rel_tol=1e-5, use_rsvd=True, oversample=10, n_iter=5, verbose=True)
    mean, std, _ = evaluate_embedding(r2['H'], Y, k, n_repeats=20, base_seed=0)
    out['rsvd_early'] = dict(mean=mean, std=std, time_opt=r2['time'], n_iter=int(r2['n_iter']), n_eig=int(r2['n_eig']),
                             obj=[float(x) for x in r2['obj']], obj_final=float(r2['obj_final']),
                             sigma=r2['sigma'].tolist(),
                             sigma_maxdiff=float(np.max(np.abs(r2['sigma'] - sigma_exact))))
    print('    time %.1fs  iter %d  n_eig %d  obj %.6f' % (r2['time'], r2['n_iter'], r2['n_eig'], r2['obj_final']))
    print('   ', {kk: round(100 * v, 2) for kk, v in mean.items()})

    print('=== A3: 精确求解 + 不同重起次数的聚类提取 (IGR) ===')
    sweep = {}
    for T in [1, 5, 10, 20, 50, 100, 200, 400]:
        m, s, dt = metrics_multi_seed(H_exact, Y, k, n_restarts=T)
        sweep[str(T)] = dict(mean=m, std=s, time_cluster=dt)
        print(f'    T={T:4d}  ACC {100*m["ACC"]:5.2f}±{100*s["ACC"]:4.2f}  NMI {100*m["NMI"]:5.2f}  Pur {100*m["Purity"]:5.2f}  ARI {100*m["ARI"]:5.2f}  t={dt:.2f}s')
    out['igr_sweep_exact'] = sweep

    print('=== A4: F-SimpleMKKM (RSVD+早停) + IGR(200) ===')
    m, s, dt = metrics_multi_seed(r2['H'], Y, k, n_restarts=200)
    out['fsmkk_igr200'] = dict(mean=m, std=s, time_cluster=dt, time_total=r2['time'] + dt)
    print(f'    ACC {100*m["ACC"]:5.2f}±{100*s["ACC"]:4.2f}  NMI {100*m["NMI"]:5.2f}  Pur {100*m["Purity"]:5.2f}  ARI {100*m["ARI"]:5.2f}')

    # 对比: 精确求解 + IGR(200) 的精度 (用于拆分"效率"和"精度"两个改进的贡献)
    m, s, dt = metrics_multi_seed(H_exact, Y, k, n_restarts=200)
    out['exact_igr200'] = dict(mean=m, std=s, time_cluster=dt)

    with open(os.path.join(RES, 'improve_flower17.json'), 'w', encoding='utf-8') as f:
        json.dump(out, f, ensure_ascii=False, indent=2, default=float)
    print('saved improve_flower17.json')


def part_digits():
    from datasets import build_digits_mk
    from run_reproduce import avg_kkm, mkkm
    KH, Y = build_digits_mk()
    n, _, m = KH.shape
    k = int(len(np.unique(Y)))
    print(f'Digits-MK: n={n}, kernels={m}, classes={k}')
    KHc = knorm(kcenter(KH))
    out = {}

    print('=== Avg-KKM ===')
    t0 = time.time(); H, sigma = avg_kkm(KHc, k); dt = time.time() - t0
    mean, std, _ = evaluate_embedding(H, Y, k, n_repeats=20, base_seed=0)
    out['Avg-KKM'] = dict(mean=mean, std=std, time=dt)
    print('   ', {kk: round(100 * v, 2) for kk, v in mean.items()}, 'time %.1f' % dt)

    print('=== MKKM ===')
    t0 = time.time(); H, gamma, nit = mkkm(KHc, k, max_iter=30); dt = time.time() - t0
    mean, std, _ = evaluate_embedding(H, Y, k, n_repeats=20, base_seed=0)
    out['MKKM'] = dict(mean=mean, std=std, time=dt, n_iter=int(nit))
    print('   ', {kk: round(100 * v, 2) for kk, v in mean.items()}, 'time %.1f' % dt)

    print('=== SimpleMKKM (精确特征分解, 论文实现) ===')
    r = simplemkk(KHc, k, tol=1e-5, verbose=True)
    mean, std, _ = evaluate_embedding(r['H'], Y, k, n_repeats=20, base_seed=0)
    out['SimpleMKKM'] = dict(mean=mean, std=std, time_opt=r['time'], n_iter=int(r['n_iter']), n_eig=int(r['n_eig']),
                             obj=[float(x) for x in r['obj']], sigma=r['sigma'].tolist())
    np.savez(os.path.join(RES, 'digits_cache.npz'), sigma=r['sigma'], H=r['H'], obj=np.array(r['obj']))
    print('    sigma', np.round(r['sigma'], 4))
    print('    time %.1fs iter %d n_eig %d' % (r['time'], r['n_iter'], r['n_eig']))
    print('   ', {kk: round(100 * v, 2) for kk, v in mean.items()})

    print('=== SimpleMKKM + IGR(200) ===')
    mm, ss, dt = metrics_multi_seed(r['H'], Y, k, n_restarts=200)
    out['SimpleMKKM+IGR200'] = dict(mean=mm, std=ss, time_cluster=dt)
    print('   ', {kk: round(100 * v, 2) for kk, v in mm.items()})

    print('=== F-SimpleMKKM (RSVD+早停) ===')
    r2 = simplemkk_fast(KHc, k, rel_tol=1e-5, use_rsvd=True, oversample=10, n_iter=5)
    mean, std, _ = evaluate_embedding(r2['H'], Y, k, n_repeats=20, base_seed=0)
    out['F-SimpleMKKM'] = dict(mean=mean, std=std, time_opt=r2['time'], n_iter=int(r2['n_iter']), n_eig=int(r2['n_eig']),
                               obj=[float(x) for x in r2['obj']], sigma=r2['sigma'].tolist(),
                               sigma_maxdiff=float(np.max(np.abs(r2['sigma'] - r['sigma']))))
    print('    time %.1fs iter %d n_eig %d max|dsigma|=%.2e' % (r2['time'], r2['n_iter'], r2['n_eig'], out['F-SimpleMKKM']['sigma_maxdiff']))
    print('   ', {kk: round(100 * v, 2) for kk, v in mean.items()})

    mm, ss, dt = metrics_multi_seed(r2['H'], Y, k, n_restarts=200)
    out['F-SimpleMKKM+IGR200'] = dict(mean=mm, std=ss, time_cluster=dt,
                                      time_total=r2['time'] + dt)
    print('=== F-SimpleMKKM + IGR(200) ===')
    print('   ', {kk: round(100 * v, 2) for kk, v in mm.items()})

    with open(os.path.join(RES, 'improve_digits.json'), 'w', encoding='utf-8') as f:
        json.dump(out, f, ensure_ascii=False, indent=2, default=float)
    print('saved improve_digits.json')


if __name__ == '__main__':
    what = sys.argv[1] if len(sys.argv) > 1 else 'flower'
    if what == 'flower':
        part_flower()
    else:
        part_digits()