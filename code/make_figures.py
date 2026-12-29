# -*- coding: utf-8 -*-
"""
make_figures.py — 生成报告所需的全部插图 (保存到 ../figures)
"""
import json
import os
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib import font_manager as fm
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch

HERE = os.path.dirname(os.path.abspath(__file__))
RES = os.path.join(HERE, '..', 'results')
FIG = os.path.join(HERE, '..', 'figures')
os.makedirs(FIG, exist_ok=True)

# ---- 中文字体 ----
for fp in [r'C:\Windows\Fonts\msyh.ttc', r'C:\Windows\Fonts\simhei.ttf']:
    if os.path.exists(fp):
        fm.fontManager.addfont(fp)
plt.rcParams['font.sans-serif'] = ['Microsoft YaHei', 'SimHei']
plt.rcParams['axes.unicode_minus'] = False
plt.rcParams['figure.dpi'] = 150
plt.rcParams['savefig.dpi'] = 200
plt.rcParams['savefig.bbox'] = 'tight'

C_BLUE = '#2E6DA4'
C_ORANGE = '#E07B39'
C_GREEN = '#4C9A5B'
C_GREY = '#8A8A8A'
C_RED = '#C0392B'


def load_json(name):
    with open(os.path.join(RES, name), encoding='utf-8') as f:
        return json.load(f)


# ============================================================================
# 图 1  方法框架图 (上: 原方法流程; 下: 本文改进的三个位置)
# ============================================================================
def fig_framework():
    fig, ax = plt.subplots(figsize=(11.2, 5.6))
    ax.set_xlim(0, 112); ax.set_ylim(0, 56); ax.axis('off')

    def box(x, y, w, h, text, fc='#EAF1F8', ec=C_BLUE, fs=10.5, lw=1.4, bold=False):
        p = FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.35,rounding_size=1.2",
                           fc=fc, ec=ec, lw=lw)
        ax.add_patch(p)
        ax.text(x + w / 2, y + h / 2, text, ha='center', va='center', fontsize=fs,
                fontweight='bold' if bold else 'normal', linespacing=1.35)

    def arrow(x1, y1, x2, y2, color=C_BLUE, style='-|>', lw=1.6, ls='-'):
        a = FancyArrowPatch((x1, y1), (x2, y2), arrowstyle=style, mutation_scale=13,
                            color=color, lw=lw, linestyle=ls)
        ax.add_patch(a)

    ax.text(2, 52.5, 'SimpleMKKM 原方法', fontsize=12.5, fontweight='bold', color=C_BLUE)
    # 主流程 (上排)
    box(1.5, 30, 15.5, 17, '输入\n$m$ 个基核  $\\{K_p\\}_{p=1}^{m}$\n簇数 $k$\n(已中心化、归一化)', fs=9.5)
    box(19, 30, 14.5, 17, '组合核\n$K_\\gamma=\\sum_p \\gamma_p^2 K_p$\n$\\gamma\\in\\Delta$', fs=9.8)
    box(35.5, 27.5, 24.5, 22,
        '约简梯度下降 (Algorithm 1)\n'
        '① 截断特征分解得 $H(\\gamma)$\n'
        '② 目标 $J(\\gamma)=\\sum_{i=1}^{k}\\lambda_i(K_\\gamma)$\n'
        '③ 梯度 $\\partial J/\\partial\\gamma_p=2\\gamma_p\\mathrm{Tr}(K_pHH^\\top)$\n'
        '④ 约简梯度方向 + 黄金分割线搜索\n'
        '直至 $\\max_p|\\Delta\\gamma_p|<10^{-5}$', fs=8.9)
    box(62, 30, 15.5, 17, '谱嵌入\n$H^*\\in\\mathbb{R}^{n\\times k}$\n$K_{\\gamma^*}$ 前 $k$ 大\n特征向量', fs=9.5)
    box(79.5, 30, 15, 17, '行归一化\n+ k-means\n(Replicates=10)', fs=9.5)
    box(96.5, 30, 14, 17, '聚类划分\n$\\hat y$\nACC / NMI\nPurity / ARI', fs=9.5)

    for x1, x2 in [(17.0, 19.0), (33.5, 35.5), (60.0, 62.0), (77.5, 79.5), (94.5, 96.5)]:
        arrow(x1, 38.5, x2, 38.5)
    # 迭代回环
    arrow(47.8, 27.5, 47.8, 24.2, color=C_BLUE)
    ax.text(48.8, 24.9, '更新 $\\gamma$ 后循环', fontsize=9, color=C_BLUE)

    # ---- 改进部分 ----
    ax.text(2, 17.5, '本文改进（F-SimpleMKKM）', fontsize=12.5, fontweight='bold', color=C_ORANGE)
    box(11.5, 1.5, 27, 13.2,
        '改进② 自适应早停\n当 $|J_t-J_{t-1}|/|J_{t-1}|<\\varepsilon_{rel}$\n即停止迭代', fc='#FDF1E7', ec=C_ORANGE, fs=9.3)
    box(42, 1.5, 28.5, 13.2,
        '改进① 随机化截断特征分解\n子空间迭代求前 $k$ 大特征对\n$O(n^2(k+l)q)$ 代替 $O(n^3)$', fc='#FDF1E7', ec=C_ORANGE, fs=9.3)
    box(74, 1.5, 30, 13.2,
        '改进③ 惯性引导的充分重启\n$T$ 次独立 k-means，取嵌入空间\n惯性 $\\sum_i\\|h_i-\\mu_{c(i)}\\|^2$ 最小者', fc='#FDF1E7', ec=C_ORANGE, fs=9.3)
    arrow(22, 15.0, 36.5, 27.3, color=C_ORANGE, ls='--')
    arrow(58, 15.0, 59.5, 27.3, color=C_ORANGE, ls='--')
    arrow(89, 15.0, 86.5, 29.8, color=C_ORANGE, ls='--')

    plt.savefig(os.path.join(FIG, 'fig01_framework.png'))
    plt.close(fig)


# ============================================================================
# 图 2  论文首页截图 (PDF 渲染)
# ============================================================================
def fig_paper_page():
    import fitz
    cand = [os.path.join(HERE, '..', 'SimpleMKKM_arXiv2005.04975.pdf'),
            os.path.join(HERE, 'SimpleMKKM_arXiv2005.04975.pdf'),
            os.path.join(HERE, '..', 'paper', 'SimpleMKKM_TPAMI2023_arXiv2005.04975.pdf')]
    pdf = next(p_ for p_ in cand if os.path.exists(p_))
    doc = fitz.open(pdf)
    pix = doc[0].get_pixmap(dpi=110)
    pix.save(os.path.join(FIG, 'fig02_paper_page1.png'))
    pix2 = doc[1].get_pixmap(dpi=110)
    pix2.save(os.path.join(FIG, 'fig02_paper_page2.png'))
    doc.close()


# ============================================================================
# 图 3  目标函数收敛曲线
# ============================================================================
def fig_convergence():
    rep = load_json('reproduce_flower17.json')
    imp = load_json('improve_flower17.json')
    obj_exact = np.array(rep['SimpleMKKM']['obj'])
    obj_rsvd = np.array(imp['rsvd']['obj'])
    obj_early = np.array(imp['rsvd_early']['obj'])

    fig, ax = plt.subplots(figsize=(7.6, 4.4))
    ax.plot(range(len(obj_exact)), obj_exact, '-o', ms=4, color=C_BLUE, label='精确特征分解 (原方法, 25 轮)')
    ax.plot(range(len(obj_rsvd)), obj_rsvd, '-s', ms=3.5, color=C_GREEN, label='RSVD 加速 (20 轮)')
    ax.plot(range(len(obj_early)), obj_early, '-^', ms=4, color=C_ORANGE, label='RSVD + 自适应早停 (13 轮)')
    ax.axhline(obj_exact[-1], ls=':', color=C_GREY, lw=1)
    ax.annotate(f'最终目标值 {obj_exact[-1]:.3f}', xy=(18, obj_exact[-1]), xytext=(13.5, 30.5),
                fontsize=9, color='#444444',
                arrowprops=dict(arrowstyle='->', color=C_GREY))
    ax.set_xlabel('外层迭代次数')
    ax.set_ylabel('目标函数 $J(\\gamma)$')
    ax.set_title('Flower17 上目标函数收敛曲线', fontsize=12)
    ax.grid(alpha=0.3)
    ax.legend(fontsize=9)
    plt.savefig(os.path.join(FIG, 'fig03_convergence.png'))
    plt.close(fig)


# ============================================================================
# 图 4  学到的核权重
# ============================================================================
def fig_weights():
    rep = load_json('reproduce_flower17.json')
    sigma = np.array(rep['SimpleMKKM']['sigma'])
    w = sigma ** 2
    x = np.arange(1, len(sigma) + 1)
    fig, ax = plt.subplots(figsize=(7.2, 3.9))
    b1 = ax.bar(x - 0.19, sigma, width=0.38, color=C_BLUE, label='$\\gamma_p$ (算法输出)')
    b2 = ax.bar(x + 0.19, w / w.sum(), width=0.38, color=C_ORANGE, label='$w_p=\\gamma_p^2/\\sum_q\\gamma_q^2$ (核的组合权重)')
    for xi, si in zip(x, sigma):
        ax.text(xi - 0.19, si + 0.006, f'{si:.3f}', ha='center', fontsize=8)
    for xi, wi in zip(x, w / w.sum()):
        ax.text(xi + 0.19, wi + 0.006, f'{wi:.3f}', ha='center', fontsize=8)
    ax.set_xticks(x)
    ax.set_xticklabels([f'$K_{i}$' for i in x])
    ax.set_ylabel('权重')
    ax.set_ylim(0, 0.62)
    ax.set_title('Flower17 上 SimpleMKKM 学到的核权重 (非稀疏)', fontsize=12)
    ax.legend(fontsize=9)
    ax.grid(axis='y', alpha=0.3)
    plt.savefig(os.path.join(FIG, 'fig04_kernel_weights.png'))
    plt.close(fig)


# ============================================================================
# 图 5  复现结果与论文对比
# ============================================================================
def fig_compare():
    rep = load_json('reproduce_flower17.json')
    # 论文 arXiv v2 Table II (Flower17)
    paper = {'Avg-KKM': dict(ACC=51.3, std_acc=1.4, NMI=49.9, Purity=52.3),
             'MKKM': dict(ACC=43.9, std_acc=1.7, NMI=44.6, Purity=45.3),
             'SimpleMKKM': dict(ACC=58.9, std_acc=1.3, NMI=57.3, Purity=60.2)}
    matlab = {'MKKM': dict(ACC=42.99, std_acc=1.36, NMI=44.07, Purity=44.58, ARI=25.94),
              'SimpleMKKM': dict(ACC=58.71, std_acc=1.88, NMI=57.13, Purity=59.86, ARI=40.86)}
    methods = ['Avg-KKM', 'MKKM', 'SimpleMKKM']
    metrics = ['ACC', 'NMI', 'Purity']
    mcolors = [C_BLUE, C_ORANGE, C_GREEN]

    fig, axes = plt.subplots(1, len(metrics), figsize=(13.2, 3.9))
    for ax, mt in zip(axes, metrics):
        xs = np.arange(len(methods))
        pv = [paper[m][mt] for m in methods]
        rv = [100 * rep[m]['mean'][mt] for m in methods]
        ax.bar(xs - 0.2, pv, width=0.38, color='#B8C9DC', label='论文报告')
        ax.bar(xs + 0.2, rv, width=0.38, color=mcolors[metrics.index(mt)], label='本文复现(Python)')
        if mt == 'ACC':
            mv = [np.nan, matlab['MKKM']['ACC'], matlab['SimpleMKKM']['ACC']]
            ax.scatter(xs + 0.2, [v - 6.5 for v in mv], marker='*', s=120, color=C_RED, zorder=5,
                       label='官方 MATLAB 代码')
            for xi, v in zip(xs[1:], mv[1:]):
                ax.text(xi + 0.2, v - 12.5, f'{v:.1f}', ha='center', fontsize=7.5, color=C_RED)
        for xi, v in zip(xs, pv):
            ax.text(xi - 0.2, v + 0.8, f'{v:.1f}', ha='center', fontsize=8)
        for xi, v in zip(xs, rv):
            ax.text(xi + 0.2, v + 0.8, f'{v:.1f}', ha='center', fontsize=8)
        ax.set_xticks(xs)
        ax.set_xticklabels(['Avg-KKM', 'MKKM', 'SimpleMKKM'], fontsize=8.5)
        ax.set_title(mt, fontsize=11)
        ax.set_ylim(0, 72)
        ax.grid(axis='y', alpha=0.3)
    axes[0].set_ylabel('指标 (%)')
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc='upper center', ncol=3, fontsize=9.5, frameon=False,
               bbox_to_anchor=(0.5, 1.06))
    plt.tight_layout()
    plt.savefig(os.path.join(FIG, 'fig05_compare_reproduction.png'))
    plt.close(fig)


# ============================================================================
# 图 6  t-SNE 可视化: 平均核嵌入 vs SimpleMKKM 嵌入
# ============================================================================
def fig_tsne():
    from sklearn.manifold import TSNE
    from datasets import load_flower17
    from simplemkk import kcenter, knorm, kernel_kmeans_eig, combine_kernels
    KH, Y = load_flower17(os.path.join(HERE, 'flower17_Kmatrix.mat'))
    k = 17
    KHc = knorm(kcenter(KH))
    z = np.load(os.path.join(RES, 'flower17_cache.npz'))
    H_simple = z['H']
    H_avg, _ = kernel_kmeans_eig(combine_kernels(KHc, np.ones(KH.shape[2]) / KH.shape[2]), k)
    cmap = plt.get_cmap('tab20')
    fig, axes = plt.subplots(1, 2, figsize=(11.6, 5.0))
    for ax, H, title in [(axes[0], H_avg, '(a) 平均核 (Avg-KKM) 的谱嵌入'),
                         (axes[1], H_simple, '(b) SimpleMKKM 的谱嵌入 $H^*$')]:
        emb = TSNE(n_components=2, init='pca', random_state=0, perplexity=30).fit_transform(H)
        for c in range(k):
            m = Y == c
            ax.scatter(emb[m, 0], emb[m, 1], s=7, color=cmap(c), label=f'class {c+1}' if False else None, alpha=0.85)
        ax.set_title(title, fontsize=11)
        ax.set_xticks([]); ax.set_yticks([])
    plt.suptitle('Flower17 谱嵌入的 t-SNE 可视化 (颜色 = 真实类别, 共 17 类)', fontsize=12)
    plt.tight_layout()
    plt.savefig(os.path.join(FIG, 'fig06_tsne.png'))
    plt.close(fig)


# ============================================================================
# 图 7  IGR 重启次数的影响
# ============================================================================
def fig_igr():
    imp = load_json('improve_flower17.json')
    sw = imp['igr_sweep_exact']
    Ts = [1, 5, 10, 20, 50, 100, 200, 400]
    acc = [100 * sw[str(T)]['mean']['ACC'] for T in Ts]
    accs = [100 * sw[str(T)]['std']['ACC'] for T in Ts]
    nmi = [100 * sw[str(T)]['mean']['NMI'] for T in Ts]
    fig, ax = plt.subplots(figsize=(7.4, 4.2))
    ax.errorbar(Ts, acc, yerr=accs, fmt='-o', color=C_BLUE, capsize=4, ms=5, label='ACC (均值±标准差)')
    ax.plot(Ts, nmi, '-s', color=C_ORANGE, ms=4.5, label='NMI (均值)')
    ax.axhline(58.9, ls='--', color=C_GREY, lw=1.2)
    ax.text(1.1, 59.25, '论文 ACC 58.9', fontsize=8.5, color='#555555')
    for T, a in zip(Ts, acc):
        ax.text(T, a + (2.35 if T in (1, 5) else 1.1), f'{a:.1f}', ha='center', fontsize=8)
    ax.set_xscale('log')
    ax.set_xticks(Ts)
    ax.set_xticklabels([str(t) for t in Ts])
    ax.set_xlabel('嵌入空间 k-means 的重启次数 $T$ (取惯性最小者)')
    ax.set_ylabel('指标 (%)')
    ax.set_ylim(50, 64.5)
    ax.grid(alpha=0.3)
    ax.legend(fontsize=9, loc='lower right')
    ax.set_title('惯性引导重启 (IGR) 对 Flower17 聚类结果的影响', fontsize=12)
    plt.savefig(os.path.join(FIG, 'fig07_igr.png'))
    plt.close(fig)


# ============================================================================
# 图 8  运行时间对比
# ============================================================================
def fig_runtime():
    rep = load_json('reproduce_flower17.json')
    imp = load_json('improve_flower17.json')
    labels = ['精确特征分解\n(原方法)', 'RSVD\n(改进①)', 'RSVD+早停\n(改进①+②)', 'RSVD+早停\n+IGR(200)\n(完整 F-SimpleMKKM)']
    t_exact = rep['SimpleMKKM']['time']
    t_rsvd = imp['rsvd']['time_opt']
    t_early = imp['rsvd_early']['time_opt']
    t_igr = imp['rsvd_early']['time_opt'] + imp['igr_sweep_exact']['200']['time_cluster']
    times = [t_exact, t_rsvd, t_early, t_igr]
    accs = [rep['SimpleMKKM']['mean']['ACC'] * 100, imp['rsvd']['mean']['ACC'] * 100,
            imp['rsvd_early']['mean']['ACC'] * 100, imp['fsmkk_igr200']['mean']['ACC'] * 100]
    errs = [rep['SimpleMKKM']['std']['ACC'] * 100, imp['rsvd']['std']['ACC'] * 100,
            imp['rsvd_early']['std']['ACC'] * 100, imp['fsmkk_igr200']['std']['ACC'] * 100]

    fig, ax = plt.subplots(figsize=(8.4, 4.3))
    colors = [C_GREY, C_BLUE, C_BLUE, C_ORANGE]
    bars = ax.bar(range(4), times, color=colors, width=0.55)
    ax.set_yscale('log')
    for i, (b, t, a) in enumerate(zip(bars, times, accs)):
        ax.text(i, t * 1.25, f'{t:.1f} s\nACC {a:.1f}%', ha='center', fontsize=8.8)
    ax.set_xticks(range(4)); ax.set_xticklabels(labels, fontsize=8.6)
    ax.set_ylabel('运行时间 (s, 对数坐标)')
    ax.set_ylim(1, 900)
    ax.set_title('Flower17 上不同实现的总耗时对比 (相同 CPU 环境、同一随机种子)', fontsize=11.5)
    ax.grid(axis='y', alpha=0.3)
    plt.savefig(os.path.join(FIG, 'fig08_runtime.png'))
    plt.close(fig)


if __name__ == '__main__':
    fig_framework(); print('framework ok')
    fig_paper_page(); print('paper page ok')
    fig_tsne(); print('tsne ok')
    fig_weights(); print('weights ok')
    fig_compare(); print('compare ok')
    try:
        fig_convergence(); print('conv ok')
    except Exception as e:
        print('conv skipped:', e)
    try:
        fig_igr(); print('igr ok')
    except Exception as e:
        print('igr skipped:', e)
    try:
        fig_runtime(); print('runtime ok')
    except Exception as e:
        print('runtime skipped:', e)
# ============================================================================
# 图 12  Digits-MK 方法对比
# ============================================================================
def fig_digits_compare():
    d = load_json('improve_digits.json')
    methods = ['Avg-KKM', 'MKKM', 'SimpleMKKM', 'F-SimpleMKKM']
    labels = ['Avg-KKM', 'MKKM', 'SimpleMKKM\n(原方法)', 'F-SimpleMKKM\n(改进)']
    colors = [C_GREY, C_BLUE, C_GREEN, C_ORANGE]
    fig, axes = plt.subplots(1, 2, figsize=(10.2, 4.0))
    for ax, mt in zip(axes, ['ACC', 'NMI']):
        vals = [100 * d[m]['mean'][mt] for m in methods]
        errs = [100 * d[m]['std'][mt] for m in methods]
        bars = ax.bar(range(4), vals, yerr=errs, capsize=4, color=colors, width=0.58)
        for i, v in enumerate(vals):
            ax.text(i, v + 1.2, f'{v:.2f}', ha='center', fontsize=9)
        ax.set_xticks(range(4)); ax.set_xticklabels(labels, fontsize=8.8)
        ax.set_title(mt, fontsize=11.5)
        ax.set_ylim(0, 105)
        ax.grid(axis='y', alpha=0.3)
    axes[0].set_ylabel('指标 (%)')
    plt.suptitle('自建多核数据集 Digits-MK 上的方法对比 (1797 样本, 15 个基核)', fontsize=12)
    plt.tight_layout()
    plt.savefig(os.path.join(FIG, 'fig12_digits_compare.png'))
    plt.close(fig)


# ============================================================================
# 图 13  Digits-MK 诊断: 单核质量 vs 学到的权重
# ============================================================================
def fig_digits_diag():
    names = []
    for v in ['raw', 'hog', 'dct']:
        for kn in ['rbf0.5', 'rbf1.0', 'rbf2.0', 'poly2', 'cos']:
            names.append(v + '-' + kn)
    single = [80.81, 81.18, 81.44, 81.28, 78.63, 79.97, 82.20, 84.35, 80.57, 77.01,
              79.70, 80.42, 81.56, 81.44, 80.42]
    sig = [0.0517, 0.0615, 0.0876, 0.0562, 0.0437, 0.0677, 0.0823, 0.1237, 0.0736, 0.0561,
           0.051, 0.0605, 0.0859, 0.0553, 0.0431]
    sig = np.array(sig); share = sig ** 2 / np.sum(np.array(sig) ** 2)
    x = np.arange(len(names))
    fig, ax = plt.subplots(figsize=(11.2, 4.1))
    ax.bar(x, single, color=C_BLUE, alpha=0.85, width=0.62, label='单核 k-means 的 ACC')
    for i, v in enumerate(single):
        ax.text(i, v + 0.15, f'{v:.1f}', ha='center', fontsize=7.5)
    ax.set_ylim(70, 92)
    ax.set_ylabel('单核 ACC (%)', color=C_BLUE)
    ax.set_xticks(x); ax.set_xticklabels(names, rotation=40, ha='right', fontsize=8)
    ax2 = ax.twinx()
    ax2.plot(x, 100 * share, '-o', color=C_ORANGE, ms=5, label='SimpleMKKM 学到的权重占比 (%)')
    ax2.axhline(100 / len(names), ls='--', color=C_GREY, lw=1)
    ax2.text(0.1, 100 / len(names) + 0.6, '均匀权重 6.7%', fontsize=8, color='#555555')
    ax2.set_ylabel('组合权重占比 (%)', color=C_ORANGE)
    ax2.set_ylim(0, 26)
    h1, l1 = ax.get_legend_handles_labels(); h2, l2 = ax2.get_legend_handles_labels()
    ax.legend(h1 + h2, l1 + l2, loc='upper left', fontsize=8.5)
    ax.set_title('Digits-MK: 各基核的单独聚类性能与 SimpleMKKM 学到的权重', fontsize=12)
    plt.tight_layout()
    plt.savefig(os.path.join(FIG, 'fig13_digits_diagnose.png'))
    plt.close(fig)


# ============================================================================
# 图 14  未奏效的改进尝试 (Flower17)
# ============================================================================
def fig_negative():
    base = 58.17
    items = [
        ('权重锐化 τ=0.5', 55.30), ('权重锐化 τ=1.5', 51.48), ('权重锐化 τ=2.0', 41.65),
        ('伪标签核重对齐 (幂=1)', 40.49), ('伪标签核重对齐 (幂=2)', 38.92),
        ('核 Hadamard 幂 p=1.5', 53.24), ('核 kNN 稀疏化 s=40', 55.54), ('核 kNN 稀疏化 s=80', 57.37),
        ('核平方 K² 归一化', 57.35), ('共识聚类 (平均链接, T=20)', 58.01), ('谱旋转 (3 次均值)', 57.82),
        ('嵌入去均值', 58.65), ('权重向均匀收缩 α=0.2', 59.66),
    ]
    fig, ax = plt.subplots(figsize=(8.6, 5.2))
    ys = np.arange(len(items))[::-1]
    for y, (name, v) in zip(ys, items):
        c = C_GREEN if v > base else C_RED
        ax.barh(y, v, color=c, alpha=0.8, height=0.62)
        ax.text(v + 0.4, y, f'{v:.2f}', va='center', fontsize=8.5)
    ax.axvline(base, ls='--', color=C_BLUE, lw=1.4)
    ax.text(base + 0.2, len(items) - 0.4, '基线 58.17', color=C_BLUE, fontsize=9)
    ax.set_yticks(ys); ax.set_yticklabels([n for n, _ in items], fontsize=8.6)
    ax.set_xlim(30, 66)
    ax.set_xlabel('Flower17 ACC (%)')
    ax.set_title('在 SimpleMKKM 解上尝试的各类后处理/变体 (红色=下降, 绿色=提升)', fontsize=11.5)
    ax.grid(axis='x', alpha=0.3)
    plt.savefig(os.path.join(FIG, 'fig14_negative_trials.png'))
    plt.close(fig)
