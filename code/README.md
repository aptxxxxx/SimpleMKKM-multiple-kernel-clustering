# 模式识别文献复现与改进：SimpleMKKM

> 复现论文：Xinwang Liu, *SimpleMKKM: Simple Multiple Kernel K-means*, IEEE TPAMI, 2023, 45(4): 5174–5186.
> （DOI: 10.1109/TPAMI.2022.3198638；原文 PDF 为 arXiv:2005.04975）

本目录是课程作业提交材料的“可运行的程序原代码”部分，包含论文方法的 Python 从零实现、官方 MATLAB 代码、
改进方法 F-SimpleMKKM 的实现，以及全部实验脚本、实验结果（`results/`）与报告插图（`figures/`）。

---

## 1. 环境

- 操作系统：Windows 11（64 位）
- CPU：Intel Core i7-14650HX（16 核 24 线程）；内存 32 GB（用于报告中的耗时数据）
- Python：3.13（numpy 2.6.0，scipy 1.18.1，scikit-learn 1.10.0，matplotlib 3.11.2，h5py，pillow，pymupdf）
- MATLAB：R2024a（仅用于运行作者的官方代码，做交叉验证）

安装依赖：

```bash
pip install -r requirements.txt
```

## 2. 目录结构

```
2024040293-曾楷杰-源代码/
├── README.md                  本文件
├── requirements.txt           依赖包
├── simplemkk.py               SimpleMKKM 的 Python 实现：kcenter/knorm 预处理、谱解、
│                              约简梯度更新（黄金分割线搜索）、主循环
├── improved.py                改进方法 F-SimpleMKKM：随机化截断特征分解 RSVD、
│                              目标函数相对变化早停、惯性引导充分重启 IGR
├── evaluation.py              ACC / NMI / Purity / ARI 与嵌入到簇标签（复刻官方评测协议：
│                              H 行归一化 + k-means(n_init=10, max_iter=100)，匈牙利匹配）
├── datasets.py                Flower17 读取（v7.3 HDF5）；Digits-MK 多核数据集构造
├── run_reproduce.py           Flower17 复现实验（Avg-KKM、MKKM、SimpleMKKM）
├── run_improve.py             改进实验：python run_improve.py flower | digits
├── explore_variants*.py       探索性实验（权重锐化、伪标签重对齐、核后处理等，对应报告 5.4 节）
├── explore_shrinkage.py       权重向均匀分布收缩实验（α 扫描）
├── make_figures.py            生成报告中的全部数据图（fig01–fig08, fig12–fig14）
├── make_terminal_shots.py     把真实运行日志渲染为终端风格截图（fig09–fig11）
├── flower17_Kmatrix.mat       Flower17 的 7 个基核矩阵（1360×1360×7，MATLAB v7.3）
├── matlab_official/           作者公开的 MATLAB 代码（原样未改）+ 本作业新增：
│                               run_official_flower17.m（运行脚本）
│                               shim/randsample.m（本机无 Statistics Toolbox 时的替代实现）
├── results/                   各实验的 JSON 结果与运行日志
└── figures/                   报告插图 PNG
```

## 3. 运行方式

在本目录下依次执行（PowerShell / bash 均可）：

```bash
# ① Flower17 复现（Avg-KKM / MKKM / SimpleMKKM），约 3 分钟
python run_reproduce.py

# ② 改进实验：Flower17 消融 + IGR 对重启次数 T 的敏感性
python run_improve.py flower

# ③ 改进实验：自建数据集 Digits-MK
python run_improve.py digits

# ④ 画图
python make_figures.py
python make_terminal_shots.py

# ⑤ 官方 MATLAB 代码交叉验证（需要 MATLAB）
cd matlab_official
matlab -batch "run_official_flower17"
```

每个脚本的运行结果会打印到终端，同时写入 `results/*.json`；`figures/` 中的图片由 ④ 生成。

## 4. 主要结果（Flower17，均值±标准差，%）

| 方法 | 来源 | ACC | NMI | Purity | ARI |
|---|---|---|---|---|---|
| Avg-KKM | 论文报告 | 51.3±1.4 | 49.9±0.9 | 52.3±1.2 | — |
| Avg-KKM | 本代码（Python） | 50.78±1.07 | 49.48±1.01 | 51.78±0.98 | 32.10±1.08 |
| MKKM | 论文报告 | 43.9±1.7 | 44.6±1.3 | 45.3±1.5 | — |
| MKKM | 官方 MATLAB | 42.99±1.36 | 44.07±1.25 | 44.58±1.28 | 25.94±1.16 |
| MKKM | 本代码（Python） | 42.51±1.70 | 43.58±1.19 | 44.17±1.59 | 25.65±1.22 |
| SimpleMKKM | 论文报告 | 58.9±1.3 | 57.3±0.8 | 60.2±1.4 | — |
| SimpleMKKM | 官方 MATLAB | 58.71±1.88 | 57.13±0.89 | 59.86±1.83 | 40.86±1.25 |
| SimpleMKKM | 本代码（Python） | 58.17±1.67 | 56.84±0.67 | 59.35±1.58 | 40.45±1.03 |

改进方法 F-SimpleMKKM（同一环境、同一数据）：

| 配置 | 外层轮数 | 特征分解次数 | 优化耗时 (s) | ACC |
|---|---|---|---|---|
| 原方法（精确特征分解，tol 1e-5） | 25 | 444 | 192.4 | 58.17±1.67 |
| + 随机化截断特征分解（RSVD） | 20 | 356 | 7.9 | 58.89±1.82 |
| + 目标函数相对变化早停 | 13 | 260 | 6.1 | 59.42±1.18 |
| + 惯性引导充分重启 IGR（T=200，完整方法） | 13 | 260 | 6.1 + 1.7 | 59.67±0.36 |

Python 与官方 MATLAB 实现给出的目标函数曲线（37.578 → 27.343）与核权重
σ = (0.0995, 0.1304, 0.0866, 0.1227, 0.3051, 0.1882, 0.0675) 完全一致。

自建数据集 Digits-MK（1797 样本、15 个基核、10 类）上：原方法 239.0 s / ACC 80.91%，
F-SimpleMKKM 11.9 s / ACC 80.89%（约 20 倍加速，精度不变）；IGR 在该数据集上无增益。

## 5. 数据说明

- `flower17_Kmatrix.mat` 来自作者公开仓库 <https://github.com/xinwangliu/SimpleMKKMcodes>（`datasets/` 目录），
  未做任何修改（7 个基核矩阵，1360×1360×7，MATLAB v7.3 = HDF5 格式，用 `h5py` 读取）。
- Digits-MK 由 `datasets.build_digits_mk()` 用 scikit-learn 自带的 `load_digits`（1797×64，10 类）
  即时构造：3 个视图（原始像素 / HOG / DCT）× 5 个核（3 个 RBF 带宽 + 2 次多项式 + 余弦）= 15 个基核，无需外部下载。
- `matlab_official/` 下的源码为作者原文件；因本机 MATLAB 缺少 Statistics Toolbox（litekmeans 内的 `randsample` 不可用），
  新增了 `shim/randsample.m`（置于搜索路径最前，仅实现随机无放回抽样），并新增运行脚本 `run_official_flower17.m`。
  官方结果保存在 `matlab_official/official_result_flower17.mat`。