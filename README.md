# SimpleMKKM 多核聚类：复现、理解与改进（模式识别课程文献复现）

> 课程：模式识别 ｜ 智能2401 曾楷杰 2024040293
>
> 复现论文：Xinwang Liu, **SimpleMKKM: Simple Multiple Kernel K-means**, IEEE TPAMI, 2023, 45(4): 5174–5186（CCF A 类期刊；arXiv:2005.04975）

本仓库是模式识别课程“文献复现与改进”作业的完整材料：报告、论文原文、可运行源代码、全部实验日志与插图。

---

## 一、做了什么

1. **理解**：从核对齐（kernel alignment）视角梳理 SimpleMKKM 的核心思想——把多核 k-means 写成核权重 γ 上的 min–max 问题
   `min_{γ∈Δ} max_{HᵀH=I} Tr(K_γ H Hᵀ)`，等价转化为可微的最优值函数 `J(γ)=Σ_{i≤k} λ_i(K_γ)`，用约简梯度 + 黄金分割线搜索求解，**无任何超参数**。
2. **复现**：用 Python（numpy/scipy）从零实现，并与作者公开的 MATLAB 代码在 **Flower17** 上交叉验证：
   - 两者目标函数曲线（37.578 → 27.343）与核权重 `σ=(0.0995, 0.1304, 0.0866, 0.1227, 0.3051, 0.1882, 0.0675)` 逐位一致；
   - Python 实现 ACC **58.17±1.67%**，官方 MATLAB **58.71±1.88%**，论文报告 58.9±1.3%；
   - 对照方法 Avg-KKM（50.78 vs 51.3）、MKKM（42.51 vs 43.9）同步复现。
3. **改进（F-SimpleMKKM）**：
   - ① 随机化截断特征分解（RSVD）替代每步精确特征分解；
   - ② 目标函数相对变化自适应早停（替代过严的权重变化停止准则）；
   - ③ 惯性引导的充分重启 IGR（在谱嵌入上做 200 次 k-means 取惯性最小）。
   - 结果：Flower17 上优化耗时 **192.4 s → 6.1 s（约 31 倍）**，ACC **58.17±1.67 → 59.67±0.36**（标准差降约 78%）；
     自建 Digits-MK 上同样提速约 20 倍（239.0 → 11.9 s）精度不变，IGR 在嵌入已稳定时无增益。
   - 报告还记录了 13 种未奏效的尝试（权重锐化、伪标签重对齐、核后处理等）并分析原因。

## 二、目录结构

```
.
├── README.md                                   # 本说明
├── 模式识别文献复现报告-2024040293-曾楷杰.docx    # 课程报告（26 页，14 图 7 表）
├── paper/
│   └── SimpleMKKM_TPAMI2023_arXiv2005.04975.pdf # 论文原文（arXiv 预印本）
├── code/                                       # 程序源代码
│   ├── simplemkk.py         # SimpleMKKM 的 Python 实现（预处理 / 谱解 / 约简梯度更新 / 主循环）
│   ├── improved.py          # F-SimpleMKKM：RSVD + 早停 + IGR
│   ├── evaluation.py        # ACC / NMI / Purity / ARI 与评测协议（行归一化 + k-means n_init=10 + 匈牙利匹配）
│   ├── datasets.py          # Flower17 读取（v7.3 HDF5）；Digits-MK 多核数据构造
│   ├── run_reproduce.py     # Flower17 复现：Avg-KKM、MKKM、SimpleMKKM
│   ├── run_improve.py       # 改进实验：python run_improve.py flower | digits
│   ├── explore_*.py         # 探索性实验（权重收缩、锐化、伪标签重对齐等）
│   ├── make_figures.py      # 生成报告数据图
│   ├── make_terminal_shots.py  # 把真实运行日志渲染为终端截图
│   ├── flower17_Kmatrix.mat # Flower17 的 7 个基核（1360×1360×7，90 MB，来自作者仓库）
│   ├── matlab_official/     # 作者公开 MATLAB 代码（原样）+ run_official_flower17.m + shim/randsample.m
│   ├── requirements.txt
│   └── README.md            # 源代码详细说明
├── figures/                                    # fig01–fig14 全部插图（PNG）
└── results/                                    # 全部实验 JSON 结果与运行日志
```

## 三、主要结果（Flower17，均值±标准差，%）

| 方法 | 来源 | ACC | NMI | Purity | ARI |
|---|---|---|---|---|---|
| Avg-KKM | 论文报告 | 51.3±1.4 | 49.9±0.9 | 52.3±1.2 | — |
| Avg-KKM | 本仓库（Python） | 50.78±1.07 | 49.48±1.01 | 51.78±0.98 | 32.10±1.08 |
| MKKM | 论文报告 | 43.9±1.7 | 44.6±1.3 | 45.3±1.5 | — |
| MKKM | 官方 MATLAB | 42.99±1.36 | 44.07±1.25 | 44.58±1.28 | 25.94±1.16 |
| MKKM | 本仓库（Python） | 42.51±1.70 | 43.58±1.19 | 44.17±1.59 | 25.65±1.22 |
| SimpleMKKM | 论文报告 | 58.9±1.3 | 57.3±0.8 | 60.2±1.4 | — |
| SimpleMKKM | 官方 MATLAB | 58.71±1.88 | 57.13±0.89 | 59.86±1.83 | 40.86±1.25 |
| SimpleMKKM | 本仓库（Python） | 58.17±1.67 | 56.84±0.67 | 59.35±1.58 | 40.45±1.03 |

### 改进消融（Flower17）

| 配置 | 外层轮数 | 特征分解次数 | 优化耗时 (s) | ACC |
|---|---|---|---|---|
| 原方法（精确特征分解，tol 1e-5） | 25 | 444 | 192.4 | 58.17±1.67 |
| + RSVD 随机化截断特征分解 | 20 | 356 | 7.9 | 58.89±1.82 |
| + 目标函数相对变化早停 | 13 | 260 | 6.1 | 59.42±1.18 |
| + 惯性引导充分重启 IGR（T=200，完整方法） | 13 | 260 | 6.1 + 1.7 | **59.67±0.36** |

## 四、如何运行

```bash
cd code
pip install -r requirements.txt

python run_reproduce.py        # ① Flower17 复现（约 3 分钟）
python run_improve.py flower   # ② 改进实验：Flower17 消融 + IGR 敏感性
python run_improve.py digits   # ③ 改进实验：自建 Digits-MK
python make_figures.py         # ④ 生成数据图
python make_terminal_shots.py  # ⑤ 生成终端截图

# 官方 MATLAB 代码交叉验证（需 MATLAB）
cd matlab_official
matlab -batch "run_official_flower17"
```

说明：
- `code/flower17_Kmatrix.mat` 来自作者仓库 <https://github.com/xinwangliu/SimpleMKKMcodes>（`datasets/` 目录），未做修改。
- `code/matlab_official/` 下为作者原代码，仅新增运行脚本 `run_official_flower17.m` 与 `shim/randsample.m`（本机 MATLAB 缺 Statistics Toolbox 时的替代实现）。
- 原提交压缩包 `2024040293-曾楷杰.zip`（报告 + 源代码 + 文献原文）另行提交至课程平台，本仓库为其可在线浏览的版本。
