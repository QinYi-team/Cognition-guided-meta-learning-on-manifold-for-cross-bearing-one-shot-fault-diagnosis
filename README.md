# Cognition-guided-meta-learning-on-manifold-for-cross-bearing-one-shot-fault-diagnosis

> Official PyTorch implementation of the paper  
> "Cognition-guided meta-learning on manifold for cross-bearing one-shot fault diagnosis"
> Qijun Wen, Jun Luo, Yi Qin  
> *IEEE Transactions on Systems, Man, and Cybernetics: Systems*

---

# 📖 简介 | Introduction

CGML 是一个面向跨轴承、跨工况单样本（one-shot）故障诊断的元学习框架。它不依赖传统的欧氏距离建模，而是在Grassmann 流形上构建类原型并进行度量，从而在极少样本下获得更强的泛化与判别能力。

CGML is a meta-learning framework for cross-bearing, cross-working-condition one-shot fault diagnosis. Instead of Euclidean modeling, it builds class prototypes and measures similarity on the Grassmann manifold, which brings better generalization and discrimination under extremely scarce samples.

---

# 🔧 方法概览 | Method Overview

CGML 包含三个关键组件（no formulas here, details in the paper）：

1. 认知原型 | Cognitive Prototypes (CP) 
   为每个故障类别维护一个可学习的原型（跨任务共享），而不是仅由当前任务的少量支持样本临时计算。这样可减少小样本带来的原型偏差，并保留全局任务分布中的通用元知识。

   A learnable, task-shared prototype per class, rather than one computed only from the few support samples of the current task. This reduces prototype bias from small samples and preserves generic meta-knowledge across tasks.

2. 认知自适应因子 | Cognition Adaptive Factor (CAF)  
   一个可学习的标量阈值，初始化与 shots 数量相关（shot 越少，阈值越大），在训练中自适应更新。它同时出现在两处损失中：内循环适应损失（只在特征与原型距离超过阈值时才施加梯度）和类间分离损失（保证不同类原型之间保持足够间隔），从而动态调节模型对支持集的拟合强度。

   A learnable scalar threshold, initialized based on the number of shots (fewer shots → larger threshold) and updated adaptively. It appears in both the inner-loop adaptation loss (gradients only when feature–prototype distance exceeds the threshold) and the inter-class separability loss (enforcing a margin between class prototypes), dynamically regulating how strongly the model fits the support set.

3. 黎曼度量驱动策略 | Riemannian Metric-Driven Strategy (RMDS)
   将每个特征向量视为一维子空间，映射为投影矩阵（Grassmann 流形 G(1,d) 上的点），用投影距离（Frobenius 范数形式）做度量。该距离对向量尺度不敏感，能更好地反映子空间方向差异，适合跨域场景下的尺度差异。

   Each feature vector is treated as a 1-D subspace and mapped to its projection matrix (a point on the Grassmann manifold G(1,d)). The projection distance (Frobenius norm form) is used as the metric, which is invariant to vector scale and better captures subspace-direction differences — suitable for cross-domain scenarios with scale discrepancy.

---

# 📂 仓库结构 | Repository Structure

```text
CGML/
├── Data/                # 数据集目录 / Dataset directory
├── Proposed.py          # CGML 核心实现（模型、训练与内循环适应）/ CGML main implementation (model, train, fast_adapt)
├── data.py              # 数据加载与 Meta_Dataset（train / validation）/ Dataset loading and Meta_Dataset (train / validation)
├── model.py             # 特征提取器 / Feature extractor
├── path.py              # 路径与运行配置 / Path and runtime configuration
└── README.md            # 项目说明文档 / Project documentation

---

# ⚙️ 环境依赖 | Requirements

- Python 3.8+
- PyTorch ≥ 1.10
- learn2learn
- numpy, scikit-learn, matplotlib, scipy

安装示例 | Installation example:

```bash
pip install torch learn2learn numpy scikit-learn matplotlib scipy
```
---

# 🗂️ 数据集 | Datasets

论文在跨轴承（不同设备）与跨工况（不同负载/转速）场景下进行单样本故障诊断实验。请准备源域与目标域数据，并按 `data.py` 中的 `Meta_Dataset` 接口组织：

- 训练集（source domain）：用于构建 meta-training 任务
- 验证/测试集（target domain）：用于 meta-testing 评估

The paper evaluates on cross-bearing (different machines) and cross-working-condition (different load/speed) one-shot settings. Prepare source-domain and target-domain data following the `Meta_Dataset` interface in `data.py`:

- Training set (source domain) for meta-training tasks
- Validation/test set (target domain) for meta-testing evaluation

---

# 🚀 快速开始 | Quick Start

```bash
python Proposed.py
```

在 `Proposed.py` 末尾修改配置即可切换 N-way / K-shot：

```python
Model = CGRML_Model(ways=4, shots=1)   # 4-way 1-shot
Model.train()
```

关键超参数（位于 `CGRML_Model.__init__`，可自行调整）：

| 参数 | 默认值 | 说明 / Description |
|---|---|---|
| `inter_loss` | 0.1 | 内循环学习率 / inner-loop learning rate |
| `outer_loss` | 0.0001 | 外循环（元）学习率 / outer-loop (meta) learning rate |
| `CAF_lr` | 0.1 | CAF 学习率 / CAF learning rate |
| `Epochs` | 10 | 训练轮数 / training epochs |
| `meta_batch_size` | 30 | 每轮元任务数 / meta-tasks per epoch |
| `adaptation_steps` | 16 | 内循环适应步数 / inner-loop adaptation steps |
| `dim` | 24 | 嵌入维度 / embedding dimension |

---

# 📌 说明 | Notes

- 代码为算法主干实现，`data.py` 与 `model.py` 需根据实际数据集与网络结构补充。
- 若用于其他数据集，只需替换 `Meta_Dataset` 与 `Net4CNN`，无需改动 `Proposed.py` 的核心逻辑。
- This repository provides the core algorithmic implementation. Please supply your own `data.py` and `model.py` according to your dataset and backbone.
- To adapt to other datasets, only `Meta_Dataset` and `Net4CNN` need to be replaced; the core logic in `Proposed.py` stays unchanged.

---

# 📚 引用 | Citation

如果本代码对您的研究有帮助，请引用：

If you find this code useful in your research, please cite:

```bibtex
@article{wen2025cgml,
  title   = {Cognition-guided meta-learning on manifold for cross-bearing one-shot fault diagnosis},
  author  = {Wen, Qijun and Luo, Jun and Qin, Yi},
  journal = {IEEE Transactions on Systems, Man, and Cybernetics: Systems},
  year    = {2026}
}
```

---

# 📬 联系 | Contact

- Qijun Wen — wenqijun@stu.cqu.edu.cn
- Jun Luo — luojun@cqu.edu.cn
- Yi Qin — qy_808@cqu.edu.cn

State Key Laboratory of Mechanical Transmission for Advanced Equipment, Chongqing University, China

---
