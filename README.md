# When Consensus Is Not Enough: Information Retention across Homophily Regimes in Streaming Hypergraphs

**[English](README.en.md) | 中文**

本仓库是论文 **When Consensus Is Not Enough: Information Retention across Homophily Regimes in Streaming Hypergraphs** 的 StreamHyperHA 实现，提供统一的 LP、HP 和 Dual 训练入口、因果事件门控、验证集网格搜索，以及 Primary School、High School 和 Congress 三个处理后的真实时间戳超图流。

## 1. 实现概述

- **统一骨干**：MH-GRU 在每个时间戳先预测、后更新；同一时间戳的事件同步提交，避免事件间信息泄漏。
- **稀疏双频响应**：在当前事件及其严格历史局部超图上计算归一化低频响应与互补高频响应，不做团展开，也不构造全局稠密关联矩阵。
- **三种变体**：`lp` 仅启用低频分支，`hp` 仅启用高频分支，`dual` 同时启用两个分支；默认 `dual`。
- **事件门控**：默认开启。门控使用局部高频能量、节点信号与低频响应的一致性，以及预测前的因果状态。门控最后一层零初始化，因此初始门值为 0.5；Dual 在初始化时与无门控双频模型一致。
- **可复现训练**：默认使用 42、43、44 三个随机种子，按多种子平均验证指标选参，并报告均值和标准差。GPU 显存不足时自动从头在 CPU 重跑当前配置。

## 2. 环境与快速开始

建议使用 Python 3.10 或更高版本。先根据平台安装 PyTorch；已有 CUDA 版 PyTorch 时无需替换为 CPU 版本。

```bash
pip install -r requirements.txt
```

查看默认网格规模，不启动训练：

```bash
python run.py --dry-run
```

> **注意：**直接执行 `python run.py` 会在 Primary School 上以默认 Dual 变体运行 6,480 组配置 × 3 个种子，共 19,440 次训练。完整搜索计算量较大；调试请使用下面的 `smoke` 或 `none` 模式。

快速检查数据、缓存、前向传播、反向传播和结果保存：

```bash
python run.py --search smoke --max-epochs 2 \
  --max-train-batches 8 --max-eval-batches 4 \
  --output-root runs_smoke
```

只训练一组默认参数：

```bash
python run.py --search none
```

对三个数据集依次执行完整默认搜索：

```bash
python run.py --dataset all
```

## 3. 数据集

### 3.1 来源与构造

时间事件来自 Cornell Temporal Higher-Order Network 数据页及其 ScHoLP 镜像，类别标签来自 HypergraphModularity 标注数据：

- Primary School：[时间事件](https://www.cs.cornell.edu/~arb/data/contact-primary-school/)；[类别标签](https://www.cs.cornell.edu/~arb/data/contact-primary-school-labeled/)。
- High School：[时间事件](https://www.cs.cornell.edu/~arb/data/contact-high-school/)；[类别标签](https://www.cs.cornell.edu/~arb/data/contact-high-school-labeled/)。
- Congress：[Congress Bills 时间事件](https://www.cs.cornell.edu/~arb/data/congress-bills/)；党派标签来自 [HypergraphModularity](https://github.com/PhilChodrow/HypergraphModularity)，不是 ScHoLP 的议员 ID—姓名映射。
- [ScHoLP-Data](https://github.com/arbenson/ScHoLP-Data) 提供时间事件镜像。

处理规则如下：

1. 读取每条带时间戳的原始超边，删除单节点事件；这三个发布流实际无需删除单节点事件。
2. 按时间戳稳定排序，同一原始时间戳的事件保持为同一个同步批次。
3. 将节点和类别编号转换为从 0 开始的连续索引；每条事件至少保留两个不同节点。
4. Primary／High 的节点类别为班级元数据；Congress 的节点类别为党派元数据。标签是静态节点属性，不是逐事件变化的标签。
5. 使用带标签静态超边与时间事件中的唯一超边进行节点 ID 对齐检查；三个流的匹配比例均为 100%。
6. 时间按唯一时间戳顺序划分为 70%／10%／20% 的训练、验证和测试区间，同一时间戳不会跨区间。
7. 节点以种子 42 进行类别分层的 40%／20%／40% 训练池、验证池和测试池划分。默认可见标签率为训练池的 40%，验证和测试标签不参与训练或因果状态更新。
8. 为诊断分布，将完整流按唯一时间戳分位数划分为 10 个不重叠时间窗。逐窗数值见 `data/window_statistics.csv`。

### 3.2 规模与分布统计

| 数据集 | 节点 | 时间事件 | 节点—事件关联 | 类别 | 唯一时间戳 | 平均事件大小（范围） |
|---|---:|---:|---:|---:|---:|---:|
| Primary School | 242 | 106,879 | 223,998 | 11 | 3,100 | 2.096（2–5） |
| High School | 327 | 172,035 | 352,718 | 9 | 7,375 | 2.050（2–5） |
| Congress | 1,718 | 105,929 | 799,340 | 2 | 5,646 | 7.546（2–25） |

下表中的 \(H_{\mathrm{edge}}\) 和 \(H_{\mathrm{node}}\) 是 **10 个时间窗的算术均值**，与直接对完整流计算一次的整体值略有区别。\(A_{\mathrm{edge}}\) 和 \(A_{\mathrm{node}}\) 是相邻窗口相应同配率绝对变化的均值，越大表示时间轨迹越不平稳。

| 数据集 | 窗口均值 \(H_{\mathrm{edge}}\) | 窗口均值 \(H_{\mathrm{node}}\) | \(A_{\mathrm{edge}}\) | \(A_{\mathrm{node}}\) | 分布特征 |
|---|---:|---:|---:|---:|---|
| Primary School | 0.744 | 0.746 | 0.230 | 0.215 | 整体偏高同配，但窗口间变化显著，包含低同配区间 |
| High School | 0.942 | 0.920 | 0.038 | 0.033 | 强同配且相对平稳 |
| Congress | 0.616 | 0.651 | 0.015 | 0.012 | 中等／弱同配且时间轨迹平稳 |

完整流直接计算的整体 \(H_{\mathrm{edge}}\)／\(H_{\mathrm{node}}\) 分别为：Primary **0.7373／0.7443**，High **0.9438／0.9197**，Congress **0.6187／0.6523**。完整精度、类别计数和时间范围见 `data/statistics.json`。

### 3.3 数据划分

| 数据集 | 训练事件 | 验证事件 | 测试事件 | 训练池节点 | 验证池节点 | 测试池节点 |
|---|---:|---:|---:|---:|---:|---:|
| Primary School | 75,234 | 12,391 | 19,254 | 93 | 44 | 105 |
| High School | 129,898 | 12,615 | 29,522 | 127 | 60 | 140 |
| Congress | 71,245 | 9,468 | 25,216 | 687 | 343 | 688 |

### 3.4 文件格式

```text
data/
├── statistics.json
├── window_statistics.csv
└── processed/
    ├── contact-primary-school/
    ├── contact-high-school/
    └── congress-bills/
        ├── stream.npz
        ├── splits.npz
        └── label_masks.npz
```

- `stream.npz`：`event_nodes` 为拼接的节点 ID，`event_ptr` 为 CSR 风格事件偏移，`times` 为非递减时间戳，`labels` 为节点类别，`label_names` 为类别名称。
- `splits.npz`：`time_split` 和 `node_masks` 中的 0／1／2 分别表示训练／验证／测试。
- `label_masks.npz`：`rate_5`、`rate_10`、`rate_20`、`rate_40` 是训练池内的可见标签掩码；`--label-rate 100` 直接使用整个训练池。

## 4. 统一接口

### 4.1 LP、HP 和 Dual

```bash
# 默认 Dual + 事件门控
python run.py --search none --variant dual

# 仅低频或仅高频，仍使用事件门控
python run.py --search none --variant lp
python run.py --search none --variant hp

# 关闭事件门控，用于机制对照
python run.py --search none --variant dual --no-event-gate
```

数据集可使用完整名称或短别名 `primary`、`high`、`congress`：

```bash
python run.py --dataset high --search none
python run.py --dataset congress --search none
```

### 4.2 Python 接口

```python
from streamhyperha import EventStream, StreamHyperHA

stream = EventStream.load("data/processed/contact-primary-school/stream.npz")
model = StreamHyperHA(
    num_classes=stream.num_classes,
    hidden_dim=64,
    dropout=0.2,
    variant="dual",       # "lp"、"hp" 或 "dual"
    event_gate=True,
)
```

`streamhyperha.trainer.ExperimentConfig` 是完整训练配置；`streamhyperha.trainer.run_with_fallback(config)` 可直接运行一个配置。数据、缓存、模型、引擎和评估分别位于独立模块，便于复用。

## 5. 网格搜索与调参

### 5.1 默认扩展网格

原实验结构搜索包含 3 个历史长度 × 3 个半衰期，共 9 组。本仓库默认进一步联合搜索八类核心参数，共 **6,480 组**：

| 参数 | 默认值列表 | 含义 |
|---|---|---|
| `history_k` | 3, 5, 10, 16 | 每个当前节点检索的最近历史事件数 |
| `half_life_scale` | 0.25, 0.5, 1.0, 2.0, 4.0 | 历史衰减半衰期相对训练时间戳间隔中位数的倍数 |
| `max_local_edges` | 128, 256 | 每个事件的局部超图边数上限，包含当前事件 |
| `hidden_dim` | 32, 64, 96 | 节点记忆与分支隐藏维度 |
| `dropout` | 0.1, 0.2, 0.3 | Dropout 比例 |
| `learning_rate` | 0.0003, 0.001, 0.003 | AdamW 学习率 |
| `weight_decay` | 0.0, 0.0005, 0.005 | 普通参数权重衰减；零初始化频带增益不做权重衰减 |
| `tbptt` | 8, 16 | 截断反向传播的时间戳批次数 |

最大训练轮数默认 30，早停等待默认 8 轮。训练随机种子默认为 **42、43、44**。每组配置先在全部种子上训练，按平均验证指标选参；最佳配置再在全部种子上分别重建因果状态并评估测试集，最终报告均值和总体标准差。

```bash
# 自定义多个种子
python run.py --seeds 42 43 44 2026 2027

# 只使用一个种子
python run.py --seeds 42
```

### 5.2 搜索模式

```bash
# 完整扩展网格
python run.py --search extended

# 小规模四组网格，仅用于流程检查
python run.py --search smoke

# 单组参数，不搜索
python run.py --search none --history-k 5 --half-life-scale 1.0

# 只检查组合数
python run.py --search extended --dry-run

# 调试时限制任务数；这不是完整搜索
python run.py --search extended --max-combinations 8
```

默认从已有 `metrics.json` 断点续跑。需要强制重算时添加 `--no-resume`。`--max-train-batches` 和 `--max-eval-batches` 只用于调试，会截断时间区间，不应用于正式结果。

### 5.3 自定义网格

复制并修改 `configs/extended_grid.json`，然后运行：

```bash
python run.py --grid-config configs/my_grid.json
```

JSON 中未列出的维度保持命令行值或默认配置。例如只精调历史参数：

```json
{
  "history_k": [4, 5, 6, 7, 8],
  "half_life_scale": [0.6, 0.8, 1.0, 1.25, 1.5]
}
```

`--selection-metric occurrence` 默认按验证 occurrence macro-F1 选参，也可改为 `node` 或 `mean`（两种 macro-F1 的算术均值）。常用设备参数为 `--device auto`、`--device cpu`、`--device cuda` 和 `--device cuda:0`。

## 6. 输出

```text
runs/
├── cache/                         # 各数据集可复用的严格历史结构缓存
└── <dataset>/
    ├── <variant>/                 # 单组运行；网格最佳配置目录为 best/
    │   ├── seed_summary.json      # 多种子均值、标准差和各种子结果
    │   └── seed42/                # 其他种子使用对应 seed<N>/ 目录
    │       ├── best.pt
    │       ├── config.json
    │       ├── history.json
    │       ├── metrics.json
    │       ├── environment.json
    │       ├── test_predictions.npz
    │       └── test_diagnostics.npz
    └── grid_search/
        ├── summary.json
        ├── summary.csv
        ├── best_validation_config.json
        ├── best_result.json
        └── runs/                  # 每组配置的多种子验证运行及断点记录
```

每个种子的 `metrics.json` 同时报告 occurrence macro-F1 和 node-aggregated macro-F1；`seed_summary.json` 汇总各次运行及均值／标准差。结构缓存不包含模型记忆、标签历史或预测结果，可以跨轮次复用；每次训练仍从初始因果状态开始。

## 7. 引用与许可

代码采用 MIT License。发布或使用时请引用上述论文及原始数据集论文。原始时间数据页面要求引用其数据来源，但未明确给出统一的再分发许可；公开上传处理后的数据前，请确认上游授权条件。代码许可不自动替代原始数据许可。
