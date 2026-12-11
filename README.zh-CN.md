# 复合材料分层严重度分级预测：论文方法修订版

[English](README.md)

本仓库提供超声 C 扫得到的分层严重度标签，以及论文 **Prior information-aided severity-graded fatigue delamination prognostics in composites** 方法的独立修订实现。模型采用 CNN、时间 Transformer 和解码器，预测未来四级空间分布，同时包含分层外轮廓和内部相对衰减等级。等级不等同于经过测量验证的真实分层深度。

默认使用 **550×150 标签、预设 100000 次终点、留一试样五折评估**。运行不依赖 CLIP 或网页程序；原实现保留在 Git 历史中。

## 数据约定

五个独立试样为 Exp1、Exp2、Exp3、Exp4、Exp7，分别有 12、10、10、10、11 帧，共 **53 帧**。第五折留出 Exp7。

- `feature_map+reconstruction/` 保存原始 550×150 标签与重建图。默认只读取这些标签，验证数组尺寸为 `[150,550]`。
- NPY 实际保存的是“**循环数字符串 → 二维整数标签图**”字典，不是预先构建的五通道张量。四个 one-hot 类别通道和一个循环通道在构建历史时生成。
- `APPENDIX/` 保存原始 C 扫图版。仓库没有包含原始 RGB 到标签的预处理源码，修订实现直接使用既有标签。
- `prognostics/data/` 及 `data_110/220/330/440/` 为历史分辨率版本，默认配置不读取这些目录。
- **Exp1 原 NPY 的 `"0"` 键作为初始 0 次观测**；`"50"` 键保留为独立的 50 次观测，不交换、不合并、不删除。

| 标签 | 原始 dB 档位 | 重建显示色 | 含义 |
|---|---|---|---|
| 0 | 0、−2、−4、−6 | 粉色 | 背景或轻微衰减 |
| 1 | −8、−10、−12、−14 | 黄色 | 较低衰减严重度 |
| 2 | −16、−18、−20、−22 | 青色 | 中等衰减严重度 |
| 3 | 小于 −22 | 灰色 | 较高衰减严重度 |

重建色仅表示类别，不能直接套用到所有原始 RGB 色值，也不代表已标定的分层深度。53 帧来自五个试样，不是 53 个独立实验样本。

## 安装与快速检查

使用 Python 3.8 或更高版本，建议独立虚拟环境。根据本机环境选择 CPU/CUDA 版 PyTorch，再安装依赖。

```bash
python -m pip install -r requirements.txt
python prognostics/U-Tprognostic.py audit
python prognostics/U-Tprognostic.py smoke --device cpu --history-frames 2 --output outputs/my_smoke
python -m pytest tests -q
```

`audit` 检查五个试样、53 帧、数据哈希、**48 个单步训练窗口**和五折划分。`smoke` 使用默认网络及完整空间尺寸完成一次前向、反向、参数更新与预测检查，不保存训练权重。GPU 检查可改用 `--device cuda`。

相对配置、数据及输出路径均按仓库根目录解析；可从其他工作目录用脚本绝对路径启动。已有结果拒绝覆盖，重跑请选择新输出路径。各子命令提供 `--help`。自定义配置写在子命令之前，例如 `python prognostics/U-Tprognostic.py --config config.json audit`。

## 训练、评估和预测

`config.json` 默认采用 **50 轮、Adam、学习率 0.0001、物理 batch=4、历史长度 10、D=256、两层 Transformer、8 个注意力头、FFN=1024**。CUDA 训练使用混合精度，CPU 使用 FP32。固定保存最终轮次，不使用留出试样挑选最佳轮次。

五折、单随机种子训练：

```bash
python prognostics/U-Tprognostic.py train --device cuda --seeds 42 --output outputs/baseline_seed42
```

五折、20 个随机种子实验（`0:20` 表示 0 至 19）：

```bash
python prognostics/U-Tprognostic.py train --device cuda --folds 1 2 3 4 5 --seeds 0:20 --output outputs/baseline_20seeds
```

单折训练、评估及预测示例：

```bash
python prognostics/U-Tprognostic.py train --device cuda --folds 1 --seeds 42 --output outputs/fold1
python prognostics/U-Tprognostic.py evaluate --checkpoint outputs/fold1/fold1_seed42.pt --output outputs/fold1_evaluation
python prognostics/U-Tprognostic.py predict --checkpoint outputs/fold1/fold1_seed42.pt --specimen "Exp 1" --origin 7500 --targets 17500 50000 100000 --output outputs/exp1_prediction
```

预测时必须选择留出当前试样的检查点。`predict` 只读取不晚于 `--origin` 的已知观测，按 `--targets` 指定节点递归；后一步加入前一步预测，不加入未来真实图像。不同目标节点计划可能得到不同递归轨迹。输出包括原始类别数组、元数据和重建 PNG。

**100000 次是预设观测终点，同时作为归一化常量与预测上界**，不是推断的失效寿命。目标节点需严格递增，晚于全部已知历史，且不超过该上界。

完整尺寸、10 帧、物理 batch=4 需要较多显存。显存不足时可显式采用：

```bash
python prognostics/U-Tprognostic.py train --device cuda --micro-batch-size 1 --seeds 42 --output outputs/microbatch_seed42
```

梯度累积保持有效 batch=4，但 BatchNorm 按微批统计，与物理 batch=4 不完全等价；记录中会保存这一设置。时间注意力的空间分块和可配置梯度检查点也用于降低内存开销。

## 修订内容与实现约定

| 项目 | 当前实现 |
|---|---|
| 短历史窗口 | 每试样全部 N−1 个单步转移；不足 10 帧时左补零，CNN 排除无效帧，注意力屏蔽补齐位置 |
| 目标循环 | 末个有效帧第五通道使用请求目标循环比例；前面帧保留观测循环比例 |
| 加权 CE | 目标背景权重 1，目标损伤权重 1.5 |
| Dice/Jaccard | 使用 1–3 级概率之和与二值目标损伤掩膜 |
| 严重度先验 | `mean(relu(last_labels - sum(c * P_c)))`，可反向传播 |
| 扩展先验 | 对训练目标损伤掩膜做水平 1×3、stride=1 膨胀，与连续损伤概率比较 |
| 递归 | 直接回填模型类别预测，不做逐像素 maximum 或强制扩展 |
| 指标 | 全图 CRA=1−平均绝对等级误差/3；1/2/3 级宏 F1、各级指标/支持数、二值重叠指标 |
| 汇总 | 只统计有效起点—目标组合，先在试样/种子内平均，再平衡试样；每折另报告跨种子样本标准差 |

期望类别值单调惩罚是对论文软先验的一种明确可微实现。目标时间融合层没有唯一的论文实现细节，本代码沿用原代码意图，将目标比例放入末个有效帧的第五通道。骨干遵循原代码及图 4 的两次池化设计，保留 Transformer 残差与 LayerNorm，不另外添加跨尺度拼接；解码 logits 恢复到原尺寸。

Damage-F1 固定平均 1、2、3 级。某类在预测和真实中均不存在时 F1 记 0，另给支持数标记，这是明确记录的空类约定。只有一个种子时样本标准差不可估计，记为 `null`。原始标签及偶发等级下降保留不变。扩展先验中的真实目标仅在训练使用，不进入预测输入。

## 验证状态与目录

修订实现已通过 **76 项测试**（Python 3.11 / PyTorch 2.2）。默认 D=256 网络在 Python 3.8 / PyTorch 1.11 / RTX 3060 Laptop GPU 上，以完整 550×150 尺寸和两张有效历史帧完成真实前向、反向、参数更新及命令行预测检查。

这些检查验证程序执行与数据/指标行为，不等于完成 50 轮、五折、20 种子的研究实验，也不代表已复现论文数值。仓库未附已训练的研究检查点。

| 路径 | 用途 |
|---|---|
| `prognostics/U-Tprognostic.py` | `audit/smoke/train/evaluate/predict` 入口 |
| `prognostics/paper_baseline/` | 独立数据、网络、损失、指标和运行模块 |
| `config.json` | 默认配置 |
| `feature_map+reconstruction/` | 原始 550×150 标签和重建图 |
| `tests/` | 数据、补齐、梯度、指标、递归因果性和可移植性测试 |
| `prognostics/run_tu.sh` / `run.cmd` | Shell 和 Windows 启动脚本 |

## 引用与联系

使用数据或方法时，请引用相关工作：

- **Prior information-aided severity-graded fatigue delamination prognostics in composites.**
- **Particle filter-based delamination shape prediction in composites subjected to fatigue loading.**
- **Multiple local particle filter for high-dimensional system identification.**

联系邮箱：yuanjing930418@gmail.com。
