# Mem-soul 2.0 Level-1.5 放大验证最终报告

2026 年 12 月 24 日 · 分支 `memsoul-2.0` · S1–S4

## 0　结论摘要

- **放大后 B 仍是当前最小、最强的构造。** N=128,K=16,d=32 时，单头类型私有 B 的 one-hop top1/all-top-M 为 1.0；局部修正仍能把置信度补高。
- **M≤8、L≤16 可放大。** 满配 N128/K16/d32/M8 的静态 all-top-M 0.982、局部 0.994；hard top1 在 L=16 仍 1.0，soft top4 在 L=16 降到 0.844/0.868。
- **B-MH 在放大后分层：** 每类型 4 头静态 0.977（接近单头），共享 A + type router 只有 0.116。多头本身不带来收益；共享头路由在放大后明显失效。
- **Tiny Transformer 可行但不如 B。** 固定 embedding 的 2 层 dense Transformer test accuracy 0.865（10 seeds）；稀疏 top-2 0.784、MoE 0.805、sparse+MoE 0.800（5 seeds）；B 为 1.000。训练 500 epoch 的 Tiny Transformer 只有 0.697。
- **baseline 在放大后仍一致：** 归一化 Hebbian one-hop 0.777、局部后 1.0；A 表格静态 0.008、局部后 1.0；TTT/Titans 在带例外任务上 final exception 0.889/0.009，B 局部 1.0。
- 结论限定于 N≤128,K≤16,d≤32,M≤8,L≤16 的合成任务和固定 token embeddings；**不是**真实 Transformer/自然任务上的普遍结论，**未写论文**。

## 1　S1：尺度/容量

设置：one-hop 循环关系，shifts \(2k+1+m\)，B 单头/无 bias/T=0.1；M≤4 用 top4，M=8 用 top8；5 seeds，最终关键配置 10 seeds。

| 配置 | N | K | d | M | 参数量 | static 正目标质量 | static all-top-M | local 正目标质量 | local all-top-M |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| fullM1（10 seeds） | 128 | 16 | 32 | 1 | 18432 | 0.414 | 1.000 | 0.917 | 1.000 |
| fullM8（10 seeds） | 128 | 16 | 32 | 8 | 18432 | 0.996 | 0.982 | 0.998 | 0.994 |

其他单种子扫描发现：

- N 32→64→128：static 正目标质量 0.453→0.299→0.261，all-top-M 始终 1.00；局部后 0.928→0.853→0.734。
- K 4→8→16：不出现可测干扰，单跳结果相同。
- d 32 在 N=128 时 0.414（优于 d=8/16 的 0.261/0.291）；但在 N=32 时严重过拟合（static all-top-M=0，局部后才恢复）。d 必须与数据量/正则匹配。
- M=2/4/8 的 static all-top-M 1.00/1.00/0.975（5 seeds，N=32）。

**结论**：B 的共享泛化保持到 N128/K16/d32/M8；N 增大降低置信度，容量受数据量约束，局部修正仍可补齐。

## 2　S2：多跳/序列长度

N=128,K=16,d=32，L=1,2,4,8,16；10 seeds。

| L | soft same acc / target_p | soft mixed acc / target_p | hard top-1 |
|---:|---:|---:|---:|
| 1 | 1.000 / 0.414 | 1.000 / 0.414 | 1.00 |
| 2 | 1.000 / 0.327 | 1.000 / 0.327 | 1.00 |
| 4 | 1.000 / 0.237 | 1.000 / 0.237 | 1.00 |
| 8 | 0.996 / 0.170 | 0.999 / 0.170 | 1.00 |
| 16 | 0.844 / 0.121 | 0.868 / 0.121 | 1.00 |

快痕迹（5 seeds）：L=2 target_p 0.327→0.353，衰减后 0.327；L=4 0.237→0.254，衰减后 0.237；hard top1 保持 1.0。

**结论**：hard top1 路径在放大后可组合到 L=16；soft top4 随长度稀释，L=16 accuracy 降到 0.844/0.868；快痕迹只提高置信度。长序列仍需要 hard/锐利路径。

## 3　S3：小型 Transformer/MoT

- 输入 `[source, type, readout]`，固定概念/类型/readout/位置 embedding；2 层、4 头、d_model=32、MLP 64。
- 只训练 Level-1 attention/MLP/readout 连接；不做本地学习/快痕迹。

| 模型 | 参数量 | test acc (seeds) | test target_p |
|---|---:|---:|---:|
| B 单头（S1） | 18432 | 1.000（10） | 0.414（top4） |
| Tiny Transformer dense | 18144 | 0.865（10） | 0.861 |
| Tiny Transformer dense, 500 epoch | 18144 | 0.697（5） | 0.651 |
| Tiny Transformer sparse top-2 | 18144 | 0.784（5） | 0.779 |
| Tiny Transformer MoE top-1 | 43560 | 0.805（5） | 0.800 |
| Tiny Transformer sparse+MoE | 43560 | 0.800（5） | 0.794 |

**结论**：固定 embedding 的小 Transformer 可以学，但当前 B 更强；dense attention 是 Transformer 变体中最好，稀疏 top-2/MoE 路由都没有提升。Tiny Transformer 没有本地学习/快痕迹，且训练预算长于 B；不能据此说 Transformer 架构本身不行，只能说在这个小任务/固定 embedding 设置下 B 的归纳偏置更合适。

## 4　S4：放大 baseline 与 10-seed 确认

### 4.1 尺度 baseline（5 seeds，N=128,K=16,d=32，无例外）

| 模型 | 指标 |
|---|---:|
| B 单头 | one-hop 1.000；target_p 0.414 |
| B-MH 每类型 4 头 | 静态 0.977；target_p 0.408 |
| B-MH 共享 A + type router 4 头 | 静态 0.116；target_p 0.098 |
| A 表格 train 后 | 静态 0.008；局部后 1.000 |
| Hebbian（归一化） | one-hop 0.777；局部后 1.000，target_p 0.965 |
| TTT / Titans-like（无例外） | static 1.000；final 1.000；target_p 0.416/0.414 |

### 4.2 带例外的尺度对比（5 seeds）

| 模型 | static in-rule/exception | final in-rule/exception | final target_p |
|---|---:|---:|---:|
| B 局部 | 1.000 / 0.000 | 1.000 / 1.000 | 0.917 / 0.902 |
| TTT | 1.000 / 0.000 | 0.928 / 0.889 | 0.381 / 0.348 |
| Titans-like | 1.000 / 0.000 | 0.999 / 0.009 | 0.414 / 0.018 |

**结论**：放大后 B-MH 每类型头仍接近单头；共享头 + type router 在放大后失效；Hebbian/A 仍符合 Level-1 的相对关系；带例外时 B 逐边局部记忆仍优于共享 fast-weight 的 TTT/Titans-like。

## 5　Level-1.5 结构结论

1. **B 继续保留**：单头、类型私有、无 bias、逐边局部修正、timer 快痕迹；M≤8、L≤16 的硬路径可放大。
2. **B-MH**：类型私有 4 头与单头接近，不增加收益；共享 A + type router 在放大后显著下降（0.116）。不能把共享多头作为默认。
3. **B-R**：hard top1 可组合 L=16；soft top4 在 L=16 降到 0.844/0.868；快痕迹提高置信度但不改变 hard accuracy。
4. **小型 Transformer/MoT**：固定 embedding dense Transformer 0.865，低于 B 1.000；稀疏/MoE 无收益。若后续换真实序列/自然任务，需重新评估。
5. **baseline**：归一化 Hebbian 仍强；A 表格不能泛化；TTT/Titans 的共享 fast-weight 在带例外时干扰明显。
6. **边界**：d 大需要更多数据；N 大降低置信度；共享单头容量在 M>4 饱和；soft 多跳需 hard/低温；所有结论受固定 embedding/合成任务限制。

## 6　未完成/限制

- 未做 key-value recall/induction/长序列的 Tiny Transformer 训练；当前 S3 是 3-token 关系任务。
- Tiny Transformer 没有本地推理学习/快痕迹；预算未完全对齐（B 500 epoch vs Tiny 2000 epoch）。
- 完整 PathNet/HAT/RigL、真实自然任务、Level-2 表征学习、跨类型/冲突目标尚未做。
- 没有写论文；短/长记忆与三系统仍归 mem-info。

## 7　文件

- 实验：`exp15_scale_up.py`、`exp16_multihop_scale.py`、`exp17_tiny_transformer.py`、`exp03_bmh.py`、`exp05_scan.py`、`exp08_hebbian.py`、`exp11_ttt.py`、`exp02_compare.py`
- 报告：E15、E16、E17 及本报告
- 结果：`memsoul-2.0/experiments/results/exp15_*`、`exp16_*`、`exp17_*`、`exp18_*`
- 规格：`memsoul-2.0-math-spec.md`（Level-1.5 节）
