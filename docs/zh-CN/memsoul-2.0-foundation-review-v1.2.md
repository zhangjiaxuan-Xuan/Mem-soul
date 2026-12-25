# Mem-soul 2.0 基础阶段 Review v1.2（E1–E83）

2026 年 12 月 25 日 · 分支 `memsoul-2.0` · goal paused

## 0　当前快照

- 最新提交：`3f4e569`。
- 实验覆盖：E1–E17、E19–E83；报告 78 份左右；结果 JSON 约 1000 个。
- 全部实验索引：
  [memsoul-2.0-experiment-index.md](memsoul-2.0-experiment-index.md)。
- 原始结果目录：`memsoul-2.0/experiments/results/`。
- 当前单元文档：
  [memsoul-2.0-activation-unit-v1.md](memsoul-2.0-activation-unit-v1.md)。
- 基础优先级：
  [memsoul-2.0-foundation-priority.md](memsoul-2.0-foundation-priority.md)。
- 真实数据（DROID / ESC-50 / Touch and Go / RH20T）仍暂缓。
- goal 已 paused；没有运行中的训练任务。

## 1　项目逻辑

核心假设：

- 激活系统不是 Transformer 的外挂存储器，而是计算/记忆/局部学习/路由的共同原语；
- shared compute、local memory、online learning、fast trace/router 在功能上统一；
- 不要求单一 kernel；允许快/慢、局部/共享、多因子/多路径，由训练决定；
- 目标域是连续 sensorimotor 流、实时世界模型/机器人；
- 不新增神经元、不训练外部表征、不写论文；
- 短/长记忆与三系统归 mem-info。

当前经过 E59–E83 后，最明确、证据最强的形态是 **co-design**：

> **冻结 base Transformer + base-hidden self-supervised gate + per-mode online residual**。

它不是“activation-only 替代 Transformer”，而是：

- base T 提供稳定上下文表示与实际预测；
- hidden-state gate 从 base T 表示中推断 hidden mode；
- per-mode residual 在测试时提供局部动态修正；
- EM experts 只在 gate 预训练阶段使用，不是最终推理必需组件。

## 2　我做的修改（E58–E83 重点）

### 2.1 速度与工具

- 新增 `src/fast_activation.py`：HMM-EM、filter targets、GRU router、residual evaluation 全部批量化/向量化；
- 新增 `src/parallel_seeds.py`：多 seed 并行，每个 seed 独立 JSON；
- E61 将 activation 的逐 episode Python 循环替换为批量 GPU 实现：
  - 5 seeds 并行 wall time 约 **7.39 s**；
  - 旧慢路径每 seed 的 activation/eta 阶段约 600+ s；
- E58 做了 CPU/GPU 自动设备选择/校准实验；但完整 calibrated 选择尚未接入统一训练入口；
- E62–E83 已使用 fast pipeline + GPU。

### 2.2 归因与表示

- E59–E70：
  - base T hidden mode probe 0.9968；
  - hidden gate 从 true-label → filter teacher → self-supervised mixture MSE；
  - gate accuracy 从 0.9115（filter）提升到 0.9963（self-supervised）；
  - T_local（hidden gate + residual）接近 oracle；
- E67：
  - GRU router 在 drift stream 上只有 0.7053；
  - oracle gate 下 T_local 大幅改善，router 是主要瓶颈；
- E68/E70：
  - true-label gate 与 self-supervised gate 性能几乎相同；
  - 不需要独立 GRU router。

### 2.3 训练稳定性

- E71：去掉 EM、随机 jointly train gate+experts 不稳定，gate accuracy 0.6306；
- E72：EM warm-up + joint fine-tune 稳定，gate accuracy 0.998；多重启选最佳失败（0.6353）；
- E74：K=4 下 EM warm-up 把 gate accuracy 从 0.9221 提到 0.9829；
- 结论：EM/EM warm-up 仍是当前最稳定的初始化/对称性破缺机制；完全去掉 EM 尚未解决。

### 2.4 泛化/鲁棒性

- E65：跨 episode 持续状态；
- E73/E74：K=4；
- E75：非线性动力学；
- E76：noise σ=0.1 与单维 mask；
- 以上 5-seed 结果均支持 base T + hidden self-supervised gate + local residual 优于 frozen T 和 TTT 对照。

### 2.5 闭环控制

- E77：hidden-context 闭环控制，T_local 明显优于 T_only 和 oracle 之间；
- E78：闭环 full TTT 反而非常差；
- E79：训练动作分布覆盖；
- E80–E82：clean DAgger、drift DAgger、two-round DAgger；
- E83：用 validation 选择是否开启 residual，5/5 seeds 都选择开启，但 test 上 T_only final 更低；
  **说明 residual 不是无条件有益**。

## 3　当前最关键的实验数据

### 3.1 3-mode linear，E70

| 模型 | clean | drift | return |
|---|---:|---:|---:|
| T_only | 0.02577 | 0.03526 | 0.02541 |
| **T_local_selfsup** | **0.00574** | **0.00692** | **0.00714** |
| TTT lr=1e-4 | 0.01297 | 0.01424 | 0.01230 |
| TTT lr=1e-3 | 0.04664 | 0.01823 | 0.02172 |

- gate accuracy 0.9963；
- E63：高 lr TTT 出现灾难性遗忘；T_local 没有。

### 3.2 跨 episode，E65

| 模型 | clean | drift | return |
|---|---:|---:|---:|
| T_only | 0.02577 | 0.03526 | 0.02541 |
| T_shared | 0.02019 | 0.02564 | 0.01975 |
| **T_local** | **0.01088** | **0.01833** | **0.01196** |
| TTT lr=1e-3 | 0.04664 | 0.01823 | 0.02172 |

### 3.3 泛化

| 设置 | gate accuracy | T_local clean/drift/return |
|---|---:|---:|
| K=4, E73 | 0.9221 | 0.00725 / 0.00938 / 0.00884 |
| K=4 + EMwarm, E74 | 0.9829 | 0.00617 / 0.00805 / 0.00806 |
| nonlinear, E75 | 0.9983 | 0.00643 / 0.00650 / 0.00695 |
| noise/mask, E76 | 0.996/0.996/0.997 | 见 E76 |

### 3.4 闭环

| 模型 | pre | post | final | action energy |
|---|---:|---:|---:|---:|
| E77 T_local | 0.217 | 0.153 | 0.062 | 1.69 |
| E77 T_only | 0.682 | 0.536 | 0.324 | 2.55 |
| E78 TTT lr=1e-4 | 0.724 | 0.871 | 0.957 | 3.96 |
| E81 drift DAgger T_local | 0.104 | 0.034 | **0.016** | 0.86 |
| E82 two-round T_local | 0.085 | 0.038 | 0.027 | 0.77 |
| E82 two-round T_only | 0.098 | 0.037 | **0.019** | 0.77 |
| oracle | 0.065 | 0.017 | 0.007 | 0.11 |

## 4　目前可以说什么

可以较有把握地说：

1. **base Transformer 学到了 hidden context 的稳定信息**：mode probe 约 0.997；随机 T 约 0.42。
2. **base T hidden state 可以做 hidden mode gate**：self-supervised gate accuracy 0.996，不需要真实 mode 标签或 filter teacher（但仍需 EM experts 做自监督 teacher）。
3. **冻结 base T + per-mode local residual** 在 drift / 跨 episode / K=4 / 非线性 / noise/mask / 闭环中都优于 frozen T 和 full TTT。
4. **高 lr TTT 会出现灾难性遗忘**；T_local 通过冻结 base T 保留稳定结构。
5. **EM warm-up/joint fine-tune** 目前是最稳定的 gate 训练方式；完全去掉 EM 的 joint training 还不稳定。
6. **residual 不是无条件有用**：在 E82 中，随着 base T 被更多闭环数据训练，T_only 的 final 优于 T_local；E83 的 validation 选择没有预测到这一点。
7. **闭环中 T_local 明显优于 T_only 和 full TTT**，但离 oracle 仍有明显差距。

## 5　仍然不能说/尚未解决

1. **不能说已经完全去掉手工设定**：EM experts、EM warm-up 仍然存在；
2. **不能说 activation 已经独立优于强 Transformer**：现在的证据是“base T + activation residual”的 co-design；
3. **不能说 residual 应永远开启**：E82/E83 显示它可能冗余/有害；
4. **不能说验证集选择可靠**：E83 的 validation-selected residual 失败；
5. **闭环只有简单 2D 控制**，没有安全/约束/跟踪；
6. **真实高维数据未恢复**；
7. **短/长记忆与三系统**按约定归 mem-info。

## 6　当前最简洁的单元

\[
\hat y_t^{T}=T(\phi_{0:t}),\quad
g_t=\operatorname{softmax}(W_g h_t+b_g)
\]

\[
\hat y_t=\hat y_t^{T}+\sum_k g_{t,k} R_k^{(t)}\phi_t
\]

\[
R_k^{(t+1)}=R_k^{(t)}+\eta g_{t,k}(y_t-\hat y_t)\phi_t^\top
\]

预算（horizon=120）：

| 部分 | 参数 | 持久状态 |
|---|---:|---:|
| base T | 29,570 | 0 |
| hidden gate | 99 | 0 |
| per-mode residual | 30 | 30 |
| 总 | 29,699 | 30 |
| TTT | 29,570 | 全部参数更新 |

## 7　方向选项（需要你决定）

### A. 继续 EM-free / validation 基础（推荐）

- 研究正交/谱/k-means/可辨识性初始化；
- 研究更强无标签 gate；
- 研究 residual 的 validation 开关和更多闭环数据；
- 真实数据继续暂缓。

### B. 小规模真实数据 smoke test

- 只做 DROID/ESC-50 小规模验证；
- 不做大规模训练；
- 需要你明确解除此前真实数据暂停。

### C. 先停在 v1.2，不再继续实验

- 保持当前基础结果、文档和工具；
- 由你 review 后决定下一步。

## 8　文件入口

- [当前激活单元 v1](memsoul-2.0-activation-unit-v1.md)
- [基础工作优先](memsoul-2.0-foundation-priority.md)
- [全部实验索引](memsoul-2.0-experiment-index.md)
- [E83 validation residual 选择](memsoul-2.0-experiment-83-residual-selection.md)
- [E82 two-round DAgger](memsoul-2.0-experiment-82-dagger-two-round.md)
- [E81 drift DAgger](memsoul-2.0-experiment-81-dagger-drift.md)
- [E80 clean DAgger](memsoul-2.0-experiment-80-dagger.md)
- [E77 闭环控制](memsoul-2.0-experiment-77-closed-loop.md)
- [E75 非线性](memsoul-2.0-experiment-75-nonlinear.md)
- [E70 自监督 hidden gate](memsoul-2.0-experiment-70-selfsup-gate.md)
- [E65 跨 episode](memsoul-2.0-experiment-65-continual.md)
- 原始结果：`memsoul-2.0/experiments/results/`
