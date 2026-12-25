# Mem-soul 2.0 当前激活单元 v1（co-design）

2026 年 12 月 25 日 · 基于 E59–E76

## 1　定位

> **注意：本文档的 v1 是 1+1 验证阶段的诊断性混合结构，不是最终 integrated 架构。**
> 最终目标是把 activation 作为 Transformer block 内部的计算过程；见
> [共识设计与 v1 复核计划](memsoul-2.0-consensus-design-and-v1-plan.md)。

当前最稳定的单元不是单独替代 Transformer，而是：

> **冻结的 Transformer 提供稳定上下文表示；activation 部分提供可在线更新的局部状态与门控。**

它目前是一个 co-design，不是已证明的独立新算子。

## 2　结构与状态更新

### 2.1 base Transformer

- 输入：连续状态/动作历史 \(\phi_t=[x_t,u_t,1]\)（hidden context 时无 cue）；
- 训练 clean；测试时冻结；
- 输出：\(\hat y_t^{T}\)，并暴露 hidden state \(h_t\)。

### 2.2 gate

- 输入 base T hidden state；
- 输出 3 类（或 K 类）softmax：
  \[
  g_t=\operatorname{softmax}(W_g h_t+b_g)
  \]
- gate 训练不需要真实 mode 标签：
  - EM experts \(W_k\) 在 clean 上用无标签 HMM-EM 得到；
  - 自监督目标：\(\hat y_t=\sum_k g_{t,k} W_k\phi_t\)，最小化 MSE（E70）；
  - optional：EM 初始化后，对 gate 与 experts 做 joint fine-tune（E72/E74）。

### 2.3 per-mode local residual

\[
\hat y_t
=\hat y_t^{T}
+\sum_{k=1}^{K} g_{t,k}\,R_k^{(t)}\phi_t
\]

在线更新（只使用已观测 \(y_t\)）：

\[
R_k^{(t+1)}
=
R_k^{(t)}
+\eta\,g_{t,k}(y_t-\hat y_t)\phi_t^\top
\]

- 每个 mode 一个 \(2\times5\) residual（30 params）；
- 状态跨 episode 可保留（E65）；
- 不需要独立 GRU router；
- gate 选择 local residual；base T 提供稳定上下文。

## 3　当前默认流程

1. clean 上训练 base Transformer；冻结；
2. clean 上用无标签 HMM-EM 得到 experts；
3. 用 EM experts 的 mixture MSE 训练 hidden gate；
4. 可选 EM warm-up 后 joint fine-tune；
5. 测试时：
   - base T 预测；
   - gate 从 base T hidden 产生；
   - per-mode residual 按预测误差在线更新；
   - 不使用真实 mode 标签、不使用 filter teacher、不使用独立 GRU router。

## 4　预算

以 horizon=120 的 base T 为例：

| 部分 | 参数 | 持久状态 |
|---|---:|---:|
| base Transformer | 29,570 | 0（序列内隐状态） |
| hidden gate linear | 99 | 0 |
| per-mode residual | 30 | 30 |
| **总计** | **29,699** | **30** |
| full TTT 对照 | 29,570 | 更新全部参数 |

base T 与 TTT 参数预算基本匹配；residual 只增加 30 params。
EM experts 只在 gate 预训练阶段使用，最终推理不需要保存它们。

## 5　证据摘要（5 seeds）

### 5.1 3-mode linear，E70

| 模型 | clean | drift | return |
|---|---:|---:|---:|
| T_only | 0.02577 | 0.03526 | 0.02541 |
| T_local_selfsup | **0.00574** | **0.00692** | **0.00714** |
| TTT lr=1e-4 | 0.01297 | 0.01424 | 0.01230 |
| TTT lr=1e-3 | 0.04664 | 0.01823 | 0.02172 |

- gate accuracy 0.9963（未用真实标签）；
- E63：高 lr TTT 出现灾难性遗忘；T_local 没有；
- E65：跨 episode 持续保留状态，T_local clean/return 仍最好；
- E67：oracle gate 远好于 GRU router，local residual 本身强；
- E66：T_local 优势不是单纯多 20 个参数；
- E72：EM warm-up + joint 比纯 EM gate 略好；restart 无效。

### 5.2 泛化

| 设置 | gate accuracy | T_local clean/drift/return |
|---|---:|---:|
| K=4, E73 | 0.9221 | 0.00725 / 0.00938 / 0.00884 |
| K=4 + EMwarm, E74 | 0.9829 | 0.00617 / 0.00805 / 0.00806 |
| nonlinear, E75 | 0.9983 | 0.00643 / 0.00650 / 0.00695 |
| noise/mask, E76 | 0.996/0.996/0.997 | 见 E76 报告 |

- E76：noise/mask 下 T_local 仍优于 T_only 和 TTT lr=1e-4；
- E75：非线性动力学下仍成立；
- E73/E74：4 modes 下仍成立，但 gate 更难。

### 5.3 尚未解决

1. **EM 依赖**：gate 的预训练仍用无标签 EM experts；完全去掉 EM 的 joint training 不稳定（E71）；
2. **gate 质量**：K=4 下 self-supervised gate accuracy 0.922，EMwarm 后 0.983；
3. **real-time/closed-loop**：当前单元尚未在闭环控制中系统验证；
4. **真实数据**：DROID/ESC-50/Touch and Go/RH20T 仍暂缓；
5. **短/长记忆与三系统**：按约定留给 mem-info；
6. **真实传感器失效/多模态缺失**：目前只有 2D noise/mask。

### 5.4 闭环控制补充（E77–E82）

同一单元也放进了 hidden-context 闭环控制：

| 模型 | pre | post | final | action energy |
|---|---:|---:|---:|---:|
| E77 T_local | 0.217 | 0.153 | 0.062 | 1.69 |
| E77 T_only | 0.682 | 0.536 | 0.324 | 2.55 |
| E78 TTT（lr=1e-4） | 0.724 | 0.871 | 0.957 | 3.96 |
| E81 drift DAgger T_local | 0.104 | 0.034 | 0.016 | 0.86 |
| E82 two-round DAgger T_local | 0.085 | 0.038 | 0.027 | 0.77 |
| E82 two-round DAgger T_only | 0.098 | 0.037 | 0.019 | 0.77 |
| oracle | 0.065 | 0.017 | 0.007 | 0.11 |

结论：

- 闭环中 T_local 明显优于 T_only 和 full TTT；
- drift DAgger 显著改善控制；但两轮 DAgger 不一定优于一轮；
- **当 base T 被更多闭环数据训练后，residual 可能不再必要，甚至略差于 T_only（E82）**；
  因此 local residual 应由 validation 决定是否开启，而不是永久开启；
- 这支持“激活 residual 是分布偏移下的动态补充”，不是无条件的新算力优势。

## 6　结论

- 目前最简洁、最有证据的单元是：
  **冻结 base T + hidden-state self-supervised gate + per-mode online residual**。
- 它在这套合成连续任务上：
  - 学到稳定上下文（gate accuracy 0.996）；
  - 能在 drift/noise/mask/非线性和 K=4 下在线适应；
  - 比 TTT 更少遗忘；
  - 参数/状态预算基本匹配。
- 但它仍依赖 EM 做 gate 预训练；尚未验证真实数据/闭环。
- **因此 foundation v1 已形成，但还不是最终完成。**

## 7　文件

- 核心证据：[E70](memsoul-2.0-experiment-70-selfsup-gate.md)、[E65](memsoul-2.0-experiment-65-continual.md)、[E67](memsoul-2.0-experiment-67-oracle-gate.md)、[E75](memsoul-2.0-experiment-75-nonlinear.md)、[E76](memsoul-2.0-experiment-76-hybrid-noise.md)
- 训练稳定性：[E71](memsoul-2.0-experiment-71-noem-gate.md)、[E72](memsoul-2.0-experiment-72-gate-stability.md)、[E74](memsoul-2.0-experiment-74-four-modes-emwarm.md)
- 预算：[E66](memsoul-2.0-experiment-66-budget.md)
