# Mem-soul 2.0 与 Transformer 的共同设计原则

2026 年 12 月 24 日 · 实验原则

## 1　问题

设计新的激活机制时，是否应该同时改造 Transformer，让两者的责任更清晰，最终形成新的计算单元？还是应当把激活机制作为一个附加模块加在 Transformer 上？

## 2　结论

**不应把激活机制当成 Transformer 的外挂，也不应为了“新”而盲目抛弃 Transformer。**

更合适的原则是：

> **责任分化 + 可替换性 + 共同设计的三级对照。**

也就是说：

- 允许修改 Transformer 的某些组件，但必须明确每部分负责什么；
- 如果保留 attention/FFN，它们必须承担与激活系统**不同且不可替代**的职责，不能重复路由、重复记忆；
- 最终需要做**替换测试**：如果激活核心不能替代 Transformer 的任何核心组件，只能作为 sidecar，那它还不是新的计算单元。

## 3　责任边界（当前假设，需实验检验）

### 标准 Transformer

- 基于内容的全局 token/时间混合（attention）；
- 每个 token 的局部特征变换（FFN）；
- 残差流与层堆叠；
- 固定权重、离线训练、并行序列计算；
- 没有连续的本地状态/在线局部权重更新。

### 激活系统

- 连续状态与快/慢记忆；
- 局部激活条目与在线局部学习；
- 基于激活状态的动态路由；
- 快速痕迹/时序状态；
- 局部计算与稀疏活跃路径。

两者可能重叠的部分：

- attention 的路由与 activation 的 routing；
- FFN 的特征变换与 activation 的 compute；
- 残差流/全局上下文与 local memory/fast trace。

**重叠部分必须被消融或重新分配**，否则就是重复计算。

## 4　三级实验阶梯

### L0　标准 Transformer

- 纯 Transformer，作为强基线；
- 在同样任务、特征、参数/计算预算下。

### L1　Add-on（外挂对照）

- 标准 Transformer + 激活模块；
- 保留 Transformer 全部结构和职责，只把激活模块挂在旁边；
- 用来测试：激活机制是否只是在“修补”Transformer，而不是新单元。

### L2　Co-designed hybrid（共同设计）

- 有意识地替换/改造某个 Transformer 组件，使职责不重复；
- 例如：
  - 用 activation core 替换 FFN；
  - 用 activation routing 替换/合并 attention routing；
  - 保留 attention 只做序列混合，activation 负责状态/记忆/在线学习；
  - 或反过来：activation 负责当地计算，attention 负责全局检索。
- 必须有明确的职责划分和对应消融。

### L3　Replacement / 新单元

- activation unit 独立工作，必要时只保留最小序列混合/残差；
- 不依赖 Transformer 的 attention/FFN；
- 如果仍需要某个组件，必须说明它是新单元的一部分，而不是原 Transformer 的遗留。

### L4　Oracle / 更强基线

- oracle context / oracle dynamics；
- TTT、shared fast-weight、离线 MLP；
- 用于判断是表征问题还是激活机制问题。

## 5　判定标准

需要回答：

1. **Add-on 是否必要？** 如果只能在完整 Transformer 上额外加模块才有效，则当前激活系统不是新单元。
2. **Co-design 是否更好？** 与纯 Transformer、纯 activation、add-on 相比，是否在匹配预算下更好？
3. **Replacement 是否可能？** 去掉 attention/FFN 后还能工作吗？去掉 activation 后掉多少？
4. **职责是否清晰？** 每个组件被移除都有明确的性能/因果影响；没有重复的 routing/memory。
5. **预算是否匹配？** 参数、状态、FLOPs、延迟、活跃路径比例、token/时间步数。
6. **是否仍是目标域？** 连续流、闭环、实时；不是 LLM/VLM 的 token 上下文。

## 6　当前阶段的应用

当前先做基础机制，不急着扩大到真实高维数据。下一步的基础对照可以先用当前小规模连续任务：

- 标准 Tiny Transformer；
- Transformer + 激活 add-on；
- Co-designed：activation 替换 FFN 或 router；
- activation-only；
- 匹配参数/状态/计算预算，5 seeds，并做因果消融。

真实数据（DROID/ESC-50/Touch and Go/RH20T）在基础问题解决后再恢复。

## 7　当前判断

- **“改 Transformer”不是目的，责任分化才是目的。**
- **“替换 Transformer”也不能靠口号；必须通过 L1→L2→L3 的可替换性测试。**
- 最终的新计算单元应当满足：  
  **最小的必要结构 + 明确的分工 + 可证的因果贡献 + 匹配预算下的效率。**

## 8　第一轮结果（E44）

- 标准 Transformer 0.03289，已接近 oracle 0.03171；
- activation FFN 替换 FFN（coded）0.03293，无优势；
- activation add-on 0.03239，但参数 43,924 vs 27,010，paired 差 SE 0.00063，不稳健；
- activation-only E43（CPU）0.05452，仍未达到标准 Transformer。

因此目前不能说 activation 是新的计算单元；下一步应先强化 activation-only，再谈替换/add-on。

### E45 后更新

- 因果 HMM filter 教师把 activation-only router 从 0.05452 改善到 0.03794（matched context acc 0.736→0.874）；
- 仍略差于 standard Transformer 0.03289 / oracle 0.03171；
- 下一步先继续强化 activation-only，暂不把 add-on/co-design 作为成功证据。

### E46 后更新

- 把 activation router 从 430 params 增到 27,070 params（匹配 Transformer）反而退化：0.06548 vs H=16 0.03794；
- 参数匹配没有缩小差距；问题更可能在 router 架构/训练，而非单纯容量。

### E47 后更新

- GRU router 将 activation-only 从 0.03794 改善到 0.03689（matched 0.910），但仍落后于 standard Transformer 0.03289；
- 结构优化有小幅收益，但还不足以支持“新计算单元”；继续固定预算的架构/teacher 对照。

### E48 后更新

- 小 GRU H=8（417 params）是当前最好的 activation-only：0.03473、matched 0.956；
- 仍高于 standard Transformer 0.03289；继续加容量/epochs 都不是解法；
- 下一步需要在 H=8 下做 teacher 类型与 validation 选型，或重新审视单元结构。

### E49 后更新

- direct filter gate 0.05062/match 0.639，learned router 更好（0.03473）；teacher 不是唯一瓶颈；
- 当前最接近 Transformer 的 activation-only 是 GRU H=8（0.03473 vs 0.03289）。

### E50 后更新

- 2-layer GRU H=8 为 0.03868，差于 1-layer H=8 0.03473；深度/容量都不是当前解法；
- 更应寻找 activation 的在线局部记忆/快速适应有优势的任务，而不是继续在静态 hidden-context 上追 Transformer。

### E51 后更新

- drift 下 activation online local 0.01145 vs frozen Transformer 0.02955；
- 这是目前最明确的 activation 优势，但仍需 TTT baseline；静态预测本身两者接近。

### E52 后更新

- 简单 full TTT 0.02997 未改善 frozen Transformer 0.02955；activation online 0.01145；
- activation 在线局部适应优势暂存；TTT 超参与更强实现仍需比较。

### E53 后更新

- hidden context 下 activation online local drift 0.01850，frozen Transformer 0.03156；
- 在线局部适应优势在不同 context 设置下都出现，但 still missing hidden-context TTT baseline。

### E54 后更新

- hidden-context full TTT 0.03068/0.03111，较 frozen 略好；activation online 0.01116/0.01850；
- 简单 TTT 仍未解释 activation 优势；下一步做 validation 选型与更强 TTT。

### E55 后更新

- full TTT lr=1e-5 drift 0.03052、lr=1e-4 0.03111；activation online 0.01850；
- 调 lr 不足以消除差距；仍需完整 TTT 超参/更新方式对照。

### E56 后更新

- noise: Transformer 0.04054 vs activation online 0.01869；mask: 0.08794 vs 0.05247；
- online local 在噪声/缺失下仍有优势；但 mask 仍困难，且缺 noise/mask TTT 对照。
### E57 后更新

- noise TTT 0.03829（frozen 0.04054），mask TTT 0.09062（frozen 0.08794）；
- activation online 0.01869/0.05247 仍明显更好；简单 TTT 不足以解释优势。
