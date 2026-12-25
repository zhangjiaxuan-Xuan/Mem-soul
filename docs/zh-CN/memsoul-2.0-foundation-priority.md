# Mem-soul 2.0 基础工作优先（暂停真实高维数据）

2026 年 12 月 24 日 · 当前阶段总纲

## 1　为什么先暂停真实高维数据

真实世界数据（DROID、ESC-50）已经准备并开始测试，但 E38–E41 暴露的是**基础模型/训练问题**，不是继续扩大数据就能解决：

- DROID 视觉未来：线性模型、MLP 都没有超过 persistence；固定 ResNet 特征 + 线性/MLP 泛化差；
- DROID next-proprio：视觉特征没有帮助，无视觉版本更好；
- ESC-50 音频：固定 log-mel + 线性模型/online local 能超过 persistence，但优势有限；
- 更关键的是 E35–E37：
  - 随机初始化 joint 训练时 experts 不会分化；
  - load-balance/diversity 辅助损失无效；
  - 有监督 warmup + 冻结 experts + raw router 可行，但 joint fine-tune 会退化；
  - 当前系统仍依赖 ridge/标签初始化、手工 error/feature 设计；
  - 还没做到“所有内部自由度由训练决定”；
  - 也未完成严格参数匹配与强基线对照。

因此，当前阶段优先做底层逻辑和优化；真实多模态数据与计划保留，待基础问题解决后再恢复。

## 2　当前最关键的未解问题

1. **Expert 对称性 / 信用分配**
   - 随机 init 时 experts 退化为近似共享；
   - only prediction MSE 不能保证 experts 分化；
   - 需要 EM、交替训练、约束更新、可辨识性/结构先验，或明确 curriculum。
2. **End-to-end 训练**
   - 目前最好路线是 supervised expert warmup → freeze experts → train raw router；
   - 但 experts 仍不是与 router 一起从预测目标学出来的；
   - 需要明确哪些部分必须监督、哪些可由预测目标学习，并验证最小监督。
3. **统一 vs 模块化**
   - 统一 gate 不是必要条件；
   - unified 更省参数且 h/local 互补；split 也在多场景工作；
   - 需要严格参数/状态/计算匹配，找出真正的结构优势。
4. **手工设定**
   - 已有：per-expert error、max local/h、ridge 初始化、fixed feature scaling 等；
   - 需要逐步去掉，确认哪些是机制、哪些只是工程脚手架。
5. **Fast trace / router 的一般形式**
   - 现在有手工/半手工的 gate、leak、error likelihood；
   - 需要可学习快状态、与 local memory 解耦，并解释 h 与 local 的分工。
6. **最终单元简洁性**
   - 当前连续版仍偏向 gated linear experts + recurrent router；
   - 还没有形成像 Transformer 一样简洁、统一、可扩展的单元；
   - 需要做消融并删掉无贡献自由度。

## 3　建议的基础实验顺序

1. **EM / 交替训练**：E-step 软/硬分配 mode，M-step 重拟合 experts + router；与 E35–E37 对比；
2. **约束 expert 更新**：小步长/投影/只在高误差时更新；避免 joint fine-tune 破坏 router；
3. **可辨识性机制**：共享 base + 低秩/稀疏/共享结构、先验或对比项；不靠标签；
4. **减少手工输入**：raw history/router，禁止 error feature；逐步去掉 feature normalization/手工 gate；
5. **严格参数匹配**：unified vs split；匹配 A/局部状态/参数预算；
6. **因果/消融/强基线**：TTT、共享 fast-weight、离线 MLP、oracle；
7. **之后再恢复真实数据**：DROID/OXE 视觉+本体+动作、ESC-50 音频、Touch and Go 触觉、RH20T 多模态。

## 4　真实数据当前状态

- DROID 缓存与固定 ResNet18 特征已完成；E38/E39/E40 已跑；
- ESC-50 已下载、log-mel 已提取；E41 已跑；
- DEPRECATED FOR NOW：不继续扩大 DROID/OXE/ESC-50/Touch and Go/RH20T 实验；数据保留，待基础工作完成后恢复；
- 相关：[真实世界模态验证计划](memsoul-2.0-real-modality-validation.md)。

## 5　文件

- 当前 goal 已把优先级改为基础工作；
- 关键失败记录：[E35](memsoul-2.0-experiment-35-joint-experts.md)、[E36](memsoul-2.0-experiment-36-joint-aux.md)、[E37](memsoul-2.0-experiment-37-curriculum.md)；
- 真实数据结果：[E38](memsoul-2.0-experiment-38-droid-proprio.md)、[E39](memsoul-2.0-experiment-39-droid-visual-world.md)、[E40](memsoul-2.0-experiment-40-droid-mlp.md)、[E41](memsoul-2.0-experiment-41-audio-world.md)。

## 6　基础实验进展

- **E42（无标签 EM，CPU 当前默认）**：raw router 0.0445、matched context acc 0.672、matched oracle 0.0377；GPU 历史结果为 0.0416/0.929/0.0316（设备/RNG 差异明显）。见 [E42](memsoul-2.0-experiment-42-em-experts.md)。
- **E43（HMM-EM，CPU 当前默认）**：raw router 0.0545、matched context acc 0.736、matched oracle 0.0317；GPU 历史结果为 0.0377/0.954/0.0317。见 [E43](memsoul-2.0-experiment-43-hmm-em.md)。
- **E44（Transformer 共同设计阶梯，CPU）**：standard 0.03289、addon 0.03239（43,924 params，差异不显著）、coded 0.03293；标准 Transformer 已接近 oracle 0.03171，而 activation-only E43 0.05452 落后。见 [E44](memsoul-2.0-experiment-44-transformer-ladder.md)。
- **E45（因果 HMM filter 教师，CPU）**：router MSE 0.05452→0.03794，matched context acc 0.736→0.874；no-teacher 控制复现 E43；仍略差于 standard Transformer 0.03289。见 [E45](memsoul-2.0-experiment-45-router-filter.md)。
- **E46（router 参数预算对照，CPU）**：H=16 0.03794 → H=32 0.04299 → H=160（27,070 params，匹配 Transformer）0.06548；参数匹配不是解法。见 [E46](memsoul-2.0-experiment-46-router-capacity.md)。
- **E47（GRU router，CPU）**：GRU H=16 1,185 params 0.03689、matched context acc 0.910；比 tanh 0.03794 略好，但仍高于 standard Transformer 0.03289；训练预算不是主要瓶颈。见 [E47](memsoul-2.0-experiment-47-gru-router.md)。
- **E48（GRU 隐藏维度，CPU）**：H=8（417 params）0.03473、matched 0.956；H=16 0.03689，H=32/64 更差；仍略高于 standard Transformer 0.03289。见 [E48](memsoul-2.0-experiment-48-gru-hidden.md)。
- **E49（直接 filter gate 诊断，CPU）**：direct causal filter gate 0.05062/match 0.639；learned router 0.03794/0.03473；teacher 本身不是瓶颈，router 架构/训练更关键。见 [E49](memsoul-2.0-experiment-49-filter-gate.md)。
- **E50（2-layer GRU，CPU）**：0.03868/matched 0.884，差于 1-layer H=8 的 0.03473/0.956；深度增加无益，simple 1-layer 小 GRU 仍最好。见 [E50](memsoul-2.0-experiment-50-gru-layers.md)。
- **E51（在线局部适应，CPU）**：已知 context + drift；Transformer frozen 0.02955；activation frozen 0.02905；activation online local 0.01145；在线局部学习显示优势，但缺 TTT baseline。见 [E51](memsoul-2.0-experiment-51-online-drift.md)。
- **E52（TTT baseline，CPU）**：full TTT 0.02889/0.02997 略差于 frozen 0.02805/0.02955；activation online 0.00462/0.01145 仍明显更好；TTT 仍需 validation 调参。见 [E52](memsoul-2.0-experiment-52-ttt-baseline.md)。
- **E53（hidden context + online local，CPU）**：Transformer 0.03289/0.03156；activation frozen 0.03473/0.03159；activation online 0.01116/0.01850；online local 优势在 hidden context 下仍存在。见 [E53](memsoul-2.0-experiment-53-hidden-online.md)。
- **E54（hidden-context TTT，CPU）**：full TTT clean/drift 0.03068/0.03111，frozen 0.03289/0.03156；activation online 0.01116/0.01850 仍明显更好；TTT 仍需 validation。见 [E54](memsoul-2.0-experiment-54-hidden-ttt.md)。
- **E55（TTT lr 敏感性，CPU）**：lr=1e-5/1e-4 的 drift 0.03052/0.03111；activation online 0.01850 仍明显更好；TTT 对 lr 敏感但不足。见 [E55](memsoul-2.0-experiment-55-ttt-lr.md)。
- **E56（噪声/缺失状态，CPU）**：noise 下 Transformer 0.04054、activation online 0.01869；mask 下 0.08794 vs 0.05247；online local 在扰动下仍有优势，但 mask 仍难。见 [E56](memsoul-2.0-experiment-56-noise-partial.md)。
- **E57（noise/mask TTT，CPU）**：TTT noise 0.03829 vs frozen 0.04054；mask 0.09062 vs 0.08794；activation online 0.01869/0.05247 仍明显更好。见 [E57](memsoul-2.0-experiment-57-noise-ttt.md)。

## 6.1　实验协议与共同设计

- 所有实验按 [实验设计与文献检索协议](memsoul-2.0-research-protocol.md) 执行：
  - 实验前用 experimental-design / hypothesis-generation 设计；
  - 实验后必须用 paper-lookup 检查相关工作和已有解决方案；
  - baseline 按 B0–B5 阶梯匹配，而不是只和旧版本比较；
- 与 Transformer 的关系按 [共同设计原则](memsoul-2.0-transformer-co-design.md)：外挂 / 共设计 / 替换三级对照，避免重复职责。

## 7　环境与 GPU 约定

- 项目使用独立 uv 虚拟环境 `.venv`，不使用全局 conda/python；
- 当前基础测试默认使用 CPU，并记录 `device`；真实数据阶段再做 CPU/GPU 速度基准，谁快用谁；最终仍需 CUDA 兼容；
- 环境与数据说明见 [项目环境与 GPU 约定](memsoul-2.0-environment.md)。

## 8　当前单元 v1（E59–E76）

当前最简洁、证据最完整的形态：

> **冻结 base Transformer + base-hidden self-supervised gate + per-mode online residual**

- gate 不使用真实 mode 标签、不使用 filter teacher；
- 用无标签 EM experts 的 mixture MSE 预训练 gate；
- 可选 EM warm-up + joint fine-tune；
- residual 只增加 30 params/30 state；base T 与 TTT 都是约 29.6k params；
- 3-mode/4-mode、线性/非线性、noise/mask、跨 episode 都做了 5-seed 对照；
- 高 lr TTT 出现灾难性遗忘，T_local 保留 base T 稳定结构；
- gate 目前仍有 EM 依赖；完全去掉 EM 的 joint 训练不稳定（E71/E72）。

详见：[激活单元 v1](memsoul-2.0-activation-unit-v1.md)。

仍待解决：

- 去掉/减少 EM 依赖的可辨识性初始化；
- gate 的 validation 选型；
- 闭环控制/实时性；
- 真实传感器失效与多模态缺失；
- 真实高维数据（仍暂缓）。

## 9　基础 v1.1 状态（E77–E82 后）

已增加：

- hidden-context 闭环控制：T_local 明显优于 frozen T 和 full TTT（E77/E78）；
- action-distribution coverage、clean DAgger、drift DAgger、two-round DAgger（E79–E82）；
- 一个重要修正：当 base T 被更多闭环数据训练后，per-mode residual 可能不再必要，甚至略差于 T_only（E82）；
  因此 residual 应由 validation 决定是否开启，而不是永远开启。

当前证据已经覆盖：

- open-loop clean/drift、跨 episode、K=4、非线性、noise/mask；
- closed-loop control、TTT 对照、DAgger；
- 参数/状态预算、oracle gate、随机 T、no-EM/restart、EM warm-up；
- 高 lr TTT 的灾难性遗忘边界。

仍未解决：

1. **EM 依赖**：完全去掉 EM 的 gate/expert 训练不稳定；EM warm-up/restart 仍未完全替代；
2. **validation-selected residual**：E82 显示 residual 不是总是有益；
3. **真实传感器/闭环复杂任务**：只有 2D/3D 合成；
4. **真实高维数据**：DROID/ESC-50/Touch and Go/RH20T 仍暂缓。

基础 v1 已经可作为一个明确候选单元；是否需要进入真实数据阶段，等待用户 review。

## 10　v1 复核共识

1+1 是验证阶段，不是最终架构；activation-only 是无 base T 的直接矩阵基线；最终目标是 integrated Activation Transformer。
新的复核计划和成功/失败标准见
[共识设计逻辑与 v1 复核计划](memsoul-2.0-consensus-design-and-v1-plan.md)。
