# Mem-soul 2.0

本目录是 Mem-soul 2.0 的独立入口，对应 Git 分支 `memsoul-2.0`。旧版 Mem-soul 文档仍保留在 `docs/zh-CN/`，不与本目录混用。

## 当前状态

- 阶段：**Level-1 实验与结构迭代完成（E1–E14，5 seeds）**；最终最小构造为 **B（共享类型化门控注意力 + 逐边局部修正 + timer 快痕迹）**。
- 报告：[最终实验报告](../../docs/zh-CN/memsoul-2.0-final-report.md)；规格：[数学规格](../../docs/zh-CN/memsoul-2.0-math-spec.md)。
- 论文：实验完成前不写论文。
- 核心命题：每个神经元有一个类型化局部激活算子（静息态 \(r\) + 快痕迹 \(h\) + 概率门控 \(G\)）；它同时承担计算、记忆、局部学习和路由。第一阶段只做 Level 1：固定神经元/表征，验证激活路径作为记忆、衰减/重置、未激活不写入和推理期局部学习。

## 文档

- [记忆是激活状态](../../docs/zh-CN/memory-as-activation-state.md)：本体假设与六点原意。
- [Mem-soul 2.0 核心原语](../../docs/zh-CN/memsoul-2.0-core-primitive.md)：类型化局部激活算子、静息态+快痕迹、三层学习。
- [Mem-soul 2.0 数学规格](../../docs/zh-CN/memsoul-2.0-math-spec.md)：构造 A、Level-1 实验契约、指标与对照。
- [Mem-soul 2.0 最终实验报告](../../docs/zh-CN/memsoul-2.0-final-report.md)：E1–E14 汇总、最终构造、失败/限制与决策。
- [Mem-soul 2.0 计算化（早期形式化）](../../docs/zh-CN/memsoul-2.0-activation-state.md)：\(a,p,W,G\)、短/长程、沙漏；其中短/长已移交 mem-info。
- [相关工作与创新点定位](../../docs/zh-CN/related-work-activation-state-memory.md)：文献图谱、定位、baseline 与实验矩阵。
- [研究 goal 与最小实验](../../docs/zh-CN/memsoul-2.0-research-goal.md)：第一阶段实验契约、判据和里程碑。
- [长期实验与结构设计计划](../../docs/zh-CN/memsoul-2.0-long-term-experiment-plan.md)：从 A/B 到多头/Transformer、多跳/序列、结构迭代的完整实验计划。
- [Level-1.5 放大验证计划](../../docs/zh-CN/memsoul-2.0-scale-up-plan.md)：更大合成任务 + 小型 Transformer/MoT-like 门控注意力的下一阶段计划。
- [Level-1.5 S1 放大报告](../../docs/zh-CN/memsoul-2.0-experiment-15-scale-up.md)：N≤128、K≤16、d≤32、M≤8 的尺度/容量结果。
- [Level-1.5 S2 多跳/序列报告](../../docs/zh-CN/memsoul-2.0-experiment-16-multihop-scale.md)：N=128,K=16,d=32 下 L≤16 的路径组合。
- [Level-1.5 S3 小型 Transformer/MoT 报告](../../docs/zh-CN/memsoul-2.0-experiment-17-tiny-transformer.md)：固定 embedding 的 dense/稀疏/MoE 对照。
- [Level-1.5 最终报告](../../docs/zh-CN/memsoul-2.0-level1.5-report.md)：S1–S4 汇总、放大 baseline 与最终结论。
- [激活系统设计哲学与研究方向](../../docs/zh-CN/memsoul-2.0-design-philosophy.md)：下一阶段总纲：激活系统作为计算核心、训练涌现分工、简洁优雅、循环优化。
- [目标域：实时世界模型与机器人](../../docs/zh-CN/memsoul-2.0-target-domain.md)：连续输入、闭环、低延迟；明确不等同于 LLM/VLM token 上下文。
- [真实世界模态验证计划](../../docs/zh-CN/memsoul-2.0-real-modality-validation.md)：真实视觉/音频/触觉+多模态连续数据；本地已有 OXE/DROID。
- [基础工作优先](../../docs/zh-CN/memsoul-2.0-foundation-priority.md)：暂停扩大真实高维数据，先解决 expert 对称性、信用分配、end-to-end 训练与简洁单元。
- [项目环境与 CPU/GPU 约定](../../docs/zh-CN/memsoul-2.0-environment.md)：项目级 `.venv`、CPU 默认、后续 GPU 基准、`.env` 与数据路径。
- [实验设计与文献检索协议](../../docs/zh-CN/memsoul-2.0-research-protocol.md)：baseline 阶梯、统计设计、实验后 literature check。
- [与 Transformer 的共同设计原则](../../docs/zh-CN/memsoul-2.0-transformer-co-design.md)：外挂/共设计/替换三级对照。
- [激活系统能力验证与设计稿](../../docs/zh-CN/memsoul-2.0-activation-core-validation.md) 与 [E19 联合能力探针](../../docs/zh-CN/memsoul-2.0-experiment-19-joint-capability.md)。
- [E20 ActivationCore v0：内部动力学元训练](../../docs/zh-CN/memsoul-2.0-experiment-20-meta-dynamics.md)。
- [E21 联合训练共享 A 与内部动力学](../../docs/zh-CN/memsoul-2.0-experiment-21-joint-dynamics.md)。
- [E22 可训练 fast trace 与快慢消融](../../docs/zh-CN/memsoul-2.0-experiment-22-fasttrace-training.md)。
- [E23 fast-only 探针（修正版）](../../docs/zh-CN/memsoul-2.0-experiment-23-fast-only.md)。
- [E24 模块化拆分对照](../../docs/zh-CN/memsoul-2.0-experiment-24-split-control.md)。
- [E25 同一激活条目的因果干预](../../docs/zh-CN/memsoul-2.0-experiment-25-causal-probe.md)。
- [E26 unified vs split 参数/状态对照](../../docs/zh-CN/memsoul-2.0-experiment-26-parameter-matched.md)。
- [E27 共享算子 A 的因果干预](../../docs/zh-CN/memsoul-2.0-experiment-27-shared-causal.md)。
- [E28 连续世界探针：切换线性动力学与在线局部适应](../../docs/zh-CN/memsoul-2.0-experiment-28-continuous-world.md)。
- [E29 连续世界瞬态 cue 与 fast trace](../../docs/zh-CN/memsoul-2.0-experiment-29-continuous-fast-trace.md)。
- [E30 连续世界 fast trace + online local + 漂移](../../docs/zh-CN/memsoul-2.0-experiment-30-continuous-local-fast.md)。
- [E31 连续世界闭环控制](../../docs/zh-CN/memsoul-2.0-experiment-31-closed-loop.md)。
- [E32 无 cue 的隐藏 context 推断](../../docs/zh-CN/memsoul-2.0-experiment-32-hidden-context.md)。
- [E33 可学习 recurrent router 隐藏 context](../../docs/zh-CN/memsoul-2.0-experiment-33-learned-router.md)。
- [E34 raw state/action recurrent router](../../docs/zh-CN/memsoul-2.0-experiment-34-raw-router.md)。
- [E35 joint experts + router：失败与收窄](../../docs/zh-CN/memsoul-2.0-experiment-35-joint-experts.md)。
- [E36 辅助损失仍未打破 expert 对称性](../../docs/zh-CN/memsoul-2.0-experiment-36-joint-aux.md)。
- [E37 supervised expert warmup + hidden router curriculum](../../docs/zh-CN/memsoul-2.0-experiment-37-curriculum.md)。
- [E38 DROID 真实机器人视觉数据在线局部适应](../../docs/zh-CN/memsoul-2.0-experiment-38-droid-proprio.md)。
- [E39 DROID 真实机器人视觉未来预测](../../docs/zh-CN/memsoul-2.0-experiment-39-droid-visual-world.md)。
- [E40 DROID MLP 视觉基线](../../docs/zh-CN/memsoul-2.0-experiment-40-droid-mlp.md)。
- [E41 ESC-50 真实音频世界模型](../../docs/zh-CN/memsoul-2.0-experiment-41-audio-world.md)。
- [E42 无标签 EM 专家分化](../../docs/zh-CN/memsoul-2.0-experiment-42-em-experts.md)。
- [E43 HMM-EM 时间先验](../../docs/zh-CN/memsoul-2.0-experiment-43-hmm-em.md)。
- [E44 Transformer 共同设计阶梯（CPU）](../../docs/zh-CN/memsoul-2.0-experiment-44-transformer-ladder.md)。
- [E45 因果 HMM filter 教师 router](../../docs/zh-CN/memsoul-2.0-experiment-45-router-filter.md)。
- [E46 router 参数预算对照](../../docs/zh-CN/memsoul-2.0-experiment-46-router-capacity.md)。
- [E47 GRU router](../../docs/zh-CN/memsoul-2.0-experiment-47-gru-router.md)。
- [E48 GRU 隐藏维度对照](../../docs/zh-CN/memsoul-2.0-experiment-48-gru-hidden.md)。
- [E49 直接 filter gate 与 teacher 诊断](../../docs/zh-CN/memsoul-2.0-experiment-49-filter-gate.md)。
- [E50 两层 GRU router 对照](../../docs/zh-CN/memsoul-2.0-experiment-50-gru-layers.md)。
- [E51 漂移下的在线局部适应](../../docs/zh-CN/memsoul-2.0-experiment-51-online-drift.md)。
- [E52 Transformer TTT 基线](../../docs/zh-CN/memsoul-2.0-experiment-52-ttt-baseline.md)。
- [E53 hidden context + online local](../../docs/zh-CN/memsoul-2.0-experiment-53-hidden-online.md)。
- [E54 hidden-context TTT baseline](../../docs/zh-CN/memsoul-2.0-experiment-54-hidden-ttt.md)。
- [E55 TTT 学习率敏感性](../../docs/zh-CN/memsoul-2.0-experiment-55-ttt-lr.md)。
- [E56 噪声与缺失状态](../../docs/zh-CN/memsoul-2.0-experiment-56-noise-partial.md)。
- [E57 噪声/缺失 TTT 基线](../../docs/zh-CN/memsoul-2.0-experiment-57-noise-ttt.md)。
- [E58 CPU/GPU 时间估算与自动设备选择](../../docs/zh-CN/memsoul-2.0-device-auto.md)。
- [E59 Transformer 真理 + activation 动态记忆归因（初步）](../../docs/zh-CN/memsoul-2.0-experiment-59-attribution.md)。
- [E60 eta 扫描与 TTT 基线](../../docs/zh-CN/memsoul-2.0-experiment-60-attribution-ext.md)。
- [E61 向量化 activation + GPU 快速归因](../../docs/zh-CN/memsoul-2.0-experiment-61-fast.md)。
- [E62 连续漂移下的保留/遗忘测试](../../docs/zh-CN/memsoul-2.0-experiment-62-forgetting.md)。
- [E63 TTT 学习率与灾难性遗忘边界](../../docs/zh-CN/memsoul-2.0-experiment-63-ttt-lr.md)。
- [E64 validation 选择 eta 与 TTT lr](../../docs/zh-CN/memsoul-2.0-experiment-64-validation.md)。
- [E65 跨 episode 持续学习与遗忘](../../docs/zh-CN/memsoul-2.0-experiment-65-continual.md)。
- [E66 参数/状态预算匹配对照](../../docs/zh-CN/memsoul-2.0-experiment-66-budget.md)。
- [E67 router gate 质量与 oracle gate 诊断](../../docs/zh-CN/memsoul-2.0-experiment-67-oracle-gate.md)。
- [E68 Transformer hidden-state gate（co-design）](../../docs/zh-CN/memsoul-2.0-experiment-68-thidden-gate.md)。
- [E69 无真实 mode 标签的 hidden-state gate](../../docs/zh-CN/memsoul-2.0-experiment-69-nolabel-gate.md)。
- [E70 自监督 hidden-state gate（无标签、无 filter teacher）](../../docs/zh-CN/memsoul-2.0-experiment-70-selfsup-gate.md)。
- [E71 去掉 EM 后 joint gate/experts 训练](../../docs/zh-CN/memsoul-2.0-experiment-71-noem-gate.md)。
- [E72 gate 稳定性：EM warm-up vs 多重启](../../docs/zh-CN/memsoul-2.0-experiment-72-gate-stability.md)。
- [E73 4 latent modes 泛化测试](../../docs/zh-CN/memsoul-2.0-experiment-73-four-modes.md)。
- [E74 K=4 EM warm-up + joint 微调](../../docs/zh-CN/memsoul-2.0-experiment-74-four-modes-emwarm.md)。
- [E75 非线性动力学泛化](../../docs/zh-CN/memsoul-2.0-experiment-75-nonlinear.md)。
- [E76 hybrid 在噪声/缺失下的鲁棒性](../../docs/zh-CN/memsoul-2.0-experiment-76-hybrid-noise.md)。
- [当前激活单元 v1（E59–E76 汇总）](../../docs/zh-CN/memsoul-2.0-activation-unit-v1.md)。
- [E77 当前 hybrid 的闭环控制探针](../../docs/zh-CN/memsoul-2.0-experiment-77-closed-loop.md)。
- [E78 闭环 full-TTT 基线](../../docs/zh-CN/memsoul-2.0-experiment-78-closed-ttt.md)。
- [E79 动作分布覆盖对闭环控制的影响](../../docs/zh-CN/memsoul-2.0-experiment-79-action-coverage.md)。
- [E80 闭环数据聚合（一轮 DAgger）](../../docs/zh-CN/memsoul-2.0-experiment-80-dagger.md)。
- [E81 用 drift 闭环数据做 DAgger](../../docs/zh-CN/memsoul-2.0-experiment-81-dagger-drift.md)。
- [E82 两轮 DAgger（clean → drift）](../../docs/zh-CN/memsoul-2.0-experiment-82-dagger-two-round.md)。
- [E83 validation 选择 residual 是否开启](../../docs/zh-CN/memsoul-2.0-experiment-83-residual-selection.md)。
- [基础阶段 Review v1.2（E1–E83）](../../docs/zh-CN/memsoul-2.0-foundation-review-v1.2.md)。
- [共识设计逻辑与 v1（1+1）复核计划](../../docs/zh-CN/memsoul-2.0-consensus-design-and-v1-plan.md)。
- [E84 统一 P1 基准复原](../../docs/zh-CN/memsoul-2.0-experiment-84-unified-benchmark.md)。
- [E85 TTT 强变体与 validation 选型](../../docs/zh-CN/memsoul-2.0-experiment-85-ttt-variants.md)。
- [E86 base-T 覆盖度与 residual 开关条件](../../docs/zh-CN/memsoul-2.0-experiment-86-residual-switch.md)。
- [E87 EM/gate 归因](../../docs/zh-CN/memsoul-2.0-experiment-87-gate-em-attribution.md)。
- [E88 统一 P1 下的鲁棒性核心对照](../../docs/zh-CN/memsoul-2.0-experiment-88-robustness.md)。
- [E89 统一闭环核心对照](../../docs/zh-CN/memsoul-2.0-experiment-89-closed-loop-core.md)。
- [E90 参数/状态/FLOPs/延迟](../../docs/zh-CN/memsoul-2.0-experiment-90-cost-latency.md)。
- [E91 v1 复核综合决策](../../docs/zh-CN/memsoul-2.0-experiment-91-decision.md)。
- [基础阶段复盘与方向讨论（截至 E57）](../../docs/zh-CN/memsoul-2.0-progress-review.md)。
- [全部实验索引](../../docs/zh-CN/memsoul-2.0-experiment-index.md)。

## 计划中的代码布局

```
memsoul-2.0/
├── README.md
├── experiments/      # 实验入口、配置与结果
└── src/              # 模型、更新规则与任务
```

已实现：`src/tlan.py`、`tlan_shared.py`、`tlan_multihead.py`、`tasks.py`，以及 `experiments/exp01`–`exp12`、`exp05_scan.py`、`exp10_capacity.py`。所有实验记录 seed、配置和结果，位于 `experiments/results/`。

## 边界

- 不新增外部记忆库、检索器或专门记忆模块来替代核心命题。
- 不把“记忆在模型内部”“只更新活跃路径”“快慢记忆”等已有先例当作主要贡献；主张是类型化局部激活算子这一共同原语。
- 不把“激活状态”写成狭义持续放电；状态包含静息态与激活痕迹。
- 第一阶段不研究短/长记忆分类、三系统对应、深度沙漏或新增神经元/表征学习。
- 所有 2.0 数学和代码只在本分支提交，避免与旧版本混淆。
