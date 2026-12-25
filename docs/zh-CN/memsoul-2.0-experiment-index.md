# Mem-soul 2.0 实验索引

截至 E59。所有报告位于 `docs/zh-CN/`，原始结果 JSON 位于 `memsoul-2.0/experiments/results/`。

| 实验 | 报告 | 标题 |
|---:|---|---|
| E1 | [memsoul-2.0-experiment-01-pilot.md](memsoul-2.0-experiment-01-pilot.md) | Mem-soul 2.0 E1 pilot：类型化局部激活图（构造 A） |
| E2 | [memsoul-2.0-experiment-02-construction-b.md](memsoul-2.0-experiment-02-construction-b.md) | Mem-soul 2.0 E2：构造 A 与构造 B 的 Level-1 对比 |
| E3 | [memsoul-2.0-experiment-03-bmh.md](memsoul-2.0-experiment-03-bmh.md) | Mem-soul 2.0 E3：构造 B-MH（多头/Transformer 门控注意力） |
| E4 | [memsoul-2.0-experiment-04-multihop.md](memsoul-2.0-experiment-04-multihop.md) | Mem-soul 2.0 E4：构造 B-R（多跳/序列组合） |
| E5 | [memsoul-2.0-experiment-05-gate-scan.md](memsoul-2.0-experiment-05-gate-scan.md) | Mem-soul 2.0 E5：门控/稀疏/温度/阈值/局部更新规则扫描 |
| E6 | [memsoul-2.0-experiment-06-fasttrace-scan.md](memsoul-2.0-experiment-06-fasttrace-scan.md) | Mem-soul 2.0 E6：快痕迹衰减/重置与 timer vs leaky 扫描 |
| E7 | [memsoul-2.0-experiment-07-scale.md](memsoul-2.0-experiment-07-scale.md) | Mem-soul 2.0 E7：尺度、d、类型数与例外比例 |
| E8 | [memsoul-2.0-experiment-08-hebbian-baseline.md](memsoul-2.0-experiment-08-hebbian-baseline.md) | Mem-soul 2.0 E8：Hebbian/fast-weight baseline 与门控 baseline |
| E9 | [memsoul-2.0-experiment-09-multitarget.md](memsoul-2.0-experiment-09-multitarget.md) | Mem-soul 2.0 E9：多目标干扰与局部增量记忆 |
| E10 | [memsoul-2.0-experiment-10-capacity.md](memsoul-2.0-experiment-10-capacity.md) | Mem-soul 2.0 E10：多目标容量曲线（M=1–4） |
| E11 | [memsoul-2.0-experiment-11-ttt-titans.md](memsoul-2.0-experiment-11-ttt-titans.md) | Mem-soul 2.0 E11：TTT / Titans-like fast-weight baseline |
| E12 | [memsoul-2.0-experiment-12-hard-router-lookup.md](memsoul-2.0-experiment-12-hard-router-lookup.md) | Mem-soul 2.0 E12：PathNet/HAT-like hard routing 与外部查表 baseline |
| E13 | [memsoul-2.0-experiment-13-capacity8.md](memsoul-2.0-experiment-13-capacity8.md) | Mem-soul 2.0 E13：超过 top-4 的容量（M=5–8，top_m=8） |
| E14 | [memsoul-2.0-experiment-14-regularization.md](memsoul-2.0-experiment-14-regularization.md) | Mem-soul 2.0 E14：bias/正则扫描（weight decay） |
| E15 | [memsoul-2.0-experiment-15-scale-up.md](memsoul-2.0-experiment-15-scale-up.md) | Mem-soul 2.0 E15：Level-1.5 S1 合成尺度放大 |
| E16 | [memsoul-2.0-experiment-16-multihop-scale.md](memsoul-2.0-experiment-16-multihop-scale.md) | Mem-soul 2.0 E16：Level-1.5 S2 多跳/序列长度放大 |
| E17 | [memsoul-2.0-experiment-17-tiny-transformer.md](memsoul-2.0-experiment-17-tiny-transformer.md) | Mem-soul 2.0 E17：Level-1.5 S3 小型 Transformer/MoT-like 门控注意力 |
| E19 | [memsoul-2.0-experiment-19-joint-capability.md](memsoul-2.0-experiment-19-joint-capability.md) | Mem-soul 2.0 E19：联合能力探针（计算/记忆/学习/路由/快痕迹） |
| E20 | [memsoul-2.0-experiment-20-meta-dynamics.md](memsoul-2.0-experiment-20-meta-dynamics.md) | Mem-soul 2.0 E20：ActivationCore v0 — 用训练学习内部动力学 |
| E21 | [memsoul-2.0-experiment-21-joint-dynamics.md](memsoul-2.0-experiment-21-joint-dynamics.md) | Mem-soul 2.0 E21：联合训练共享算子与内部动力学 |
| E22 | [memsoul-2.0-experiment-22-fasttrace-training.md](memsoul-2.0-experiment-22-fasttrace-training.md) | Mem-soul 2.0 E22：可训练 fast trace 与快慢协同（修正版） |
| E23 | [memsoul-2.0-experiment-23-fast-only.md](memsoul-2.0-experiment-23-fast-only.md) | Mem-soul 2.0 E23：fast-only 能力探针（修正版） |
| E24 | [memsoul-2.0-experiment-24-split-control.md](memsoul-2.0-experiment-24-split-control.md) | Mem-soul 2.0 E24：模块化拆分对照 |
| E25 | [memsoul-2.0-experiment-25-causal-probe.md](memsoul-2.0-experiment-25-causal-probe.md) | Mem-soul 2.0 E25：同一激活条目的因果干预 |
| E26 | [memsoul-2.0-experiment-26-parameter-matched.md](memsoul-2.0-experiment-26-parameter-matched.md) | Mem-soul 2.0 E26：unified vs split 的参数/状态对照 |
| E27 | [memsoul-2.0-experiment-27-shared-causal.md](memsoul-2.0-experiment-27-shared-causal.md) | Mem-soul 2.0 E27：共享算子 A 的因果干预 |
| E28 | [memsoul-2.0-experiment-28-continuous-world.md](memsoul-2.0-experiment-28-continuous-world.md) | Mem-soul 2.0 E28：连续世界探针（切换线性动力学与在线局部适应） |
| E29 | [memsoul-2.0-experiment-29-continuous-fast-trace.md](memsoul-2.0-experiment-29-continuous-fast-trace.md) | Mem-soul 2.0 E29：连续世界中的瞬态 context cue 与 fast trace |
| E30 | [memsoul-2.0-experiment-30-continuous-local-fast.md](memsoul-2.0-experiment-30-continuous-local-fast.md) | Mem-soul 2.0 E30：连续世界中的 fast trace + 在线局部适应 + 漂移 |
| E31 | [memsoul-2.0-experiment-31-closed-loop.md](memsoul-2.0-experiment-31-closed-loop.md) | Mem-soul 2.0 E31：连续世界中的闭环控制 |
| E32 | [memsoul-2.0-experiment-32-hidden-context.md](memsoul-2.0-experiment-32-hidden-context.md) | Mem-soul 2.0 E32：无 cue 的隐藏 context 推断 |
| E33 | [memsoul-2.0-experiment-33-learned-router.md](memsoul-2.0-experiment-33-learned-router.md) | Mem-soul 2.0 E33：无 cue 隐藏 context 的可学习 recurrent router |
| E34 | [memsoul-2.0-experiment-34-raw-router.md](memsoul-2.0-experiment-34-raw-router.md) | Mem-soul 2.0 E34：从 raw state/action 历史学习的 recurrent router |
| E35 | [memsoul-2.0-experiment-35-joint-experts.md](memsoul-2.0-experiment-35-joint-experts.md) | Mem-soul 2.0 E35：joint 训练 experts + raw router 的失败与收窄 |
| E36 | [memsoul-2.0-experiment-36-joint-aux.md](memsoul-2.0-experiment-36-joint-aux.md) | Mem-soul 2.0 E36：用 load-balance / diversity 辅助损失打破 expert 对称性 |
| E37 | [memsoul-2.0-experiment-37-curriculum.md](memsoul-2.0-experiment-37-curriculum.md) | Mem-soul 2.0 E37：supervised expert warmup + hidden router 的 curriculum |
| E38 | [memsoul-2.0-experiment-38-droid-proprio.md](memsoul-2.0-experiment-38-droid-proprio.md) | Mem-soul 2.0 E38：DROID 真实机器人视觉数据上的在线局部适应 |
| E39 | [memsoul-2.0-experiment-39-droid-visual-world.md](memsoul-2.0-experiment-39-droid-visual-world.md) | Mem-soul 2.0 E39：DROID 真实机器人视觉未来预测 |
| E40 | [memsoul-2.0-experiment-40-droid-mlp.md](memsoul-2.0-experiment-40-droid-mlp.md) | Mem-soul 2.0 E40：DROID 视觉未来的非线性 MLP 基线 |
| E41 | [memsoul-2.0-experiment-41-audio-world.md](memsoul-2.0-experiment-41-audio-world.md) | Mem-soul 2.0 E41：ESC-50 真实音频下一帧/未来变化预测 |
| E42 | [memsoul-2.0-experiment-42-em-experts.md](memsoul-2.0-experiment-42-em-experts.md) | Mem-soul 2.0 E42：无标签 EM 专家分化（修正版，GPU） |
| E43 | [memsoul-2.0-experiment-43-hmm-em.md](memsoul-2.0-experiment-43-hmm-em.md) | Mem-soul 2.0 E43：时间先验 HMM-EM（修正版，GPU） |
| E44 | [memsoul-2.0-experiment-44-transformer-ladder.md](memsoul-2.0-experiment-44-transformer-ladder.md) | Mem-soul 2.0 E44：Transformer 共同设计阶梯（CPU） |
| E45 | [memsoul-2.0-experiment-45-router-filter.md](memsoul-2.0-experiment-45-router-filter.md) | Mem-soul 2.0 E45：因果 HMM filter 教师改善 activation-only router |
| E46 | [memsoul-2.0-experiment-46-router-capacity.md](memsoul-2.0-experiment-46-router-capacity.md) | Mem-soul 2.0 E46：activation-only router 的参数预算对照 |
| E47 | [memsoul-2.0-experiment-47-gru-router.md](memsoul-2.0-experiment-47-gru-router.md) | Mem-soul 2.0 E47：GRU router 的 activation-only 对照 |
| E48 | [memsoul-2.0-experiment-48-gru-hidden.md](memsoul-2.0-experiment-48-gru-hidden.md) | Mem-soul 2.0 E48：GRU router 隐藏维度对照 |
| E49 | [memsoul-2.0-experiment-49-filter-gate.md](memsoul-2.0-experiment-49-filter-gate.md) | Mem-soul 2.0 E49：直接 HMM filter gate 与 teacher 诊断 |
| E50 | [memsoul-2.0-experiment-50-gru-layers.md](memsoul-2.0-experiment-50-gru-layers.md) | Mem-soul 2.0 E50：两层 GRU router 对照 |
| E51 | [memsoul-2.0-experiment-51-online-drift.md](memsoul-2.0-experiment-51-online-drift.md) | Mem-soul 2.0 E51：在线局部适应在漂移下的优势 |
| E52 | [memsoul-2.0-experiment-52-ttt-baseline.md](memsoul-2.0-experiment-52-ttt-baseline.md) | Mem-soul 2.0 E52：Transformer TTT 基线（online drift） |
| E53 | [memsoul-2.0-experiment-53-hidden-online.md](memsoul-2.0-experiment-53-hidden-online.md) | Mem-soul 2.0 E53：hidden context + 漂移下的在线局部适应 |
| E54 | [memsoul-2.0-experiment-54-hidden-ttt.md](memsoul-2.0-experiment-54-hidden-ttt.md) | Mem-soul 2.0 E54：hidden-context TTT 基线 |
| E55 | [memsoul-2.0-experiment-55-ttt-lr.md](memsoul-2.0-experiment-55-ttt-lr.md) | Mem-soul 2.0 E55：hidden-TTT 学习率敏感性 |
| E56 | [memsoul-2.0-experiment-56-noise-partial.md](memsoul-2.0-experiment-56-noise-partial.md) | Mem-soul 2.0 E56：噪声与缺失状态下的 hidden-context 在线适应 |
| E57 | [memsoul-2.0-experiment-57-noise-ttt.md](memsoul-2.0-experiment-57-noise-ttt.md) | Mem-soul 2.0 E57：噪声/缺失状态下的 TTT 基线 |
| E58 | [memsoul-2.0-device-auto.md](memsoul-2.0-device-auto.md) | Mem-soul 2.0 E58：CPU/GPU 时间估算与自动设备选择 |
| E59 | [memsoul-2.0-experiment-59-attribution.md](memsoul-2.0-experiment-59-attribution.md) | Mem-soul 2.0 E59：Transformer 真理 + activation 动态记忆的归因实验（初步） |
| E60 | [memsoul-2.0-experiment-60-attribution-ext.md](memsoul-2.0-experiment-60-attribution-ext.md) | Mem-soul 2.0 E60：eta 扫描与 TTT 遗忘基线 |
| E61 | [memsoul-2.0-experiment-61-fast.md](memsoul-2.0-experiment-61-fast.md) | Mem-soul 2.0 E61：向量化 activation + GPU 快速归因 |
| E62 | [memsoul-2.0-experiment-62-forgetting.md](memsoul-2.0-experiment-62-forgetting.md) | Mem-soul 2.0 E62：连续漂移下的保留/遗忘测试 |
| E63 | [memsoul-2.0-experiment-63-ttt-lr.md](memsoul-2.0-experiment-63-ttt-lr.md) | Mem-soul 2.0 E63：TTT 学习率与灾难性遗忘边界 |
| E64 | [memsoul-2.0-experiment-64-validation.md](memsoul-2.0-experiment-64-validation.md) | Mem-soul 2.0 E64：validation 选择 eta 与 TTT lr |
| E65 | [memsoul-2.0-experiment-65-continual.md](memsoul-2.0-experiment-65-continual.md) | Mem-soul 2.0 E65：跨 episode 持续学习与遗忘 |
| E66 | [memsoul-2.0-experiment-66-budget.md](memsoul-2.0-experiment-66-budget.md) | Mem-soul 2.0 E66：参数/状态预算匹配的 shared residual 对照 |
| E67 | [memsoul-2.0-experiment-67-oracle-gate.md](memsoul-2.0-experiment-67-oracle-gate.md) | Mem-soul 2.0 E67：router gate 质量与 oracle gate 诊断 |
| E68 | [memsoul-2.0-experiment-68-thidden-gate.md](memsoul-2.0-experiment-68-thidden-gate.md) | Mem-soul 2.0 E68：Transformer hidden-state gate（co-design） |
| E69 | [memsoul-2.0-experiment-69-nolabel-gate.md](memsoul-2.0-experiment-69-nolabel-gate.md) | Mem-soul 2.0 E69：无真实 mode 标签的 hidden-state gate |
| E70 | [memsoul-2.0-experiment-70-selfsup-gate.md](memsoul-2.0-experiment-70-selfsup-gate.md) | Mem-soul 2.0 E70：自监督 hidden-state gate（无标签、无 filter teacher） |
| E71 | [memsoul-2.0-experiment-71-noem-gate.md](memsoul-2.0-experiment-71-noem-gate.md) | Mem-soul 2.0 E71：去掉 EM 后 joint gate/experts 训练 |
| E72 | [memsoul-2.0-experiment-72-gate-stability.md](memsoul-2.0-experiment-72-gate-stability.md) | Mem-soul 2.0 E72：gate 稳定性：EM warm-up vs 多重启 |
| E73 | [memsoul-2.0-experiment-73-four-modes.md](memsoul-2.0-experiment-73-four-modes.md) | Mem-soul 2.0 E73：4 latent modes 的泛化测试 |
| E74 | [memsoul-2.0-experiment-74-four-modes-emwarm.md](memsoul-2.0-experiment-74-four-modes-emwarm.md) | Mem-soul 2.0 E74：K=4 的 EM warm-up + joint 微调 |
| E75 | [memsoul-2.0-experiment-75-nonlinear.md](memsoul-2.0-experiment-75-nonlinear.md) | Mem-soul 2.0 E75：非线性动力学泛化 |
| E76 | [memsoul-2.0-experiment-76-hybrid-noise.md](memsoul-2.0-experiment-76-hybrid-noise.md) | Mem-soul 2.0 E76：hybrid 在噪声/缺失下的鲁棒性 |
| E77 | [memsoul-2.0-experiment-77-closed-loop.md](memsoul-2.0-experiment-77-closed-loop.md) | Mem-soul 2.0 E77：当前 hybrid 的闭环控制探针 |
| E78 | [memsoul-2.0-experiment-78-closed-ttt.md](memsoul-2.0-experiment-78-closed-ttt.md) | Mem-soul 2.0 E78：闭环 full-TTT 基线 |
| E79 | [memsoul-2.0-experiment-79-action-coverage.md](memsoul-2.0-experiment-79-action-coverage.md) | Mem-soul 2.0 E79：动作分布覆盖对闭环控制的影响 |
| E80 | [memsoul-2.0-experiment-80-dagger.md](memsoul-2.0-experiment-80-dagger.md) | Mem-soul 2.0 E80：闭环数据聚合（一轮 DAgger） |
| E81 | [memsoul-2.0-experiment-81-dagger-drift.md](memsoul-2.0-experiment-81-dagger-drift.md) | Mem-soul 2.0 E81：用 drift 闭环数据做 DAgger |
| E82 | [memsoul-2.0-experiment-82-dagger-two-round.md](memsoul-2.0-experiment-82-dagger-two-round.md) | Mem-soul 2.0 E82：两轮 DAgger（clean → drift） |
| E83 | [memsoul-2.0-experiment-83-residual-selection.md](memsoul-2.0-experiment-83-residual-selection.md) | Mem-soul 2.0 E83：validation 选择 residual 是否开启 |
| E84 | [memsoul-2.0-experiment-84-unified-benchmark.md](memsoul-2.0-experiment-84-unified-benchmark.md) | Mem-soul 2.0 E84：统一 P1 基准复原 |
| E85 | [memsoul-2.0-experiment-85-ttt-variants.md](memsoul-2.0-experiment-85-ttt-variants.md) | Mem-soul 2.0 E85：TTT 强变体与 validation 选型 |
| E86 | [memsoul-2.0-experiment-86-residual-switch.md](memsoul-2.0-experiment-86-residual-switch.md) | Mem-soul 2.0 E86：base-T 覆盖度与 residual 开关条件 |
| E87 | [memsoul-2.0-experiment-87-gate-em-attribution.md](memsoul-2.0-experiment-87-gate-em-attribution.md) | Mem-soul 2.0 E87：EM/gate 归因 |
| E88 | [memsoul-2.0-experiment-88-robustness.md](memsoul-2.0-experiment-88-robustness.md) | Mem-soul 2.0 E88：统一 P1 下的鲁棒性核心对照 |
| E89 | [memsoul-2.0-experiment-89-closed-loop-core.md](memsoul-2.0-experiment-89-closed-loop-core.md) | Mem-soul 2.0 E89：统一闭环核心对照 |
| E90 | [memsoul-2.0-experiment-90-cost-latency.md](memsoul-2.0-experiment-90-cost-latency.md) | Mem-soul 2.0 E90：参数/状态/FLOPs/延迟 |
| E91 | [memsoul-2.0-experiment-91-decision.md](memsoul-2.0-experiment-91-decision.md) | Mem-soul 2.0 E91：v1 复核综合决策 |

说明：E1–E17 为 Level-1/Level-1.5 合成任务；E19–E91 为当前基础阶段。E18 没有独立报告；E58 是设备计时实验，E59–E70 是归因/保留/hidden gate 实验，E71–E72 是去 EM 的 joint gate 控制与稳定性，E73–E74 是 4-mode 泛化与 EM warm-up，E75 是非线性动力学泛化，E76 是噪声/缺失鲁棒性，E77–E83 是闭环控制、动作覆盖、DAgger 与 residual 选择，E84–E91 是统一 P1 基准、TTT 变体、residual 开关、EM/gate 归因、鲁棒性、闭环核心、成本与综合决策。
