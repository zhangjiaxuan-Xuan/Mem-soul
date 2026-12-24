# Mem-soul 2.0 目标域：实时世界模型与机器人

2026 年 12 月 24 日 · 目标域边界说明

## 1　目标是什么

Mem-soul 2.0 的激活系统假设主要服务于：

- **实时世界模型**：对连续世界的状态、动态、预测和不确定性做在线计算；
- **真实世界中的机器人模型**：连续传感器/动作流、闭环控制、在线适应、低延迟、只在当前激活路径上计算/学习/更新。

核心动机是实时、持续、局部、可适应的计算，而不是“更大的上下文窗口”。因此：

- 输入主要是**连续世界的连续数据**（传感器、动作、连续状态/时间、可能的固定编码特征）；
- 计算需要与物理时间/控制环同步，关注延迟、活跃路径、状态更新和局部适应；
- 记忆/学习/路由应发生在激活系统内部，而不是依赖外部检索或离线重新训练。

## 2　明确不是什么

本阶段的目标**不是**：

- LLM 的 token 上下文/长上下文建模；
- VLM 的图像 token 上下文/视觉问答；
- 自回归 token 预测、key-value recall、induction/复制等“语言式”序列任务本身；
- 以 LLM/VLM benchmark、长上下文长度或语言 token 数作为主要 scaling 目标。

这些任务可以作为**抽象机制探针**（我们已经在 Level-1/1.5 用了离散关系/序列），但不能替代目标域验证；后续扩大验证必须回到连续世界/机器人任务，而不是把 token context 当成最终场景。

## 3　对计算逻辑的要求

- **连续状态与连续时间**：状态、动作、观测是连续量；激活状态需要随时间和输入连续演化；
- **时间常数/快慢动力学**：快痕迹/慢静息态的时间尺度应与物理时间/控制频率对应，而不是文本 token 位置；
- **局部在线学习**：在线适应、漂移、外部扰动只能在被激活的局部路径上更新；
- **实时约束**：稀疏激活、低延迟、少活跃路径；计算/状态预算要按控制环预算评估；
- **闭环耦合**：预测必须能影响动作，动作又改变观测；不能只做离线模式匹配；
- **持久状态与遗忘**：长时间运行中的记忆保持、衰减、重置、干扰和稳定性。

## 4　验证任务（后续）

后续扩大验证应优先包括：

1. **在线系统辨识**：连续动态/参数变化下，在线预测下一状态并局部修正；
2. **连续控制/闭环**：传感器-动作闭环中的实时预测/控制，测延迟、稳定性和适应；
3. **部分可观测/干扰**：遮挡、噪声、分布漂移、传感器失效时的快慢记忆与局部学习；
4. **多任务/多环境切换**：类型/上下文/动力学切换时的路由与快慢转移；
5. **长时运行**：持续交互中的遗忘、再激活、漂移和状态稳定性。

指标不仅是 accuracy，还包括：预测/控制误差、适应速度、恢复时间、活跃路径比例、延迟、状态/能量/计算预算、干扰后的稳定性和长期漂移。

## 5　当前实验的定位

- E1–E27 的离散关系、多目标、多跳、类 key-value 探针用于隔离“计算/记忆/学习/路由/快痕迹”的因果机制；
- 它们**不构成**对真实世界/机器人的验证；
- 后续需要把这些机制迁移到连续世界任务，并重新检验“激活系统是计算核心”的假设。

## 6　与 LLM/VLM 的关系

如果未来在 LLM/VLM 中测试，应该是为了看激活系统能否成为其底层计算逻辑，而不是把 LLM/VLM 的上下文任务当作原语的目标域或主要证据。两者的输入统计、时间结构、延迟约束和评价标准不同，必须分开报告。

## 7　文件

- 设计哲学：[memsoul-2.0-design-philosophy.md](memsoul-2.0-design-philosophy.md)
- Level-1.5 放大计划：[memsoul-2.0-scale-up-plan.md](memsoul-2.0-scale-up-plan.md)
- 能力验证/计算逻辑：[memsoul-2.0-activation-core-validation.md](memsoul-2.0-activation-core-validation.md)

## 8　当前连续世界进展

- 第一版连续世界探针 **E28** 已完成：连续状态/动作、切换线性动力学、上下文已知、测试中段 drift；比较 frozen/shared/local online。
- 结果：online local pre/post MSE 0.0119/0.0210，明显优于 shared online 0.0672/0.0455；见 [E28](memsoul-2.0-experiment-28-continuous-world.md)。
- E29 已完成：连续世界里的瞬态 context cue + fast trace；fast trace 的 no-cue MSE 0.0310，接近 oracle 0.0315，无记忆 0.0660；见 [E29](memsoul-2.0-experiment-29-continuous-fast-trace.md)。
- E30 已完成：fast trace + online local + 中段漂移；fast_local pre/post MSE 0.0160/0.0205，接近 oracle_local 0.0156/0.0189，明显优于 no-memory/shared；见 [E30](memsoul-2.0-experiment-30-continuous-local-fast.md)。
- E31 已完成：闭环控制；模型预测用于选择动作，fast trace 保持 context；oracle 最低，no-memory/shared 更差；见 [E31](memsoul-2.0-experiment-31-closed-loop.md)。
- E32 已完成：无 cue、隐藏 context；误差驱动的 fast trace filter 部分推断 mode，MSE 0.0527、context acc 58.3%，仍差于 oracle 0.0317；见 [E32](memsoul-2.0-experiment-32-hidden-context.md)。
- E33 已完成：无 cue 隐藏 context 的可学习 recurrent router；MSE 0.0370、context acc 93.0%，接近 oracle 0.0317；见 [E33](memsoul-2.0-experiment-33-learned-router.md)。
- E34 已完成：raw state/action 历史 router（去掉 per-expert error 特征）；MSE 0.0444、context acc 90.0%，但比 E33 更不稳定；见 [E34](memsoul-2.0-experiment-34-raw-router.md)。
- E35 已完成：joint experts+router；random-init 不能分化 experts（oracle MSE 0.157），ridge-init 反而比 E34 冻结 experts 差（0.0541/0.669 vs 0.0444/0.900）；见 [E35](memsoul-2.0-experiment-35-joint-experts.md)。
- E36 已完成：load-balance/diversity 辅助损失，仍不能打破 expert 对称性（oracle MSE 0.1598，learned 0.0564/0.423）；见 [E36](memsoul-2.0-experiment-36-joint-aux.md)。
- E37 已完成：supervised expert warmup + hidden raw router；Stage 2 0.0379/0.931，小学习率 joint 仍退化到 0.0602/0.680；见 [E37](memsoul-2.0-experiment-37-curriculum.md)。
- 下一步需要：EM/交替训练、限制 expert 更新、漂移检测；更高稳定性/非线性/高维、噪声/失效、闭环、多任务、更强基线。

## 9　真实世界模态验证

- **当前阶段暂停扩大真实高维数据测试，优先完成底层计算逻辑与训练/优化基础；真实数据与计划保留。** 见 [基础工作优先](memsoul-2.0-foundation-priority.md)。
- 高维验证优先使用真实视觉、音频、触觉与多模态连续数据，而不是继续只用 2D 线性合成任务；
- 本地已有 `/home/x/Xcode/data/robot_rlds/`：OXE 10 个真实机器人数据集（约 87G）+ DROID droid_100（约 2.1G）；
- 已选定公开真实数据：视觉 OXE/DROID；音频 ESC-50；触觉/视觉 Touch and Go；多模态 RH20T 子集（视觉+音频+力/触觉+动作）；
- 当前环境缺 TensorFlow/TFDS（OXE/DROID 的 RLDS/TFRecord 加载）与 librosa（音频特征），需要补充；
- 已有 DROID 真实视觉/本体/动作缓存与冻结 ResNet18 特征；E38/E39 显示在线局部更新有效，但当前线性模型+冻结视觉特征在视觉未来预测上未超过 persistence。
- E41 已在真实 ESC-50 音频上验证：next-frame 与 h5-delta 上固定 log-mel + online local 均超过 persistence；E40 显示 DROID 视觉的 MLP 基线仍过拟合。
- 计划与边界见 [真实世界模态验证计划](memsoul-2.0-real-modality-validation.md)。
