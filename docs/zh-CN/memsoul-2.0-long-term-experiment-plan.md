# Mem-soul 2.0 长期实验与结构设计计划

2026 年 12 月 24 日 · 长期研究 goal 的操作性计划

## 0　当前状态

- 已写：核心原语、数学规格、M0/M1 记录、构造 A/B 的 5-seed 对比。
- 已完成：A（表格型局部算子）与 B（共享类型化门控注意力 + 局部记忆）的 Level-1 对比；B 的共享算子泛化、局部学习、快痕迹、类型 tie、bias、dense vs sparse 等消融。
- 当前结论（仅限已做实验）：B 是当前最合适的构造；共享算子可泛化 in-rule 关系，局部修正可学习 exception，快痕迹提供短时偏好，未激活行不写入。
- 当前目标：把 Level-1 实验做完整，并把结构设计迭代到稳定，而不是停在 A/B 两个候选。
- M1（B-MH）已完成：多头在单关系任务上不优于单头 B；B 仍是当前最小/最合适构造（见 [E3 报告](memsoul-2.0-experiment-03-bmh.md)）。
- M2（B-R）已完成：hard top-1 路径可精确组合多跳；soft 激活会扩散；快痕迹可恢复多跳精度（见 [E4 报告](memsoul-2.0-experiment-04-multihop.md)）。
- M3 部分完成：门控/温度/阈值/局部规则扫描已完成（见 [E5 报告](memsoul-2.0-experiment-05-gate-scan.md)）；快痕迹的衰减常数/重置规则扫描待做。
- M3 已完成：快痕迹 timer vs leaky 与 λ_h 扫描见 [E6 报告](memsoul-2.0-experiment-06-fasttrace-scan.md)。
- M4 部分完成：尺度/例外比例与 Hebbian/门控 baseline 见 [E7](memsoul-2.0-experiment-07-scale.md)、[E8](memsoul-2.0-experiment-08-hebbian-baseline.md)；TTT/Titans-like、PathNet/HAT/RigL、外部查表和多目标干扰待做。
- M4 继续：多目标干扰见 [E9](memsoul-2.0-experiment-09-multitarget.md)；TTT/Titans-like、PathNet/HAT/RigL、外部查表仍待做。
- M4 继续：容量曲线见 [E10](memsoul-2.0-experiment-10-capacity.md)；TTT/Titans-like、PathNet/HAT/RigL、外部查表仍待做。
- M4 继续：TTT/Titans-like 见 [E11](memsoul-2.0-experiment-11-ttt-titans.md)；PathNet/HAT/RigL、外部查表仍待做。
- M4 继续：硬路由/外部查表见 [E12](memsoul-2.0-experiment-12-hard-router-lookup.md)；完整 PathNet/HAT/RigL 未复现，覆盖的是结构 analog。
- M4 继续：容量上限 M=5–8 见 [E13](memsoul-2.0-experiment-13-capacity8.md)。
- M4 完成（含 caveat）：bias/正则扫描见 [E14](memsoul-2.0-experiment-14-regularization.md)；完整 PathNet/HAT/RigL 与冲突目标作为限制记录。
- M5 完成：[最终实验报告](memsoul-2.0-final-report.md)；[数学规格](memsoul-2.0-math-spec.md) 已写入 Level-1 定稿规格。
- M6 决策：保留 B（单头、类型私有、无 bias、逐边局部修正、timer 快痕迹）为当前最小构造；后续真实架构/自然任务另立 goal。

## 1　范围与边界

- 只做 **Level 1**：已有神经元/概念/表征固定，只改变连接、激活路径、局部修正和快痕迹。
- 不研究新增神经元（Level 3）、不研究表征/特征学习（Level 2）。
- 不写论文；只写数学规格、代码、配置、结果和内部实验报告。
- 短/长记忆分类与三系统对应归 mem-info，不在 2.0 的模型标签中。
- 不把外部 key-value 表、检索器或额外记忆模块作为主模型；外部表只作 baseline。
- 如果关键预测失败，记录失败并调整/收窄假设，不用加指标或加模块掩盖。

## 2　候选构造

1. **A：类型化局部激活图。** 每个 \((source,type)\) 一行独立 \(r\)；已做，作为机制诊断/下限。
2. **B：共享类型化门控注意力。** 共享双线性算子 \(A_k\) + 局部修正 \(\ell^{local}\) + 快痕迹 \(h\)；已做，当前首选。
3. **B-MH：多头/Transformer 版本。** 多个类型化头/共享投影，\(A^{eff}=A^{attn}\odot G\)；目标是对比 activation-gated attention 与 dense softmax/MoT 路由。
4. **B-R：多跳/序列版本。** 把单跳关系扩展到多跳路径、序列/时间维，测试路径记忆、衰减、再激活和组合。
5. **结构变体**：共享 vs 局部、类型私有 vs tie-types、bias/正则、top-m vs dense vs threshold、不同局部更新规则、timer vs leaky fast trace。

## 3　实验矩阵

### 3.1 共享算子与泛化

- 循环关系、随机关系、不同 embedding/维度、不同 train/test 大小；
- 类型私有 vs tie_types；bias/no bias/weight decay；
- 目标：共享算子学到可泛化规则，同时局部修正可学习例外。

### 3.2 门控与稀疏

- top-m、dense softmax、阈值门控；不同 m/温度/阈值；
- activation-gated attention vs dense attention vs MoT/MoE 式全局路由；
- 指标：accuracy、target_p、active fraction、熵、计算/参数公平性。

### 3.3 局部记忆与快痕迹

- 局部 delta、Hebbian、三因子监督等更新规则；
- timer 式 vs leaky integrator 式快痕迹；不同衰减常数；
- 单次激活、衰减、再激活、连续激活、部分线索；
- 局部性审计：未激活行/路径是否严格不更新。

### 3.4 多跳与序列

- 2-hop/3-hop 关系链、部分线索、干扰、容量；
- 路径消融 vs 随机消融；
- 序列任务中的快痕迹与慢局部修正分离。

### 3.5 结构与尺度

- N、K、d、exception 数量、train/test 比例；
- 5 seeds 均值/方差；容量/干扰/稳定性曲线；
- 不同构造的参数量、状态量、计算量对齐。

### 3.6 Baseline 与消融

- A、B、B-MH、dense softmax、MoT/MoE-like 路由、Hopfield/现代 Hopfield、fast weights/DeltaNet、TTT/Titans-like、PathNet/HAT/RigL、外部查表；
- 至少比较同参数/同状态/同计算预算；
- 关键消融：无共享算子、无局部学习、无快痕迹、无类型维度、bias、dense vs top-m。

### 3.7 结构设计修正

每轮结果后记录：

- 哪个结构假设被支持/削弱；
- 改了哪个函数形式、门控、更新规则或正则；
- 同条件复算的对照；
- 失败/负结果和适用范围。

根据结果修改 `memsoul-2.0-math-spec.md` 和代码，而不是只堆结果。

## 4　里程碑

| 里程碑 | 内容 | 产出 |
|---|---|---|
| M1 | B-MH 多头/Transformer 版本（已完成） | 代码、B vs B-MH 对照、报告 |
| M2 | 多跳/序列 B-R（已完成） | 多跳任务、路径消融、报告 |
| M3 | 门控/类型/bias/局部规则/快痕迹扫描（已完成） | 结构消融表、最佳设定 |
| M4 | 尺度与 baseline（尺度/例外、Hebbian/dense/top1/MoT、多目标/容量 M=1–8、TTT/Titans-like、硬路由/外部查表、bias/正则已做；完整 PathNet/HAT/RigL 与冲突目标作为限制） | 5-seed 汇总、公平对比 |
| M5 | 定稿规格与完整实验报告（已完成：最终报告 + 数学规格定稿） | 文档、代码、结果归档 |
| M6 | 决策（已完成：保留 B，记录收窄/限制） | 支持/收窄/失败，以及下一阶段建议（论文另议） |

## 5　停止条件与决策

满足以下条件才考虑结束长期 goal：

- M1–M5 全部完成，关键实验有 5 seeds 与可复现结果；
- 结构设计和数学规格与结果一致；
- 关键失败已记录，且假设范围已收窄或明确；
- 未写论文、未研究 Level 2/3、未引入外部 store 作为主模型。

如果关键预测连续失败（如共享算子无法泛化、局部学习无效、路径消融无特异性），先记录并改构造；仍失败则把结论写成“该原语在当前系统构造下不成立/需收窄”，不要靠增加未检验模块继续。

## 6　交付物

- 更新后的 `memsoul-2.0-core-primitive.md`、`memsoul-2.0-math-spec.md`、`memsoul-2.0-research-goal.md`；
- `memsoul-2.0/src/` 代码与测试；
- `memsoul-2.0/experiments/` 配置与结果；
- `memsoul-2.0-experiment-*.md` 报告；
- 所有结果在 `memsoul-2.0` 分支，按里程碑 commit。
