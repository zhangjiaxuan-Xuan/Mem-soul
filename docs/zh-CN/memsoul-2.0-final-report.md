# Mem-soul 2.0 Level-1 最终实验报告

2026 年 12 月 24 日 · 分支 `memsoul-2.0` · E1–E14 · 所有主要结果 5 seeds

## 0　结论摘要

- **最小可用构造：B（共享类型化门控注意力 + 逐边局部修正 + timer 快痕迹）。**
- B 在固定的概念表征上验证了：共享算子可泛化已学类型关系；逐边局部修正可在推理期加入新关联/例外；快痕迹可提供衰减、重置和短时路径偏好；未激活行不被写入；top-\(m\)/低温门控形成稀疏激活；类型维度是必要的。
- **B-MH 多头**不是单关系任务的最小构造：每类型多头与单头等价但参数约 4 倍；共享多头需要 type router，静态还略低于单头。**B-R 多跳**在 hard/top-1 路径下可精确组合，soft top-4 会扩散；快痕迹能暂时稳定多跳。
- **局部粒度是关键**：逐边局部修正显著优于共享 fast-weight 的 TTT/Titans-like 更新；也优于只做共享算子、不做局部修正的组合。
- **没有把外部表或 Hebbian 初始化作为主要贡献**：归一化 Hebbian 可作为无梯度共享算子 baseline，局部学习后接近 B；外部查表只能记忆、不能泛化。
- **当前阶段完成的是 Level-1 合成任务验证，不是“原语已被普遍证明”。** 没有新增神经元、没有训练表征、没有写论文。

## 1　最终原语与推荐构造

对每个神经元/概念 \(i\)、类型 \(k\)、目标 \(j\)：

\[
\ell^{\mathrm{eff}}_{i;j,k}(t)
=
\underbrace{\langle A_k E_i,E_j\rangle}_{\text{共享完整算子}}
+
\underbrace{\ell^{\mathrm{local}}_{i;j,k}}_{\text{逐边局部修正}}
+
\underbrace{h_{i;j,k}(t)}_{\text{快痕迹}},
\]

\[
G_{i;j,k}(t)=\sigma\!\left(\frac{\ell^{\mathrm{eff}}_{i;j,k}(t)-\theta}{T}\right),
\qquad
p_{i;j,k}(t)=\frac{G_{i;j,k}(t)}{\sum_j G_{i;j,k}(t)}
\]

（可按 top-\(m\) 截断）。固定 \(E\)，不训练表征；共享 \(A_k\) 由反向传播初始化并冻结；推理期只更新局部修正/快痕迹；未激活行不写入。

**最终推荐默认设定（仅适用于当前合成 Level-1 范围）：**

- 单头 B；每个类型一个共享 \(A_k\)；**无 bias**；
- top-\(m\)：单跳可用 top-4，但多跳/组合应使用 **top-1 hard** 或 **低温 \(T\le0.1\)**；不要用 top-4/T=0.2 作为多跳默认；
- \(\theta=0.5\)；
- 局部更新：delta（target-only Hebbian 在当前任务上等价）；
- 快痕迹：**timer** 语义（激活置 1，之后衰减）；\(\lambda_h\) 按窗口选择（约 10/50/100 步分别 0.8–0.9/0.95/0.99）；
- 无 weight decay；若任务需要更大共享容量，再考虑多头/多类型或更强共享算子。

**不推荐：**
- 用 bias 的共享算子（会过拟合）；
- 用 top-4/T=0.2 作为多跳唯一设定；
- 用 hard top-1 type router 作为默认（比 soft router 更脆）；
- 把共享 fast-weight 矩阵当作逐边局部记忆的替代品；
- 把外部 key-value 表当作模型能力。

## 2　实验矩阵与关键结果

| 实验 | 问题 | 关键结果 | 决策/链接 |
|---|---|---|---|
| E1 | A 表格构造与快痕迹/局部学习 | A 能局部学习；快痕迹衰减/再激活 | 可作为机制诊断，不足以泛化 · [E1](memsoul-2.0-experiment-01-pilot.md) |
| E2 | A vs B，类型/bias/稀疏对照 | A 静态 0.03；B 静态 in-rule 1.00；B 局部后 1.00/1.00；bias 过拟合 0.10；type tie 0.25 | 选 B · [E2](memsoul-2.0-experiment-02-construction-b.md) |
| E3 | B-MH 多头/Transformer | 每类型 4 头与单头等价但 4× 参数；共享+type router 静态 0.85；source router 0.38 | 单头 B 默认 · [E3](memsoul-2.0-experiment-03-bmh.md) |
| E4 | B-R 多跳/序列 | hard top-1 2/3-hop 1.00；soft top-4 0.395–0.703；h 激活 1.00，衰减回落，再激活恢复；第二跳真实消融 0.00 vs 随机 0.45 | 多跳需要 sparse/sharp activation · [E4](memsoul-2.0-experiment-04-multihop.md) |
| E5 | top-m/温度/阈值/局部规则 | top-1/top-8/dense、T≤0.1 可组；top-4/T=0.2 差；theta=0 失败；delta=Hebbian | 修正默认 gate · [E5](memsoul-2.0-experiment-05-gate-scan.md) |
| E6 | 快痕迹 timer/leaky、lambda | timer 激活 exception 1.00；leaky 单次弱；\(\lambda\) 决定窗口；再激活恢复 | 默认 timer · [E6](memsoul-2.0-experiment-06-fasttrace-scan.md) |
| E7 | 尺度/例外比例 | N↑ 使 soft 多跳退化、hard 稳定；K 无关；d=8 最佳；exception 到 0.75 仍可局部学习 | 尺度与 gate 耦合 · [E7](memsoul-2.0-experiment-07-scale.md) |
| E8 | Hebbian / dense / top-1 baseline | 归一化 Hebbian one-hop 0.89、局部 target_p 0.968；backprop B 静态更好；raw Hebbian 0.51 | 共享算子可无梯度实现 · [E8](memsoul-2.0-experiment-08-hebbian-baseline.md) |
| E9 | 多目标干扰 | both 静态 p1+p2=0.607、both top-2=1.00；single 局部后 both top-2=1.00；局部增量 | 单头可表达双峰 · [E9](memsoul-2.0-experiment-09-multitarget.md) |
| E10 | 容量 M=1–4 | 静态 all-top-M 1.00/1.00/0.75/0.75；局部后都 1.00；single 局部后都 1.00 | 局部容量可补共享 · [E10](memsoul-2.0-experiment-10-capacity.md) |
| E11 | TTT/Titans-like | B 局部 1.00/1.00；TTT 0.91/0.88；Titans-like 0.85/0.53 | 共享 fast-weight 干扰 · [E11](memsoul-2.0-experiment-11-ttt-titans.md) |
| E12 | 硬路由 / 外部查表 | 硬 router 静态 0.56；soft 0.85；单头 1.00；外部表 held-out 0.01 | 硬路由/表均非默认 · [E12](memsoul-2.0-experiment-12-hard-router-lookup.md) |
| E13 | 容量 M=5–8，top_m=8 | 静态 all-top-M 0.50/0.25/0.00/0.00；局部后都 1.00；single 局部后都 1.00 | 共享容量在 M>4 饱和 · [E13](memsoul-2.0-experiment-13-capacity8.md) |
| E14 | bias/weight decay | wd 0–1e-2 无影响；0.1 伤害；bias 过拟合 | 无 bias、无强正则 · [E14](memsoul-2.0-experiment-14-regularization.md) |

## 3　对原语假设的证据

### 3.1 支持的部分

1. **共享算子可泛化已学关系。** A 表格静态 0.03；B 静态 in-rule 1.00。B 的共享双线性算子不是逐行表。
2. **局部学习可建立新关联。** B 推理期局部学习后 in-rule/exception 都 1.00；未激活源行改变量 0；路径消融特异。
3. **类型维度必要。** tie-types 使 in-rule 从 1.00 降到 0.25（E2）。
4. **激活路径可作为多跳组合的载体。** hard top-1 路径在 2/3-hop 精确组合；快痕迹激活/衰减/再激活可恢复/移除组合精度。
5. **稀疏/锐利激活影响组合和置信度。** top-1、top-8/dense、低温 top-m 可保持多跳；top-4/T=0.2 会扩散。
6. **局部记忆 vs 共享 fast-weight。** 逐边 delta 局部修正优于 TTT/Titans-like 共享 F 矩阵；这说明记忆粒度是原语的关键，而不是“有任何 fast 状态”就够。
7. **容量/干扰边界。** 单头共享静态容量在 M>4 开始饱和；局部逐边修正可把 8 个目标放入 top-8。
8. **未激活不写入/局部性。** 局部更新只改变当前 (source,type) 行；未激活行改变为 0。
9. **bias 过拟合、正交/尺度敏感。** 带 bias 的共享算子静态泛化显著下降；Hebbian 需按样本数归一化。

### 3.2 未支持/需收窄的部分

1. **多头不是单关系任务的最小构造。** 共享多头需要 type router，且静态不如单头；只有多关系/多目标/多跳可能需要。
2. **硬 top-1 路由不是一个稳定的默认结构。** straight-through hard router 静态 0.56，低于 soft router 0.85。
3. **top-4/T=0.2 不是多跳默认。** 这是 E2/E4 默认设定造成的扩散，不是原语必然失败；已在 E5 修正。
4. **共享单头容量有限。** 每行 >4 个目标静态开始饱和；需要多头/更强共享算子或依赖局部容量。
5. **外部查表/Hebbian 不能证明“共享算子必须反向传播”。** Hebbian 局部学习后可达 1.00，说明当前任务中共享算子也可用无梯度规则实现。

## 4　实验边界与未完成事项

- 任务是**合成循环关系 + 例外**，不是自然语言/视觉/长上下文任务。
- 概念表征固定为 circular embeddings；没有研究 Level 2 表征学习、Level 3 新增神经元/结构。
- 完整 PathNet/HAT/RigL 未复现；当前覆盖结构 analog（B-MH soft/hard router、top-m、硬路径、TTT/Titans-like、外部表）。
- 未做同一行的冲突目标（两个目标互斥/争夺同一槽）、跨类型重叠/冲突、M>8。
- TTT/Titans-like 只做了简化版，lr/decay/surprise 未完整扫描；结论限于当前任务。
- 没有做真实 Transformer 深度堆叠、序列/语言级实验；B-MH 只是单层多头门控注意力。
- 短/长记忆分类与三系统对应按约定留给 mem-info。
- **未写论文**；本报告是实验/规格阶段材料。

## 5　复现与文件

- 分支：`memsoul-2.0`。
- 环境：`/home/x/anaconda3/envs/Emu3p5/bin/python`，PyTorch 2.8.0+cu128，CPU。
- 模型：`memsoul-2.0/src/tlan.py`、`tlan_shared.py`、`tlan_multihead.py`。
- 任务：`memsoul-2.0/src/tasks.py`。
- 实验：`memsoul-2.0/experiments/exp01_tlan.py` 至 `exp12_lookup.py`、`exp05_scan.py`、`exp10_capacity.py`。
- 结果：`memsoul-2.0/experiments/results/` 下的 `exp01_*` 至 `exp14_*`。
- 数学规格：[memsoul-2.0-math-spec.md](memsoul-2.0-math-spec.md)。
- 长期计划与里程碑：[memsoul-2.0-long-term-experiment-plan.md](memsoul-2.0-long-term-experiment-plan.md)。

## 6　最终决策

**Level-1 目标完成，保留构造 B 作为当前最小/最合适的系统构造。** 该结论限定在：固定神经元/固定概念表征、合成类型化关系任务、5 seeds、逐边局部修正和 timer 快痕迹。它支持“类型化局部激活算子是计算/记忆/局部学习/路由的共同原语”这一工作假设，不构成一般性证明。

下一阶段（不属于本报告结论）：把 B 放入真实多头/Transformer 或天然任务、扩展多跳/序列、测试冲突目标与更大容量、补完整 PathNet/HAT/RigL baseline；论文写作另行决定。
