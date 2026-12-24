# Mem-soul 2.0 研究 goal：类型化局部激活算子与 Level-1 实验

2026 年 12 月 24 日 · 实验启动稿

## 0　一句话 goal

在 `memsoul-2.0` 分支把“类型化局部激活算子”假设写成可计算规格，并寻找最能证明它的最小系统构造：固定已有神经元/表征，用静息态 \(r\)、快痕迹 \(h\) 和概率门控 \(G\) 实现稀疏激活路径、激活衰减/重置、未激活不写入和推理期局部学习；完成对照、消融、随机种子复现，形成实验报告。短/长记忆与三系统归 mem-info；不研究新增神经元/表征学习；实验完成前不写论文。

## 1　背景

核心设想见 [核心原语](memsoul-2.0-core-primitive.md)，第一版数学见 [数学规格](memsoul-2.0-math-spec.md)，相关工作见 [相关工作定位](related-work-activation-state-memory.md)。

长期实验与结构设计迭代见 [长期计划](memsoul-2.0-long-term-experiment-plan.md)。

要点：

- 每个神经元/概念有一个局部的、类型化的激活算子；它决定激活如何以稀疏、概率性、状态化的方式传到下游；
- 静息态 \(r\) 是慢连接/常态激活，快痕迹 \(h\) 是激活记忆；门控 \(G\) 决定路径是否参与；
- 未激活的神经元不做新的写入；衰减到 0 停止，等待再次激活；衰减中再次激活重置/加强；
- 激活矩阵既可以由反向传播初始化，也可以在 inference 阶段局部学习；没有贡献的路径会被降低；
- 同一个算子同时承担计算、记忆、局部学习、路由；MoT/MoE 是它的全局/粗粒度特例；
- 学习分三层：Level 1 连接/记忆学习、Level 2 表征学习、Level 3 初始化/结构学习；本阶段只做 Level 1。

## 2　范围

**做：**

- 把类型化局部激活算子写成可运行的最小模型（构造 A：类型化局部激活图）；
- 在固定概念/表征上验证 Level-1 连接学习：局部学习、衰减/重置、门控/路径消融、类型特异、未激活不写入；
- 比较候选系统构造：至少构造 A（局部激活图）与构造 B（类型化门控注意力/Transformer 层）在同一个小任务上的表现；
- 记录所有假设、预测、配置、seed、命令和负结果。

**暂不做：**

- 论文写作（实验完成前不写论文）；
- 新增神经元/连接（Level 3）；
- 表征/特征学习（Level 2）；
- 短/长记忆分类与三系统实现（mem-info）；
- 大规模 LLM 预训练、外部记忆库替代、全量 agent memory benchmark。

## 3　核心命题与可证伪判据

**核心命题：** 在同一个模型中，记忆不是外部存储的内容，而是激活路径的静息态和快痕迹；局部激活算子同时承担计算、记忆、局部学习和路由。Level-1 的含义是：固定神经元和表征，只改变连接/激活路径，就能建立新的输入→输出记忆。

E1 的判据（见 [数学规格第 4 节](memsoul-2.0-math-spec.md)）：

1. 仅局部学习能提高未见关联的目标概率/准确率；
2. 反向传播初始化后，推理期局部学习能在新关联上继续提高；
3. 停止激活后目标概率下降，再次激活后恢复/提升；
4. 路径消融破坏对应目标，路径外消融不产生同等破坏；
5. 同一源、不同类型 \(k\) 路由到不同目标；
6. 只有被激活源的慢矩阵被更新，未激活源保持不变。

## 4　第一阶段最小系统：构造 A

- **概念/神经元**：\(N=32\) 固定概念，\(M=4\) 固定关联类型；概念 one-hot 或固定 embedding，不训练。
- **局部算子**：每个源概念有 \(N\times M\) 的静息态 \(r\) 和快痕迹 \(h\)。
- **门控**：\(G_{i;j,k}(t)=\sigma((r_{i;j,k}+h_{i;j,k}(t)-\theta)/T)\)。
- **任务**：给定源概念 \(i\) 和类型 \(k\)，预测/激活目标 \(j^\ast\)；训练集与测试集按 \((i,k)\) 划分。
- **学习**：
  - E1a：随机 \(r\) + 推理期局部 delta 学习；
  - E1b：反向传播初始化 \(r\) + 推理期局部学习新关联；
  - E1c：衰减/重置；E1d：路径消融。
- **对照**：Static、No-H、No-R-learning、Softmax/backprop、External table、Top-m 稀疏。
- **指标**：准确率、目标概率、非目标质量、学习曲线、衰减/重置曲线、类型准确率、路径消融、局部性、稀疏度、5 seeds。
- **构造 B**：通过 E1 后，把同一算子嵌入类型化门控注意力 \(A^{eff}=A^{attn}\odot G\)，在同等任务上比较稀疏激活门控 vs softmax/MoT 全局路由。

## 5　里程碑

| 里程碑 | 内容 | 产出 |
|---|---|---|
| M0 | 核心原语、数学规格、实验契约 | 本文及 core-primitive/math-spec（已完成初版） |
| M1 | 构造 A 最小实现与测试 | `memsoul-2.0/src/tlan.py`、`tasks.py`、`exp01_tlan.py` |
| M2 | E1a–E1d 与对照/消融 | `experiments/results/` 与 E1 报告 |
| M3 | 构造 B 对照与决策 | 是否/如何把同一算子嵌入 Transformer/MoT |

### 5.1　Pilot 更新（2026-12-24）

构造 A 的 5-seed pilot 已完成，详见 [E1 pilot](memsoul-2.0-experiment-01-pilot.md)：

- 快痕迹：单次激活把目标概率从 0.031 提高到 0.802，衰减 10 步到 0.584，再激活回到 0.802；
- 慢局部学习：20 trial 把未见关联目标概率从 0.031 提高到 0.830，准确率 0.02→1.00；未激活源行改变量为 0；
- 路径消融：真实路径消融目标概率降到 0.277，随机路径消融为 0.823；
- **构造 A 是表格型局部算子**：train 行的反向传播初始化不能迁移到未见 \((source,type)\) 行（测试静态准确率 0.02）。因此 A 适合验证局部学习/快痕迹/路径消融，但不足以验证“共享完整算子 + 推理局部学习”。

下一候选是构造 B（共享参数的 typed gated attention/Transformer 层）；构造 B 之后再跑正式 E1/5-seed 和更难的设置。

### 5.2　构造 B 结果（2026-12-24，5 seeds）

构造 B（共享类型化门控注意力 + 局部记忆）已完成，详见 [E2 报告](memsoul-2.0-experiment-02-construction-b.md)：

- A 的 train 静态测试准确率约 0.03；局部学习后 in-rule/exception 都到 1.00；
- B（无 bias）静态 in-rule 1.00、exception 0.00；局部学习后 in-rule 1.00、exception 1.00；
- B 的局部更新只改变 test 源行，未激活源行改变量 0；真实局部路径消融使 exception 失效，随机消融不影响；
- B 的稀疏 top-4 门控相对 dense softmax 提高了目标概率（0.306 vs 0.189），accuracy 同为 1.00；
- B 的快痕迹：exception 0.00→激活后 0.49→衰减后 0.05→再激活 0.49；
- 带 bias 的共享算子会过拟合（in-rule 0.10），主结果使用无 bias。
- 类型私有 vs tie_types：in-rule 1.00 vs 0.25，支持类型化矩阵的必要性。

当前最合适的构造是 B：它同时展示了共享完整算子（反向传播初始化）、局部激活修正（推理学习）、快痕迹（短时偏好）和类型化门控；类型 tie 消融已经完成。本阶段 goal 的数学规格、A/B 对比、5-seed 复现、对照/消融与实验报告均已形成。下一阶段可另立 goal：把同一算子嵌入多头/Transformer 版本、多跳/序列和更难的例外。

### 5.3　B-MH 结果（2026-12-24，5 seeds）

多头 B-MH 已实现并测试，详见 [E3 报告](memsoul-2.0-experiment-03-bmh.md)：

- 每类型 4 头静态 in-rule 1.00、target_p 0.306，与单头 B 相同但参数约 4 倍；
- 共享 A + type router 4 头静态 in-rule 0.85；局部学习后 in-rule/exception 1.00；
- 共享 A + source router 4 头静态 in-rule 0.38；
- 结构修正：保持 B 为 Level-1 默认构造；多头只在多关系/多目标/多跳任务中启用；路由器至少需要 type/关系条件。

### 5.4　B-R 多跳结果（2026-12-24，5 seeds）

多跳/序列组合已完成，详见 [E4 报告](memsoul-2.0-experiment-04-multihop.md)：

- hard top-1 路径：2-hop/3-hop accuracy 1.00；
- soft top-4 路径：2-hop 同类型/混合 0.395/0.657，3-hop 0.425/0.703；
- one-hop 测试 1.00，单步 baseline 对组合目标 0.00；
- 快痕迹 \(h\) 激活后 2-hop accuracy 1.00；衰减 50 步回到 soft 基线；再激活恢复；
- 第二跳真实边消融 accuracy 0.00，随机边消融 0.45；第一跳消融不特异。

结构修正：多跳需要稀疏/锐利激活；soft top-4 会扩散；快痕迹可暂时稳定多跳路径。

### 5.5　结构扫描结果（2026-12-24，5 seeds）

门控/稀疏/温度/阈值/局部规则扫描已完成，详见 [E5 报告](memsoul-2.0-experiment-05-gate-scan.md)：

- top-4/T=0.2 是坏中间组合（2-hop 0.395/0.657）；top-1、top-8、dense 都 1.00；hard top-1 始终 1.00；
- T=0.05/0.1 时 top-4 也精确；T=0.5/1.0 的 one-hop 掉到 0.69/0.44；
- theta=0 失败（one-hop 0.09）；theta=1.0 可把 top-4/T=0.2 的 2-hop 拉回 1.00；
- delta 与 Hebbian 在当前任务上等价（exception 局部学习都 1.00）；
- 结构修正：多跳推荐 top-1 hard 或低温（T≤0.1）top-m，或 dense 分布；不要默认 top-4/T=0.2。

### 5.6　快痕迹扫描结果（2026-12-24，5 seeds）

快痕迹的衰减/重置扫描已完成，详见 [E6 报告](memsoul-2.0-experiment-06-fasttrace-scan.md)：

- timer 单次激活 exception accuracy 1.00；leaky（λ=0.9）仍 0.00，λ=0.5 为 0.45；
- timer λ=0.8/0.9 的激活在 10 步后基本衰减；0.95 在 10 步仍有 0.61；0.99 在 50 步 0.61、100 步 0.11；
- timer 再激活恢复到 1.00；leaky 只回到弱单次激活；
- 2-hop target_p 随 h 衰减，但 T=0.1 下 accuracy 保持 1.00。

结构修正：默认 timer 的“激活即重置”；λ_h 作为显式窗口变量；leaky 仅作积分器候选。

### 5.7　尺度/例外比例结果（2026-12-24，5 seeds）

详见 [E7 报告](memsoul-2.0-experiment-07-scale.md)：

- N=16/32/64 one-hop 都 1.00；target_p 0.857/0.453/0.299；hard top-1 多跳都 1.00，soft 多跳 N=64 退化（0.332/0.681）；
- K=2/4/8 不影响当前指标；
- d=4/8/16 one-hop 1.00/1.00/0.92；d=8 多跳最好，d=16 静态泛化下降；
- exception_frac 到 0.75 时局部 exception 仍 1.00；每行单目标，没有同源多目标干扰。

结构修正：N 增大时 soft 多跳需要更低 T 或 top-1；尺度与 gate 锐度耦合。

### 5.8　Hebbian/门控 baseline 结果（2026-12-24，5 seeds）

详见 [E8 报告](memsoul-2.0-experiment-08-hebbian-baseline.md)：

- 归一化 Hebbian：one-hop 0.89/0.290，局部后 1.00/1.00、target_p 0.968/0.968；
- B-backprop：one-hop 1.00/0.453，局部后 target_p 0.928/0.924；
- Hebbian raw：one-hop 0.51，说明归一化/尺度必要；
- dense/top-1 target_p 0.378/1.000；B-MH type router 静态 0.85；A 静态约 0.03。

结论：Hebbian 外层积是无梯度共享算子的可行 baseline；局部修正仍是精度主来源；backprop 的静态泛化更好。

### 5.9　多目标干扰结果（2026-12-24，5 seeds）

详见 [E9 报告](memsoul-2.0-experiment-09-multitarget.md)：

- both（共享学两个目标）：静态 p1+p2=0.607、both top-2=1.00；局部后 p1+p2=0.925；
- single（目标 2 在 test 才出现）：静态 p1+p2=0.453、both top-2=0.00；局部后 p1+p2=0.956、both top-2=1.00；
- 单头 B 能表达双峰；局部记忆可增量加入新目标而不破坏 top-2。

待补：每源 >2 目标、冲突目标、跨类型干扰，以及 TTT/Titans-like、PathNet/HAT/RigL、独立外部查表 baseline。

### 5.10　容量曲线结果（2026-12-24，5 seeds）

详见 [E10 报告](memsoul-2.0-experiment-10-capacity.md)：

- both：M=1/2 静态 all-top-M 1.00；M=3/4 为 0.75；局部后 M=1–4 都 1.00；
- single：共享只学目标 0，静态 all-top-M 0.00；局部后 M=2/3/4 都 1.00；
- top1 始终 1.00；容量受 top_m=4 限制；M>4 和冲突目标未测。

待补：TTT/Titans-like、PathNet/HAT/RigL、独立外部查表、跨类型/冲突目标。

### 5.11　TTT/Titans-like baseline 结果（2026-12-24，5 seeds）

详见 [E11 报告](memsoul-2.0-experiment-11-ttt-titans.md)：

- B 局部：final in-rule/exception 1.00/1.00，target_p 0.928/0.924；
- TTT：0.91/0.88，target_p 0.409/0.390；
- Titans-like（decay=0.99+surprise）：0.85/0.53，target_p 0.400/0.298；
- 共享 fast-weight 在同一类型的多个关联间产生干扰；逐边局部修正更适合当前任务。

待补：PathNet/HAT/RigL、独立外部查表、跨类型/冲突目标。

### 5.12　硬路由与外部查表结果（2026-12-24，5 seeds）

详见 [E12 报告](memsoul-2.0-experiment-12-hard-router-lookup.md)：

- 硬 type router：静态 in-rule 0.56 / target_p 0.287；局部后 1.00，target_p 0.682/0.620；
- soft type router 静态 0.85；单头 B 静态 1.00；
- 外部查表：train 1.00；held-out 静态 0.01；局部后 1.00；
- 完整 PathNet/HAT/RigL 未复现，当前为结构 analog；外部表不能作为主模型。

### 5.13　容量上限结果（2026-12-24，5 seeds）

详见 [E13 报告](memsoul-2.0-experiment-13-capacity8.md)：

- top_m=8，M=5–8：both 静态 all-top-M 0.50/0.25/0.00/0.00；局部后都 1.00；
- single 静态 all-top-M 全 0、top1 1.00；局部后 all-top-M 都 1.00；
- 静态正目标质量 0.69–0.75（both）；局部后 0.914–1.000；
- 单头共享静态容量在 M>4 饱和；逐边局部修正可撑到 M=8。

### 5.14　bias/正则扫描结果（2026-12-24，5 seeds）

详见 [E14 报告](memsoul-2.0-experiment-14-regularization.md)：

- weight decay 0–1e-2：one-hop 1.00、target_p 0.453–0.450、局部 1.00、2-hop 1.00；
- wd=0.1：one-hop 0.99、target_p 0.416、2-hop soft 0.935/hard 0.985；局部仍 1.00；
- bias 会过拟合（E2：带 bias 0.10 vs 无 bias 1.00）；
- 当前默认无 bias、无强正则。

## 6　当前约束

- **固定神经元/表征**：Level 1 不训练 embedding、不新增概念。
- **无外部 store**：主模型不允许外部 key-value 表、检索器、额外缓存；外部表只作为 baseline。
- **不把“记忆在模型内”当创新**：相关工作的部件先例已经很多；本阶段要检验的是类型化局部激活算子这一原语及其四重角色。
- **不预写结论**：E1 是探索性的；失败结果保留并用于改构造。
- **短/长记忆归 mem-info**：2.0 不使用 short/long 分类作为模型标签或实验目标。

## 7　下一步

Level-1 阶段已完成：E1–E14 覆盖构造 A/B、B-MH、B-R、类型/bias/正则、门控/稀疏/温度/阈值、局部规则、快痕迹衰减/重置、未激活不写入、推理期局部学习、输出贡献/路径消融、尺度/干扰/容量和关键 baseline。最终结论见 [最终报告](memsoul-2.0-final-report.md)：保留 B 为当前最小/最合适构造；单头、类型私有、无 bias、逐边局部修正、timer 快痕迹；多跳使用 hard/top-1 或低温门控。

后续另立 goal 的方向：把 B 放入真实多头/Transformer 或天然任务；多跳/序列和更长时记忆；冲突目标/更大容量；补完整 PathNet/HAT/RigL；论文写作在实验完成后再决定。短/长记忆与三系统对应仍归 mem-info。
