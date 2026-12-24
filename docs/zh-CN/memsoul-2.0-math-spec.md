# Mem-soul 2.0 数学规格（M0）：类型化局部激活算子与 Level-1 实验

2026 年 12 月 24 日 · 实验前候选形式化 · 工作稿

本文把[核心原语](memsoul-2.0-core-primitive.md)写成第一版可计算形式，并固定 Level-1 实验契约。具体函数形式、局部学习规则和超参数都是候选，允许在实验中调整；固定的是逻辑闭环、数据流和可证伪判据。第一阶段只研究 Level 1（固定神经元/表征，只学连接/激活路径），不研究新增神经元、表征学习和短/长记忆分类。

## 1　模型对象

设固定概念集合 \(V=\{1,\ldots,N\}\)，固定关联类型集合 \(K=\{1,\ldots,M\}\)。概念表征固定（E1 用 one-hot 或固定 embedding），不参加训练。

对每个源概念 \(i\)、目标概念 \(j\)、关联类型 \(k\)：

- \(r_{i;j,k}\)：**静息态/常态连接强度**（慢变量，可训练，也可推理期局部更新）；
- \(h_{i;j,k}(t)\)：**快激活痕迹**（快变量，激活时重置/加强，随后衰减）；
- \(G_{i;j,k}(t)\in(0,1)\)：**激活门控/通过概率**；
- \(a_i(t)\)：概念/神经元的激活状态；
- 活跃支持 \(A_t=\{(i,j,k):G_{i;j,k}(t)>\tau\}\)：本次真正参与计算/更新的路径。

局部算子属于源概念 \(i\)：它在类型维 \(k\) 上规定到下游 \(j\) 的激活关系。全局激活网络是所有局部算子的组合。

## 2　门控与势垒

\[
G_{i;j,k}(t)
=
\sigma\!\left(\frac{r_{i;j,k}+h_{i;j,k}(t)-\theta_{i;j,k}}{T}\right),
\]

其中 \(\theta_{i;j,k}\) 是阈值，\(T\) 是温度。等价地定义势垒

\[
B_{i;j,k}(t)=\theta_{i;j,k}-r_{i;j,k}-h_{i;j,k}(t),
\qquad
G=\sigma(-B/T).
\]

\(r,h\) 升高则势垒降低、通过概率上升；衰减则势垒回升。这就是“山谷”的数学形式。E1 默认 \(\theta=0, T=1\)，后可调。

## 3　Level-1 第一版：类型化局部激活图（构造 A）

### 3.1 前向

对一次查询（源概念 \(i\)、关联类型 \(k\)），先计算到所有目标的门控：

\[
g_{j}=G_{i;j,k}(t),\qquad j=1,\ldots,N.
\]

候选输出分布：

\[
p_{j}=
\frac{g_{j}}{\sum_{j'}g_{j'}+\epsilon}.
\]

可选稀疏化：保留 top-\(m\) 个 \(g_j\)，其余置 0 后归一化；E1 先做无 top-\(k\) 的版本，top-\(m\) 作为消融。

预测目标为 \(\hat j=\arg\max_j p_j\)。损失可用交叉熵；E1 同时记录目标概率 \(p_{j^\ast}\) 和所有非目标的概率质量。

### 3.2 快痕迹

E1 采用“计时器式”候选：

\[
h_{i;j,k}(t+1)=
\begin{cases}
1, & \text{若 }(i,j,k)\text{ 在本步被强激活/强化},\\
\lambda_h\,h_{i;j,k}(t), & \text{否则},
\end{cases}
\qquad h\ge 0.
\]

- 激活强于阈值时 \(h\) 重置为 1；否则按 \(\lambda_h\)（如 0.9）衰减；
- 衰减到 0 后不再衰减，等待再次激活；
- 衰减过程中再次激活会重置/加强后继续衰减。

备选（后续可比较）：泄漏积分器 \(h_{t+1}=\max(0,\lambda_h h_t+\eta_h a_i a_j)\)；E1 先用计时器式，保持“重置衰减”的直觉。

### 3.3 慢静息态

两种更新路径并存：

1. **训练期初始化**：\(r\) 是可训练参数，用反向传播在训练关联集上训练。
2. **推理期局部学习**：只更新当前被激活的源概念/路径，使用局部监督信号。

E1 的局部监督候选（delta 规则）：

\[
r_{i;j,k}
\leftarrow
r_{i;j,k}
+\eta_r\bigl(y_j-p_j\bigr),
\]

其中 \(y\) 是外部监督的 one-hot 目标，\(p\) 是当前输出分布。该更新：

- 只作用于当前查询的源 \(i\) 和类型 \(k\)；
- 只作用于当前被激活/被监督的路径；
- 没有贡献的路径通过 \(p_j\) 的归一化/负项被降低；
- 不需要全局反向传播，可在 inference 阶段进行；
- 可与训练期反向传播初始化的 \(r\) 并存。

E1 先测试“随机初始 \(r\) + 局部学习”，再测试“反向传播初始化 \(r\) + 局部学习新关联”。两者分开报告。

### 3.4 不激活与局部性

- 若查询源不是 \(i\)，或激活链未到达 \(i\)，则不更新 \(i\) 的 \(r_{i;\cdot,\cdot}\)；只进行自然的 \(h\) 衰减。
- \(h\) 的衰减按时间常数对所有路径进行；新写入只发生在被激活/被监督的路径。
- 局部性审计：记录更新前后 \(\Delta r,\Delta h\)，检查路径外/未激活源的变化是否为零（或只由全局衰减解释）。

### 3.5 与注意力门控的对应

对 Transformer 层，构造 B 将使用：

\[
A^{\mathrm{eff}}_{ij}(t)
=
A^{\mathrm{attn}}_{ij}
\cdot
G_{ij}(t),
\]

或按类型展开为多个头/消息通道 \(G_{ij}^k\)。E1 的构造 A 是它的单跳/单层极限：源 \(i\) 的局部算子给出对目标 \(j\) 的门控分布。若 E1 成立，再把同一算子嵌入构造 B（类型化门控注意力）。

## 4　Level-1 实验 E1（构造 A）

### 4.1 任务

- \(N=32\) 个固定概念，\(M=4\) 个关联类型；概念用 one-hot 或固定随机 embedding，不训练。
- 构造一个随机类型化关联表：对每个 \((i,k)\) 选一个目标 \(j^\ast\)（可允许多目标；E1 先单目标）；训练/测试按 \((i,k)\) 划分，测试对不出现在训练中。
- 一次 trial：给出源概念 \(i\)、类型 \(k\)，以及监督目标 \(j^\ast\)；模型输出 \(p\)；可进行局部学习。
- 评估：给出来源 \(i\)、类型 \(k\)，不提供目标，检查 \(p\) 是否把质量放到 \(j^\ast\)。

### 4.2 实验阶段

| 阶段 | 初始 \(r\) | 更新方式 | 目的 |
|---|---|---|---|
| E1a | 随机 | 仅局部 delta 学习 | 验证“激活/监督→路径静息态改变”本身 |
| E1b | 反向传播在训练关联上训练 | 推理期局部学习新关联 | 验证“初始化 + 推理期局部学习”的双路径 |
| E1c | E1a/E1b 的已学模型 | 停止激活/衰减 | 验证快痕迹衰减与再次激活重置 |
| E1d | 已学模型 | 路径消融 | 验证门控/路径与回忆的因果性 |

### 4.3 对照

| 名称 | 变化 | 目的 |
|---|---|---|
| Static | \(r,h\) 不学习；只用随机/训练后的静态门控 | 无记忆/无局部学习基线 |
| No-H | \(h=0\)，只学 \(r\) | 快痕迹是否必要 |
| No-R-learning | \(r\) 冻结，只有 \(h\) 重置/衰减 | 静息态学习是否必要 |
| Softmax/backprop | 同容量 softmax 输出，用全局反向传播训练 | 全局学习基线 |
| External table | 直接存 \((i,k)\to j^\ast\) 的查表 | 外部记忆上界（不是无外部记忆模型） |
| Top-m 稀疏 | 门控 top-\(m\) 归一化 | 稀疏化是否损失性能 |

### 4.4 指标

- 测试目标准确率、目标概率 \(p_{j^\ast}\)、非目标概率质量；
- 学习曲线（trial 数 vs 准确率/目标概率）；
- 衰减曲线（无激活步数 vs \(p_{j^\ast}\)）、再次激活后的重置幅度；
- 类型特异准确率（同一源 \(i\)、不同 \(k\) 是否路由到不同目标）；
- 路径消融前后性能差；
- 局部性：源 \(i\) 更新时，其他源 \(r\) 的变化量；未激活路径的 \(h/r\) 变化量；
- 稀疏度：门控超过阈值的比例；
- 5 个随机种子（0–4）的均值/标准差和逐 seed 结果。

### 4.5 探索性判据

E1 是探索性的：

1. 仅局部学习（E1a）能显著提高测试目标概率，而不是靠查表/外部 store；
2. 反向传播初始化 + 推理期局部学习（E1b）能在未见关联上继续提高；
3. 停止激活后目标概率下降，再次激活后可恢复/提升（E1c）；
4. 路径消融显著破坏对应目标，路径外消融不产生同等破坏（E1d）；
5. 类型特异：同一源不同 \(k\) 有不同路由；
6. 只有被激活源的 \(r\) 被更新，未激活源保持不变。

如果 E1a 失败，优先检查：门控初始/学习率/归一化、目标分布是否可分、局部 delta 规则是否过于简单；如果 E1b 失败，检查训练初始化是否把新关联锁死。负结果必须保留。

## 5　实现约定

计划文件：

```
docs/zh-CN/memsoul-2.0-core-primitive.md
docs/zh-CN/memsoul-2.0-math-spec.md
memsoul-2.0/src/tlan.py
memsoul-2.0/src/tasks.py
memsoul-2.0/experiments/exp01_tlan.py
memsoul-2.0/experiments/configs/exp01.json
memsoul-2.0/experiments/results/
```

默认参数（可调）：

- \(N=32\), \(M=4\), \(\theta=0\), \(T=1\), \(\lambda_h=0.9\), \(\eta_r=0.1\);
- 局部学习 trial 数：20–100；反向传播初始化：若干 epoch；
- 随机种子 0–4；固定训练/测试划分 seed；
- 环境：PyTorch；记录 torch 版本、设备、参数量、运行命令。

实现注意：

- 概念表征固定，不训练 embedding；不新增概念/神经元；
- \(r\) 是慢静息态参数，\(h\) 是快痕迹状态；只对活跃路径做局部写入；
- \(h\) 的衰减按时间常数进行，衰减到 0 停止；再次激活重置；
- 评估时不给目标；训练/局部学习时给目标；
- 外部查表只作为 baseline，不参与主模型。

## 6　构造 B：共享类型化门控注意力 + 局部记忆

构造 A 是表格型局部算子，不能把 train 行的反向传播初始化迁移到未见 \((source,type)\) 行。构造 B 因此引入**共享、可由反向传播初始化的完整算子**，同时保留每个神经元/头的局部激活算子与快痕迹。

### 6.1 表达式

固定概念表征 \(E\in\mathbb{R}^{N\times d}\)（不训练）。对类型 \(k\)，共享双线性算子 \(A_k\in\mathbb{R}^{d\times d}\) 给出共享 logit：

\[
\ell^{\mathrm{shared}}_{i;j,k}
=
\langle A_k E_i,E_j\rangle
+b_{j,k}.
\]

每个神经元/类型仍有局部慢修正 \(\ell^{\mathrm{local}}_{i;j,k}\) 与快痕迹 \(h_{i;j,k}(t)\)：

\[
\ell^{\mathrm{eff}}_{i;j,k}(t)
=
\ell^{\mathrm{shared}}_{i;j,k}
+
\ell^{\mathrm{local}}_{i;j,k}
+
h_{i;j,k}(t),
\qquad
G_{i;j,k}(t)=\sigma\!\left(\frac{\ell^{\mathrm{eff}}_{i;j,k}(t)-\theta}{T}\right).
\]

输出分布 \(p\) 由 \(G\) 归一化（可 top-\(m\)）。在 Transformer 层中对应 \(A^{\mathrm{eff}}=A^{\mathrm{attn}}\odot G\)；这里是一个单头/类型化的双线性门控注意力。

### 6.2 训练与推理

- 共享 \(A_k,b\)：在 train 关联上用反向传播训练（dense softmax），之后冻结。
- 局部 \(\ell^{\mathrm{local}}\)：初始为 0；推理期用局部 delta 更新，只更新当前查询的源/类型行。
- 快痕迹 \(h\)：激活时重置，否则衰减；用于短时激活记忆。
- 主结果使用**无 bias** 的共享算子：pilot 中带 bias 会在 train 上过拟合，测试 in-rule 准确率明显下降（5 seeds 约 0.10 vs 无 bias 约 1.00）。

### 6.3 E2 任务与结果

任务：循环关系任务。对每个类型 \(k\)，源 \(i\) 的 in-rule 目标是 \((i+\text{shift}_k)\bmod N\)；train/test 按源划分；test 再分为 in-rule（遵循共享关系）与 exception（随机目标，只能靠局部学习）。固定 \(N=32, M=4, d=8\)，\(K\) 个平移 \(1,2,3,5\)，test_frac=0.3，exception_frac=0.5，5 seeds。

| 模型 | in-rule accuracy | in-rule target_p | exception accuracy | exception target_p |
|---|---:|---:|---:|---:|
| A（表格）train 后静态 | 0.03 | 0.023 | 0.03 | 0.023 |
| A（表格）局部学习后 | 1.00 | 0.830 | 1.00 | 0.830 |
| B 共享静态（无 bias） | 1.00 | 0.306 | 0.00 | 0.019 |
| B 共享 + 局部学习 | 1.00 | 0.718 | 1.00 | 0.657 |
| B 共享静态（dense softmax） | 1.00 | 0.189 | 0.00 | 0.024 |
| B 共享静态（带 bias） | 0.10 | 0.166 | 0.04 | 0.032 |

补充：

- B 局部学习只改变 test 源行；未激活源行最大改变量为 0。
- exception 局部路径消融：真实局部路径消融后 exception accuracy ≈0.11、target_p≈0.06；随机局部路径消融后 ≈1.00、target_p≈0.63。
- B 的快痕迹：base exception accuracy 0.00；单次激活后 0.49；衰减后 0.05；再激活后 0.49（in-rule 始终 1.00）。

结论：构造 B 的共享算子能泛化学习到的类型化关系；局部修正能在推理期学习共享算子不知道的例外/新连接；快痕迹能提供短时的激活偏好；稀疏门控相对 dense softmax 提高了目标概率（0.306 vs 0.189），但 accuracy 相同。bias 会在小样本 train 上过拟合，主设定应去掉或正则化。

当前限制：任务仍是合成的循环关系；固定 circular embeddings；top-\(m\) 造成目标概率偏低（多个候选分数相近）；类型共享/去类型对照、多跳、Transformer 多头嵌入尚未做。这些是后续工作，不影响本阶段“共享算子 + 局部记忆 + 快痕迹”的最小验证。

### 6.4 B-MH（多头/Transformer 版本）结果

把 B 扩展为多头：类型 \(k\)、头 \(h\) 有共享双线性算子 \(A_{k,h}\)；头路由 \(\alpha_{k,h}\)（type router）或 \(\alpha_{i,k,h}\)（source router）；组合门控为各头门控的加权和。实验结果见 [E3 报告](memsoul-2.0-experiment-03-bmh.md)：

- 每类型 4 头（无共享）静态 in-rule 1.00、target_p 0.306，与单头 B 相同，但参数约 4 倍；
- 共享 A + type router 4 头静态 in-rule 0.85，略低于 B；推理期局部学习后 in-rule/exception 都到 1.00；
- 共享 A + source router 4 头静态 in-rule 0.38，明显弱于 type router；
- 结论：B 仍是当前 Level-1 单关系任务的最小/最合适构造；多头留给多关系/多目标/多跳任务。

### 6.5 B-R（多跳/序列）结果

只在一跳关系上训练 B 的共享算子，再用同一类型化转移矩阵组合成 2-hop/3-hop。结果见 [E4 报告](memsoul-2.0-experiment-04-multihop.md)：

- hard top-1 路径：2-hop/3-hop accuracy 1.00；
- soft top-4 路径：2-hop 同类型/混合 accuracy 0.395/0.657，3-hop 0.425/0.703；
- one-hop 测试 accuracy 1.00，单步 baseline 对组合目标 accuracy 0.00；
- 对 one-hop 边重置快痕迹 \(h\) 后，2-hop accuracy 回到 1.00；衰减 50 步回到 soft 基线；再激活恢复；
- 第二跳真实边消融 accuracy 0.00，随机边消融 0.45；第一跳消融不特异（soft 转移可重路由）。

结构修正：多跳精确性需要足够稀疏/锐利的激活（hard/top-1 或更强 gate）；soft 激活会随跳数扩散。快痕迹能提高多跳路径精度，但会衰减。

### 6.6 门控/稀疏/温度/阈值/局部规则扫描

详见 [E5 报告](memsoul-2.0-experiment-05-gate-scan.md)。关键结果：

- top-4/T=0.2 是坏中间组合：2-hop same/mixed soft 0.395/0.657；top-1、top-8、dense 都是 1.00；hard top-1 始终 1.00；
- T=0.05/0.1 时 top-4 也精确（2-hop 1.00）；T=0.5/1.0 时 one-hop 掉到 0.69/0.44；
- theta=0 失败（one-hop 0.09）；theta=0.5/1.0 可工作；theta=1.0 在 top-4/T=0.2 下 2-hop 也回到 1.00；
- delta 与 Hebbian（target-only）在当前任务上等价（exception 局部学习都 1.00）；
- 类型私有 vs tie 1.00 vs 0.25、bias 0.10 vs 1.00（E2）仍是有效结构结论。

结构修正：多跳应使用 top-1 hard 或低温（T≤0.1）top-m，或用更完整的 dense 分布；不要默认 top-4/T=0.2。门控锐度/阈值必须作为结构变量报告。

### 6.7 快痕迹衰减/重置扫描

详见 [E6 报告](memsoul-2.0-experiment-06-fasttrace-scan.md)。关键结果：

- timer（激活置 1）单次激活使 exception accuracy 1.00；leaky（\(h\leftarrow\lambda h+(1-\lambda)\)）在 \(\lambda=0.9\) 时仅 0.00，\(\lambda=0.5\) 时 0.45；
- timer 的 retention：\(\lambda=0.8/0.9\) 在 10 步后基本衰减；0.95 在 10 步仍有 0.61；0.99 在 50 步 0.61、100 步 0.11；
- 再激活可恢复 timer 的 1.00；leaky 只能回到其弱单次激活水平；
- 2-hop target_p 随 \(h\) 衰减，但 T=0.1 下 accuracy 保持 1.00；fast trace 影响概率/置信度，不仅 accuracy。

结构修正：默认使用 timer 的“激活即重置”语义；\(\lambda_h\) 作为显式窗口变量（10/50/100 步分别近似 0.8–0.9/0.95/0.99）；leaky 作为积分器候选，不作为默认。

### 6.8 尺度与例外比例

详见 [E7 报告](memsoul-2.0-experiment-07-scale.md)。在推荐设定 \(top_m=4,T=0.1\) 下：

- \(N=16/32/64\)：one-hop 都 1.00；target_p 0.857/0.453/0.299；soft 2-hop 1.00/1.00/0.332（same），hard top-1 都 1.00；
- \(K=2/4/8\)：当前指标不变；
- \(d=4/8/16\)：one-hop 1.00/1.00/0.92；d=8 的多跳最好；d=16 出现静态泛化下降；
- exception_frac=0/0.25/0.5/0.75：局部 exception 都可到 1.00；当前任务是每行单目标，尚未测试同一行多目标干扰。

结构修正：N 增大时 soft 多跳需要更低温度或 hard/top-1；尺度参数与 gate 锐度耦合。d 需要与数据量/正则匹配。

### 6.9 Hebbian/fast-weight baseline

详见 [E8 报告](memsoul-2.0-experiment-08-hebbian-baseline.md)。同任务、同门控/局部修正：

- B-backprop：one-hop 1.00、target_p 0.453；局部后 target_p 0.928/0.924；
- B-Hebbian（按样本数归一化）：one-hop 0.89、target_p 0.290；局部后 target_p 0.968/0.968；
- B-Hebbian raw：one-hop 0.51；说明尺度归一化必要；
- B-dense/ top-1：one-hop 1.00；target_p 0.378 / 1.000；
- B-MH type router：静态 0.85、局部后 1.00；A 表格：静态约 0.03。

结论：Hebbian 外层积可作为共享算子的无梯度实现，局部修正仍是精度主来源；backprop B 的静态泛化更好。TTT/Titans-like、PathNet/HAT/RigL、独立外部查表、多目标干扰仍待做。

### 6.10 多目标干扰

详见 [E9 报告](memsoul-2.0-experiment-09-multitarget.md)。每个 \((source,type)\) 两个目标：

- both：共享算子训练时学两个目标，静态 p1+p2=0.607、both top-2=1.00；局部后 p1+p2=0.925；
- single：共享只学目标 1，目标 2 在 test 才出现；静态 p1+p2=0.453、both top-2=0.00；局部后 p1+p2=0.956、both top-2=1.00；top-1 始终 1.00；
- 单头 B 可以表达双峰关联；局部记忆可以在已有共享目标上加入新目标而不破坏 top-2。

尚未测试每个源 >2 个目标、冲突目标和跨类型干扰；目前多目标不构成容量上限。

### 6.11 多目标容量曲线

详见 [E10 报告](memsoul-2.0-experiment-10-capacity.md)。\(top_m=4\)，M=1–4：

- both：M=1/2 静态 all-top-M 1.00；M=3/4 降到 0.75；局部后 M=1–4 都 1.00；
- single（共享只学目标 0）：静态 all-top-M 0.00；局部后 M=2/3/4 都 1.00，top1 始终 1.00；
- 正目标质量：both M=1/2/3/4 静态 0.453/0.607/0.735/0.948；局部后 0.928/0.925/0.937/1.000。

结论：单头 B 可表达多个目标；局部修正可把 M≤4 的目标全部放入 top-4。容量与 top_m 耦合；M>4、跨类型重叠/冲突尚未测试。

### 6.12 TTT / Titans-like baseline

详见 [E11 报告](memsoul-2.0-experiment-11-ttt-titans.md)。共享 fast-weight 在线梯度 vs B 逐边局部修正（相同任务、相同 20 trial）：

- B 局部：final in-rule/exception 1.00/1.00，target_p 0.928/0.924；
- TTT（每类型一个 fast matrix，无 local）：0.91/0.88，target_p 0.409/0.390；
- Titans-like（decay=0.99 + surprise）：0.85/0.53，target_p 0.400/0.298；
- base 静态三者相同（in-rule target_p 0.453、exception 0）。

结论：共享 fast-weight 会在同一类型的多个关联间产生干扰；逐边局部修正的记忆粒度更适合当前 Level-1 任务。TTT 的超参数未完整扫描，比较的是相同 20-trial 预算下的简化版。

### 6.13 硬路由与外部查表 baseline

详见 [E12 报告](memsoul-2.0-experiment-12-hard-router-lookup.md)。同任务、5 seeds：

- B-MH hard type router（straight-through top-1）：静态 in-rule 0.56 / target_p 0.287；局部学习后 in-rule/exception 1.00，target_p 0.682/0.620；
- B-MH soft type router（E3）：静态 0.85；单头 B：静态 1.00；
- 外部查表：train 1.00，held-out 静态 in-rule 0.01 / target_p 0.031；局部后 1.00；
- 结论：硬路由/硬注意力在单关系任务上降低静态泛化；外部表只记忆不泛化；完整 PathNet/HAT/RigL 算法未复现，当前覆盖的是结构 analog（模块/type 路由、top-m 激活、硬路径）。

### 6.14 容量上限（M=5–8，top_m=8）

详见 [E13 报告](memsoul-2.0-experiment-13-capacity8.md)。top_m=8，每行 M=5–8 目标：

- both：静态 all-top-M 0.50/0.25/0.00/0.00（M=5/6/7/8），top1 0.885/0.500/0.440/0.745；局部后 all-top-M 都 1.00；
- single：静态 all-top-M 全 0，top1 1.00；局部后 all-top-M 都 1.00；
- 静态正目标质量 0.69–0.75（both）、0.426（single）；局部后 0.914–1.000。

结论：单头共享算子静态容量在 M>4 开始饱和；局部逐边修正可把 M=8 全部放入 top-8。容量限制来自共享表达，不只是 top_m 槽数；M>8 与冲突目标仍未测。

### 6.15 bias/正则扫描

详见 [E14 报告](memsoul-2.0-experiment-14-regularization.md)。weight decay（top_m=4,T=0.1,无 bias）：

- wd=0/1e-4/1e-3/1e-2：one-hop 1.00、target_p 0.453–0.450、局部 1.00、2-hop 1.00；
- wd=0.1：one-hop 0.99、target_p 0.416、2-hop soft 0.935/hard 0.985；局部仍 1.00；
- bias 会过拟合（E2：带 bias 0.10 vs 无 bias 1.00）。

结论：当前规模不需要额外 weight decay；默认无 bias、无强正则。

## 7　边界

- 不研究新增神经元/连接（Level 3），不研究表征学习（Level 2）；短/长记忆分类与三系统对应归 mem-info。
- 不把“外部查表”当作模型能力；外部查表只作为上界对照。
- 不预先宣称“本原语已被证明”；E1 是探索性验证，结果可能失败并需要改构造。
- 所有候选函数形式、重置规则、类型维和门控位置都是可调设计；本文固定的是逻辑闭环与实验的因果判据。

## 8　Level-1 定稿规格（M5）

### 8.1 推荐构造

固定概念表征 \(E\)，不训练或新增表征。对类型 \(k\)，共享双线性算子 \(A_k\) 给出

\[
\ell^{\mathrm{shared}}_{i;j,k}=\langle A_k E_i,E_j\rangle ,
\]

推理时的有效 logit 为

\[
\ell^{\mathrm{eff}}_{i;j,k}(t)
=
\ell^{\mathrm{shared}}_{i;j,k}
+\ell^{\mathrm{local}}_{i;j,k}
+h_{i;j,k}(t),
\qquad
G=\sigma\!\left(\frac{\ell^{\mathrm{eff}}-\theta}{T}\right),
\]

再按 top-\(m\) 截断、归一化得到 \(p\)。共享 \(A_k\) 由反向传播初始化后冻结；推理期只更新逐边 \(\ell^{\mathrm{local}}\) 和快痕迹 \(h\)。快痕迹采用 timer：激活置 1，否则按 \(\lambda_h\) 衰减；再次激活重置。

### 8.2 推荐默认值

| 项 | 推荐 |
|---|---|
| 头数 | 单头（B）；仅多关系/多目标/多跳时考虑 B-MH |
| 类型共享 | 类型私有 \(A_k\)；tie-types 会失败（0.25 vs 1.00） |
| bias | 无（带 bias 过拟合：0.10 vs 1.00） |
| 多跳/组合 | hard top-1，或 \(T\le0.1\) 的 top-\(m\)；避免 top-4/T=0.2 |
| 单跳 | top-4、\(T\le0.1\) 可工作；top-1 置信度最高 |
| \(\theta\) | 0.5 左右；0 会使门控失效 |
| 局部更新 | delta；target-only Hebbian 在当前任务等价 |
| 快痕迹 | timer；\(\lambda_h\) 按窗口选择（10/50/100 步约 0.8–0.9/0.95/0.99） |
| weight decay | 当前任务无需；强正则伤害共享算子 |
| 外部表 | 仅作上界/下限对照，不作主模型 |

### 8.3 定稿判据与边界

- 支持：共享算子泛化（B vs A）、局部学习/不写入/路径消融、类型维度、多跳 hard 组合、快痕迹 timer、容量 M≤8 的局部增量（E1–E14）。
- 收窄：多头不是单关系默认；硬 top-1 路由脆；top-4/T=0.2 不适合多跳；共享单头容量在 M>4 饱和；TTT/Titans-like 共享 fast-weight 有干扰。
- 未覆盖：自然任务/真实 Transformer 深度堆叠、Level 2/3、完整 PathNet/HAT/RigL、跨类型/冲突目标、M>8。
- 结论限定：这是 Level-1 合成任务的可行性验证，不是原语的普遍证明；不写论文，短/长记忆与三系统仍归 mem-info。

### 8.4 阶段状态

- M0 原语/数学规格：完成。
- M1 B-MH：完成（B 仍为默认）。
- M2 B-R 多跳：完成（hard 路径可组合）。
- M3 结构扫描：完成（gate/type/bias/局部规则/快痕迹）。
- M4 尺度/干扰/baseline：完成（含已声明的结构 analog 与限制）。
- M5 最终实验报告：`memsoul-2.0-final-report.md`。
- M6 决策：保留 B 为 Level-1 最小构造；后续进入真实架构/自然任务时另立目标。

## 9　Level-1.5 放大规格

### 9.1 范围

固定 token embedding/概念表征，不新增神经元、不训练表征、不写论文。放大到 \(N\le128,K\le16,d\le32,M\le8,L\le16\)。短/长记忆与三系统归 mem-info。

### 9.2 结果摘要

- **B 单头**：N128/K16/d32/M1 的 one-hop top1/all-top-M 为 1.00，static target_p 0.414、local 0.917（10 seeds）。
- **M=8**：满配静态 all-top-M 0.982，局部 0.994（10 seeds）。
- **多跳**：hard top1 在 L=16 仍 1.00；soft top4 在 L=16 降到 0.844/0.868（10 seeds）。
- **B-MH**：每类型 4 头静态 0.977；共享 A + type router 0.116（5 seeds）。
- **Tiny Transformer**：固定 embedding 2 层 dense test 0.865（10 seeds）；稀疏 top2 0.784、MoE 0.805、sparse+MoE 0.800（5 seeds）；500-epoch dense 0.697。
- **baseline**：A 静态 0.008，局部 1.0；归一化 Hebbian one-hop 0.777，局部 1.0；带例外时 B 局部 1.0，TTT 0.889，Titans-like 0.009。

### 9.3 定稿建议

- 默认仍是 **B 单头 + 类型私有 A_k + 无 bias + 逐边 delta + timer 快痕迹**。
- 长序列/多跳用 hard top-1 或低温门控；soft top4 在长序列会稀释。
- B-MH 只在多关系/多目标/多跳且单头容量不足时考虑；共享头 + type router 在放大后不能作为默认。
- 小型 Transformer/MoT 不是当前任务的更优替代；若要进入真实 Transformer/自然任务，必须另立目标，并重新做公平预算、局部学习/快痕迹和 dense/MoT 对照。
- 数据少时不要孤立放大 d；N 增大主要降低置信度；共享单头容量在 M>4 饱和。

### 9.4 阶段状态

- S1 尺度/容量：完成（[E15](memsoul-2.0-experiment-15-scale-up.md)）。
- S2 多跳/序列：完成（[E16](memsoul-2.0-experiment-16-multihop-scale.md)）。
- S3 Tiny Transformer/MoT：完成（[E17](memsoul-2.0-experiment-17-tiny-transformer.md)）。
- S4 10-seed 确认与 baseline：完成（[Level-1.5 最终报告](memsoul-2.0-level1.5-report.md)）。
