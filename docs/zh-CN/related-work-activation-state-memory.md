# Mem-soul 2.0 相关工作与创新点定位

2026 年 12 月 24 日 · 定向文献梳理 · 工作稿

本文记录 Mem-soul 2.0 的定向文献检索和定位结论。它不是系统综述；检索覆盖 arXiv、OpenAlex、Crossref、Europe PMC、NeurIPS/ICML/ICLR/ACL 官方页面与普通 web 检索，访问日期为 2026-12-24。目标不是穷尽文献，而是回答三个问题：哪些已有工作已经覆盖了我们的说法；我们的差异可能在哪里；后续实验应该拿谁做对照。

> **2026-12-24 定位更新。** 本文是部件层的文献图谱，仍然有效；但 2.0 第一阶段的当前原语已经收窄为[类型化局部激活算子](memsoul-2.0-core-primitive.md)：每个神经元/概念有类型化的激活矩阵，由静息态 \(r\)、快痕迹 \(h\)、概率门控 \(G\) 组成，同时承担计算、记忆、局部学习和路由。短程/长程记忆分类与三系统对应归 mem-info，不再是 2.0 的第一阶段目标；深度沙漏/上层瓶颈线索也不是本原语的前提。下文的“深度 × 时间尺度 × 线索”定位应视为早期候选，新的实验对比以 [数学规格](memsoul-2.0-math-spec.md) 和 [研究 goal](memsoul-2.0-research-goal.md) 为准。

## 0　一页结论

**已有工作已经覆盖的部分（不能作为主要创新点）**

1. **记忆在模型内部、没有外部记忆库。** Hopfield（1982）在同一个网络中用权重存模式、用激活做召回；LSTM/RNN、reservoir、SSM、fast weights、TTT、Titans 等都没有外部检索库。这一口号不能单独作为贡献。
2. **权重与激活同处一个模型。** Hopfield 是“W 存、A 取”；Ba 等（2016）明确把 activities、slow weights、fast weights 并列为三类变量；TTT 把 hidden state 本身做成一个模型。仅说“把记忆放进模型”并不新。
3. **用激活计算路由。** MoE 的 router 本来就是对激活做低维投影再 top-k；PEER 已把 expert 细到单个神经元；MoRAM 已经去掉显式 router，用每个记忆原子的 intrinsic key 做 self-activation。
4. **只更新被激活路径。** PathNet、HAT、RigL、MoRAM、Local Pheromone Network 都包含“只用/只训练被选中的参数子集”的思想。单独主张这一点会被直接对上。
5. **衰减、遗忘、回忆改写记忆。** Generative Agents/MemoryBank 用外部启发式做 recency decay；神经科学中的再巩固（Nader 等，2000）和 testing effect（Roediger & Karpicke，2006）支持“回忆会改写/强化记忆”。引入遗忘或刷新本身不新。
6. **多时间尺度记忆。** 互补学习系统（McClelland 等，1995）、突触巩固（Benna & Fusi，2016）、Clockwork RNN、Nested Learning、uTTT 等都在做快/慢或多级记忆。仅说“快慢两个时间尺度”不新。

**相对空缺（仅就本次检索范围）**

1. **按网络深度组织快慢记忆**：前层是快衰减、公用、任务无关的激活；后层是慢衰减、条件化的偏好/权重；而不是并列的两个模块、两个张量或两个网络。
2. **长程回忆由上层瓶颈线索回激活**：长程记忆不必靠显式 query/top-k 检索，而由上层沙漏的瓶颈表征重新点燃后层区域。
3. **不新增记忆模块，而是重新分配同一网络的激活与权重资源**：学习对应结构 \(W\) 的改变；回忆对应激活路径重现并可能刷新；没有额外的 memory bank/table/adapter 模块。
4. **可操作的短/长程定义与机制实验**：用衰减率、深度位置、公用度/门控三个维度定义短程和长程，并用路径消融、更新局部性、部分线索复现来检验，而不仅是端到端精度。

**一句话定位**

> 已有工作分别把记忆放在外部 store（NTM、RAG、MemGPT、Mem0、xMemory）、内部激活（RNN、SSM、Transformer-XL、RMT）、快权重（fast weights、DeltaNet）、或额外记忆模块（TTT、Titans、uTTT）里。本文要检验的是：能否不增加独立记忆模块，而把快/慢两种时间尺度组织进同一网络的深度结构中——前层快而公用，后层慢而需线索门控——并让记忆以激活路径的形式直接留在计算网络内。

## 1　假设、术语与必须收紧的表述

### 1.1 当前假设

- **本体**：记忆是网络状态随时间延续的方式；历史信息通过激活差异传递到下一时刻。
- **状态**：系统有快激活 \(a\)、慢偏好 \(p\)、结构权重 \(W\) 和稀疏门控矩阵 \(G\)。前向计算使用 \((W\odot G)a\) 与 \(p\)；只有被门控选中的路径参与本次计算，并且只有被激活的支持集在声明的时间尺度上被更新。
- **短程记忆**：衰减很快、位置靠前、公用度高的激活；任务无关，持续存在，对应连续感知。
- **长程记忆**：衰减很慢、位置靠后、公用度低的慢偏好/路径；只有上层漏斗被相关线索激活时，才重新成为当前可用的激活。
- **学习与记忆**：学习改变能够表示新区分/新关系的结构 \(W\)（可能增加单元或连接）；记忆使用已有的 \(a,p,W\)。回忆是激活路径的重现，并可能刷新 \(p\) 或产生小范围结构变化。

### 1.2 必须收紧的三点

**（1）“激活状态”不能只指持续放电。** 神经科学中 activity-silent 工作记忆的证据（Mongillo 等，2008；Stokes，2015；Rose 等，2016；Wolff 等，2017；Trübutschek 等，2019）已经表明：延迟期记忆可以存在于低活动或沉默的短时突触/兴奋性状态中，并在线索或扰动下重新激活。因此，本项目中的“激活状态”应定义为**广义网络状态**：包含当前激活 \(a\) 和慢偏好/快突触变量 \(p\)，而不是狭义“持续放电”。否则会被直接反驳。

**（2）“学习=只改 W”不完整。** engram 研究（Josselyn & Tonegawa，2020）表明记忆还包含内在兴奋性和突触效能的持久改变。我们的 \(p\)（慢偏好/兴奋性）可以承担其中一部分；因此需要区分：
- 记忆：\(a,p\) 的快速/慢速状态变化，以及被激活路径上的局部小改变；
- 学习：出现新的表示区分或新的结构连接，即 \(W\) 或单元集合的改变。
这条边界本身是待检验问题，不能写成已解决。

**（3）“激活差异驱动写入”不是新的。** DeltaNet 使用预测误差 \(v_t-S_{t-1}k_t\)，TTT 用自监督损失的一步梯度，Titans 用 surprise（梯度幅值）决定写入。若“激活差异”指预测误差/惊讶驱动写入，那么写入规则需要与这些工作逐项对比。我们的差异应落在：差异在深度间如何分配、如何触发慢偏好刷新、以及长程记忆如何被上层瓶颈线索回激活。

## 2　神经科学与认知科学：记忆作为状态、再激活与再巩固

### 2.1 持续活动与吸引子

- **Fuster & Alexander（1971）** 在延迟反应任务中记录到前额叶/丘脑神经元在延迟期持续放电，是“短时记忆=持续活动”的经典经验起点；但只有部分细胞持续放电，且是相关证据，不能证明必要性。
- **Amit & Brunel（1997）、Wang（2001）、Compte 等（2000）** 用 recurrent 网络和突触动力学解释延迟期持续活动；记忆是局部吸引子，线索使网络进入相应模式。
- **Hopfield（1982）** 给出形式化的 content-addressable memory：模式存在权重中，召回是状态轨迹收敛到吸引子；容量约 \(0.14N\)，相关模式会互相干扰并产生伪吸引子。
- **Miller 等（2018）、Bouchacourt & Buschman（2019）** 综述/模型指出工作记忆不是单一稳定模式，而是持续活动、间歇活动、注意与灵活性之间的动态平衡。

**与我们的关系**：支持“短程记忆=快激活状态”“线索→模式补全”“记忆=吸引子/区域”的形式直觉；但吸引子模型是固定权重下的一次召回，缺少快/慢时间尺度和深度组织。我们的 \(p\) 和 \(G\) 是在吸引子之外增加慢偏好与门控。

### 2.2 Activity-silent 与快突触状态

- **Mongillo 等（2008）**：工作记忆可以由短时突触易化（钙动力学）维持，持续放电可以很少；短时记忆的载体是快突触变量，不一定是激活。
- **Stokes（2015）**：动态编码框架；延迟期活动可以衰减/消失，记忆以隐藏状态保存，线索使其重新激活。
- **Rose 等（2016）**：TMS 脉冲可以重新激活已降到基线的潜伏工作记忆表征；效果依赖该记忆后续是否相关。
- **Wolff 等（2017）**：用 impulse/ping 在 EEG 中解码隐藏状态；“忘记”指令可选择性擦除，隐藏状态的编码强度预测记忆精度。
- **Barbosa 等（2020）**：持续活动与 activity-silent 痕迹在 PFC 中并存并相互作用；trial 间的序列偏差可由隐藏痕迹重新点燃解释。
- **Trübutschek 等（2019）**：activity-silent 工作记忆存在，但可能只支持被动存储；操作信息前需要显式再激活；这是对“沉默状态可直接使用”的重要边界。

**与我们的关系**：这些证据要求我们把 \(p\) 及其快变量视为真正的状态；“记忆是激活状态”应写成“记忆是网络状态（含快激活与慢/沉默变量）的延续”。同时，“线索再激活”在神经科学中有强对应，支持我们“上层瓶颈线索重新激活后层区域”的方向；但“上层瓶颈”尚无直接神经证据，最接近的是 CA3 模式补全与线索依赖再激活。

### 2.3 Engram、再激活、再巩固与 testing effect

- **Liu 等（2012）**：光遗传激活恐惧学习时被标记的海马 DG 神经元足以诱发 freezing；学习时被激活的稀疏 ensemble 是 recall 的充分读出路径。
- **Josselyn & Tonegawa（2020）**：engram 包含学习诱导的突触可塑性和内在兴奋性改变；记忆的保存、再激活和表达受调控。
- **Nader 等（2000）**：已巩固的恐惧记忆在提取后会重新变得不稳定，需要蛋白合成才能再巩固；提取本身会触发写入/更新过程。
- **Lee 等（2017）**：再巩固更新有边界条件，不是所有回忆都无条件改写。
- **Roediger & Karpicke（2006）**：提取练习（testing effect）在长延迟上提高保持；回忆可以是正向刷新，而不只是去稳定化。
- **Wilson & McNaughton（1994）**：睡眠中海马 ensemble 重放；支持离线再激活/巩固。
- **Nakazawa 等（2002）**：CA3 NMDA 受体对部分线索的联想回忆是必要的；支持 pattern completion。
- **Hardt 等（2013）、Richards & Frankland（2017）**：遗忘可以是主动/受调控的过程，不只是被动衰减。

**与我们的关系**：支持“回忆=激活路径重现”“回忆会刷新/改写记忆”“两种遗忘来源”；但再巩固（去稳定化）和 testing effect（增强）方向不同，说明“回忆后一定增强”不成立。我们的更新规则必须包含方向性、门控和边界条件，不能简单写成“再次激活就提高 \(p\)”。

### 2.4 多时间尺度、互补学习系统与最近邻工作

- **McClelland 等（1995）、Kumaran 等（2016）**：互补学习系统（CLS）——海马快速学习具体经历，新皮层缓慢交错学习结构化知识；replay 将海马痕迹转移到皮层。它是“快系统+慢系统”的主要竞争框架，也是我们“单一 fused 网络”必须正面比较的对象。
- **Benna & Fusi（2016）、Fusi 等（2005）**：突触内多时间尺度变量；快变量向慢变量转移，容量随突触数线性增长；可解释间隔效应和延迟表达。
- **Frey & Morris（1997）**：突触标记与捕获（synaptic tagging and capture）；先前活动会影响后续事件是否被巩固。
- **Murray 等（2014）**：灵长类皮层存在内在时间尺度层级（感觉区短、前额叶长）。
- **Brunel（2005）**：网络记忆模型综述；自 Hebb 以来，短时记忆（持续活动）与长时记忆（突触效能变化）的二分是主导假设之一。
- **Wakhloo、Clark、Abbott（2026）**：在带持续 Hebbian 可塑性的 recurrent 网络中，神经元与突触动力学的耦合产生持续振荡；记忆没有显式的存储/检索阶段，也不需要预先知道输入。这是“无显式 store/retrieval，记忆=动态活动”的最近强支持；其模型是连续时间 RNN，没有深度沙漏、稀疏路由或短/长程分类。
- **Roth & Merriam（2023）**：人类初级视觉皮层的表征会跨天漂移，而刺激间的相对关系保持；这是“表征漂移导致旧记忆难以访问”的动机之一。

**与我们的关系**：我们的多时间尺度设定与 CLS 不冲突，但需要说明“单网络内多时间尺度”与“双系统”的差异。我们的优势假设是：不需要海马式的外部快存储，而用同一网络的快/慢变量和门控实现；但这是一个待检验的强假设，必须与 CLS/双系统 baseline 对比。

## 3　模型内部记忆：从 Hopfield 到 test-time memory

### 3.1 联想记忆与 Hopfield 家族

- **Hopfield（1982）**：模式存于权重，召回是激活动力学；容量、干扰、伪吸引子。
- **Krotov & Hopfield（2016）**：dense associative memory；容量可超过神经元数，并与前馈网络存在对偶。
- **Ramsauer 等（2021）**：现代 Hopfield；更新规则等价于 softmax attention；容量随维度指数增长；三类不动点（全局平均、亚稳态、单模式）；注意力可以视为联想记忆。
- **Kanerva（1988）**：稀疏分布式记忆（SDM）；高维地址、hard locations、多数表决；容量随维度/位置数增长。
- **Bricken & Pehlevan（2021）**：attention 在特定条件下近似 SDM。

**与我们的关系**：支持“W 存 + A 取”“注意力=联想召回”“记忆=吸引子/区域”。但这些模型大多是固定权重、一次性召回；没有快/慢分层、深度组织、稀疏路径更新或回忆刷新。我们的 \(p/G\) 和深度假设必须与它们区分。

### 3.2 RNN、reservoir 与状态空间模型

- **LSTM（Hochreiter & Schmidhuber，1997）**：门控 cell state 缓解梯度衰减；记忆在激活状态中。
- **Echo state / reservoir（Jaeger，2001；Maass 等，2002）**：固定随机 recurrent 权重，只训练 readout；输入在动态中留下衰减痕迹（fading memory）。这是我们“快衰减激活轨迹”的强先例，但它不学习 recurrent 连接，也没有慢权重记忆。
- **S4（Gu 等，2022）、Mamba（Gu & Dao，2024）、RWKV（Peng 等，2023）**：线性时间状态空间/线性注意力；选择性门控/输入相关遗忘；记忆=固定大小状态。容量受状态维数限制，W 在推理时静态。
- **Clockwork RNN（Koutník 等，2014）**：隐藏单元按不同 clock rate 更新，同一 RNN 内的多时间尺度。它是“时间尺度分区”的先例，但不是按深度组织的快/慢记忆，也没有线索门控。

**与我们的关系**：支持“状态延续”“内容相关门控/衰减”“多时间尺度”这些部件；限制是状态容量固定、没有慢权重巩固、没有上层线索再激活。我们的假设要把这些部件组织成深度化的快慢分工。

### 3.3 Fast weights、DeltaNet 与差异写入

- **Schmidhuber（1992）**：fast-weight memory；慢网络用梯度产生“编程指令”，改写另一个快网络权重。
- **Ba 等（2016）**：显式区分 activities、slow weights、fast weights；快权重通过衰减的 Hebbian 外积写入近期记忆；不需要复制激活模式。
- **Miconi 等（2018）**：可微可塑性；Hebbian 可塑突触 + 可学习可塑性系数；记忆在权重变化中。
- **Schlag 等（2021）：线性 Transformer 是快权重程序员**；线性注意力状态 \(S_t=S_{t-1}+v_tk_t^\top\) 等价于快速外积编程。
- **Irie 等（2021）**：recurrent fast weight programmers；慢/快网络都可递归。
- **DeltaNet（Yang 等，2024）**：用 delta rule \(v_t-S_{t-1}k_t\) 写入预测误差，减少加性写入的干扰；支持并行训练。
- **Gated DeltaNet（Yang 等，2025）**：门控（快速擦除/衰减）与 delta（精准更新）结合，提升检索和长上下文。
- **EWC（Kirkpatrick 等，2017）**：Fisher 信息保护重要权重；长期记忆在慢权重里，缓解灾难性遗忘。

**与我们的关系**：这些工作已经把“激活/差异写入权重”“快权重状态”“门控衰减”做得很成熟。因此，“激活差异驱动写入”不是新思想；我们与之的差异应是：是否把快/慢组织进同一网络的**深度结构**，并由上层瓶颈线索重新激活；以及是否不增加额外的 state matrix/记忆模型。

### 3.4 Test-time memory、额外记忆模块与最近邻工作

- **TTT（Sun 等，2025）**：hidden state 是一个线性模型或 MLP，更新规则是自监督学习的一步；测试时也更新；记忆在 hidden model 的权重里。它引入了一个小模型和优化器状态，不是同一套 \(W\)。
- **Titans（Behrouz 等，2025）**：attention 作短程记忆，独立 neural memory 模块作长程记忆；surprise、momentum、自适应遗忘；测试时学习。它是“短程 attention + 长程模块”的强基线，但仍是两个模块。
- **Nested Learning（Behrouz 等，2025）**：把模型视为嵌套、多级、并行的优化问题；Continuum Memory System 把长/短期记忆推广为多级不同更新频率的系统；是把多时间尺度统一的最强框架之一。
- **uTTT（Cai 等，2026）**：所有层共享一个 fast-weight 记忆，记忆在时间和深度两个维度递归；挑战“记忆所有权绑定于层”的默认假设。它非常接近“跨层共享记忆”，但共享的是快权重，不是“前层公共快激活 + 后层慢偏好”的深度有序安排，也没有上层瓶颈线索。
- **MoRAM（Lu 等，2026）**：权重矩阵视为线性联想记忆，把 LoRA 拆成原子 rank-1 expert；每个原子用 intrinsic key 做 self-activation，去掉显式 router；只训练当前 top-k 原子，旧原子冻结。它已同时覆盖“权重即联想记忆 + 无显式 router + 原子级稀疏 + 只训练被选原子”，是 2026 年最接近的先行工作。
- **Local Pheromone Network（Fu 等，2026，预印本）**：每个突触存权重、短期/长期信息素痕、consolidation 状态；局部网络、稀疏局部学习、共激活约束的 Hebbian 更新、重放；与“多时间尺度痕迹 + 只更新共激活路径”最接近的 2026 预印本，但规模小、局部连接、非深层全局架构。
- **From Context to Plasticity（Kanth，2026，Zenodo 预印本）**：三时间尺度架构（快 transformer KV context、中期 persistent recurrent memory、慢参数适应）；仍是模块化的外部/记忆 OS 思路，且无实验；可作为“三时间尺度”问题的相邻工作，但不能当作已验证结果。
- **记忆增强 Transformer 综述（Omidi 等，2025）**：从神经科学原则到架构的系统回顾，强调动态多时间尺度记忆、选择性注意、巩固；适合作为 taxonomy 入口。

**与我们的关系**：TTT/Titans/uTTT/Nested Learning 说明“多时间尺度记忆”和“测试时记忆”已被广泛研究；MoRAM/LPN 说明“稀疏、局部、只更新被激活路径”也已有先例。我们的差异必须收敛到：**深度有序的快慢分配 + 上层瓶颈线索回激活 + 不新增记忆模块**，并用消融实验证明这些结构因素本身带来收益，而不是仅仅因为增加了参数/状态/计算。

## 4　外部记忆与 Agent 记忆：从 store 到检索管线

### 4.1 早期外部记忆

- **Neural Turing Machines（Graves 等，2014）**：controller + 外部记忆矩阵 + 可微读写头；记忆内容不是 W。
- **DNC（Graves 等，2016）**：动态外部记忆、可学习分配/寻址、temporal links。
- **Memory Networks / MemN2N（Weston 等，2015；Sukhbaatar 等，2015）**：推理模块 + 外部 memory slots / multi-hop attention。
- 它们证明“可微外部状态”可实现记忆，但正是我们想对比的“store 与 model 分离”形态：需要单独矩阵、寻址、读写头，不适合作为现代大规模主 baseline，主要作为概念谱系。

### 4.2 长上下文中的内部激活缓存

- **Transformer-XL（Dai 等，2019）**：段级递归，缓存上一段每层隐藏状态；相对位置编码。
- **Compressive Transformer（Rae 等，2020）**：recent memory + older compressed memory 两级；旧隐藏状态压缩后继续 attention。
- **Recurrent Memory Transformer（Bulatov 等，2022）**：memory tokens 的激活在段间传递；W 不更新，memory 内容是激活；固定 memory 数量。
- **Memorizing Transformers（Wu 等，2022）**：外部 kNN 检索过去内部 (key,value) 表示；不可微、不更新 W；支持测试时新知识。
- **RETRO（Borgeaud 等，2022）**：2T token 外部语料检索，chunked cross-attention；大容量外部非参数记忆。
- **RAG（Lewis 等，2020）**：parametric memory（W）+ non-parametric memory（索引）的明确二分。

**与我们的关系**：Transformer-XL/Compressive/RMT 支持“记忆是前向激活的延续”，但它们是固定窗口/固定 token 的缓存，没有慢权重巩固、没有学习衰减、没有上层线索再激活。Memorizing/RETRO/RAG 把记忆放在外部，适合世界知识/逐字检索，不是“交互记忆”的内部状态。我们的 scope 应限定为交互/经历记忆，不声称替代世界知识语料检索。

### 4.3 Agent memory 系统与 2024–2026 新工作

- **MemGPT（Packer 等，2023）**：OS 式 main context + recall/archival storage，LLM 通过 function call 在层级间 paging；是“store-model 分离”最清晰的代表，也暴露 paging 策略、工具调用、retriever 质量、token/latency 等问题。
- **Generative Agents（Park 等，2023）**：自然语言 memory stream；recency/importance/relevance 打分；reflection 合成高层记忆；recency 以 last retrieved 为基准，是“回忆刷新”的外部启发式雏形。
- **Mem0（Chhikara 等，2025）**：extract → consolidate → retrieve；向量库/图记忆；报告相对 full-context 的延迟和 token 成本优势。
- **A-MEM（Xu 等，2025）**：Zettelkasten 式 note；动态链接和 memory evolution；外部 note 重写是“回忆/写入改写记忆”的外部版。
- **xMemory（Hu 等，2026）**：指出 flat top-k RAG 不适合 agent memory；先解耦可复用事实/更新/区分细节，再聚合层级；LoCoMo/PerLTQA 上同时改善质量与推理 token 效率。
- **HiGram（Yue 等，2026）**：层级图 + path-level localization/rewrite；高层节点与 MemoryUnits；支持动态/静态/条件冲突。
- **MemOS（Li 等，2025）**：系统层统一 plaintext、activation-based、parameter-level 记忆的 representation/scheduling/evolution；MemCube；是最接近“三类记忆统一”的系统，但仍在系统层管理异构外部记忆。
- **MemoryOS（Kang 等，2025）**：short/mid/long-term 层级记忆；外部 OS 式记忆。
- **MemoryBank（Zhong 等，2024）**：Ebbinghaus forgetting curve 做 memory update；说明外部启发式遗忘已存在。
- **Zep（Rasmussen 等，2025）**：temporal knowledge graph memory。
- **HippoRAG（Gutiérrez 等，2024）**：海马索引启发的 LLM + knowledge graph + Personalized PageRank。
- **LongMemEval（Wu 等，2025）**、**LoCoMo（Maharana 等，2024）**：当前 agent memory 的主要评测之一；LongMemEval 覆盖信息提取、多会话推理、时间推理、知识更新、拒答。
- **综述**：Hu 等（2025）把 agent memory 分为 forms/functions/dynamics；Zhang 等（2025）系统总结 LLM agent memory 机制；Tang 等（2026）把 LLM memory 分为 natural language tokens、intermediate representations、parameters 三类，并按 construction/update/query 管理阶段组织。

**与我们的关系**：外部记忆的强项是可编辑、可审计、容量大、可精确检索、可存世界知识；其主要成本是 construction（抽取/摘要/建图/写笔记）、检索错误、token/latency、不可端到端学习、错误持久化。我们的假设不是“外部记忆无用”，而是主张：**对交互历史/个人经历这类记忆，store 边界本身可以被折叠进模型状态**；并且需要把 construction cost 与 inference cost 一起计入比较。我们的实验应在同 backbone、同 token、同延迟、同 memory footprint 下比较，而不是只比 accuracy。

## 5　稀疏路由、条件计算与稀疏更新

### 5.1 MoE 谱系

- **Jacobs 等（1991）**：adaptive mixtures of local experts；1991 原版是 dense soft mixture，不是 top-k 稀疏。
- **Bengio 等（2013）**：conditional computation；稀疏随机单元形成 gaters，可关掉大片计算；讨论硬门控/随机门控的梯度估计。
- **Shazeer 等（2017）**：sparsely-gated MoE；noisy top-k router 从上千 FFN expert 中选择；capacity factor、load-balance/importance 辅助损失。
- **GShard（Lepikhin 等，2021）**：top-2 gating + capacity factor + aux loss + 自动 sharding；>600B 参数。
- **Switch Transformer（Fedus 等，2022）**：top-1 路由；路由简化、负载均衡、容量溢出问题。
- **Expert Choice（Zhou 等，2022）**：expert 选 token，解决负载不均衡；因果生成场景不能直接套用。
- **DeepSeekMoE（Dai 等，2024）**：fine-grained expert segmentation + shared experts；共享专家近似“公用通道”，routed experts 近似“条件通道”。

**与我们的关系**：MoE 的 router 本来就是激活的函数；我们所说的“激活矩阵像 MoT 路由”并不构成 routing 层面的新颖性。可借鉴的是：稀疏度、负载均衡、dead unit、capacity factor、训练稳定性——这些是我们实现稀疏门控时必须回答的工程问题。

### 5.2 MoT、MoD、MoR 与记忆层

- **Mixture-of-Transformers（MoT，Liang 等，2024/2025，TMLR）**：按模态解耦非 embedding 参数（FFN、attention QKVO、LayerNorm），每个模态一个 expert；路由是按模态的规则路由，不是学习 router；attention 仍全局。它不是“全神经元级”路由。
- **Mixture-of-Depths（MoD，Raposo 等，2024）**：每层固定容量 \(k\)，top-k 选择 token 进入该层，其余残差跳过；选择计算量而非参数集。
- **Mixture-of-Recursions（MoR，Bae 等，2025）**：共享层栈递归多次；router 为 token 分配递归深度；参数共享 + 自适应深度。
- **DejaVu（Liu 等，2023）**：contextual sparsity；在线预测每层稀疏支持集，加速 LLM 推理；说明输入相关的激活稀疏是可预测的。
- **Product Keys（Lample 等，2019）、PEER（He，2024）、Memory Layers at Scale（Berges 等，2025）**：大参数记忆表/单神经元 expert；query 激活 top-k；仍是显式/静态的记忆层或专家池，不是跨时间状态延续。
- **MoRAM（Lu 等，2026）**：原子 rank-1 权重 expert；无显式 router 的 self-activation；只训练被选原子；最接近“权重即记忆 + 稀疏原子”。

### 5.3 只更新被激活路径

- **PathNet（Fernando 等，2017）**：嵌入在超网络中的 pathways 决定前向/反向使用的参数子集；通过 tournament 选路径；多任务参数复用、抗遗忘。
- **HAT（Serrà 等，2018）**：任务条件硬掩码；只更新未屏蔽单元；持续学习。
- **RigL（Evci 等，2020）**：训练全程固定稀疏度；按权重幅值剪枝、按梯度幅值 regrow；只更新活跃稀疏子网。
- **MoRAM（2026）**：只训练 top-k 原子，旧原子冻结。
- **Local Pheromone Network（2026）**：按局部误差与共活性在预算内更新一小部分突触。
  
**与我们的关系**：“只更新被激活路径”已有明确先例。我们的差异如果只是“稀疏更新”本身，不够；必须说明我们的更新规则是**跨时刻、由共激活/衰减/再激活驱动的局部塑性**，并与 PathNet 的演化路径、HAT 的任务掩码、RigL 的梯度 regrow、MoRAM 的原子冻结、LPN 的信息素痕迹分别对比。我们的 \(G\) 应被写作条件计算的一种状态化实例，而不是全新的路由原理。

## 6　遗忘、表征漂移与持续学习

- **EWC（Kirkpatrick 等，2017）**：长期记忆在慢权重；Fisher 保护缓解灾难性遗忘。
- **Benna & Fusi（2016）**：多时间尺度突触；快变量向慢变量转移。
- **MemoryBank（Zhong 等，2024）**：Ebbinghaus forgetting curve；外部记忆强度衰减。
- **Generative Agents（Park 等，2023）**：recency 以 last retrieved 为基准；检索后刷新。
- **Hardt 等（2013）、Richards & Frankland（2017）**：主动/受调控的遗忘；衰减、干扰、提取失败是不同机制。
- **Roth & Merriam（2023）**：表征跨天漂移，但相对关系保持；支持“表征漂移导致旧记忆难访问”的动机，也提示必须区分“坐标变化”与“信息消失”。

**与我们的关系**：遗忘/衰减/刷新都不是我们独有。我们的候选差异是：遗忘分为“激活达不到门控阈值”和“结构本身改变”两类；长程慢变量可以仍然存在但当前不可访问；回忆会刷新 \(p\)/路径，但必须与“回忆不等于新证据”的规则对齐（参见 Mem-soul 实践分支与 mem-info 的 evidence gating）。这些需要在实验中通过“慢状态仍在但门控关闭”的干预与“结构消失”的对照来区分。

## 7　创新点定位

### 7.1 可主张的差异（按强度排序）

**强（若实验支持）**：把快/慢记忆按**深度**组织进同一网络的同一套计算基座：前层快/公用激活，后层慢/偏好/权重，长程回忆由上层瓶颈线索回激活；不新增独立记忆模块或外部 store。

**中**：短/长程的操作定义（衰减率、深度、公用度/门控）与对应的路径消融实验；把“记忆=激活路径”落成一个可直接检验的机制命题，而不只是本体口号。

**弱**：多时间尺度、稀疏激活、无外部记忆、只更新活跃路径、回忆刷新——这些都有先例，只能作为背景或工程部件。

### 7.2 与最接近工作的逐项差异

| 工作 | 记忆载体 | 更新/检索 | 与本假设的关键差异 |
|---|---|---|---|
| Hopfield / modern Hopfield | W 存模式；A 做召回 | 固定 W；一步/迭代召回 | 无快慢分层、无深度组织、无上层线索、无稀疏路径更新 |
| Ba 等（2016） | slow + fast weights | 激活生成快权重 | 快权重是独立矩阵；无深度有序；无 top-down cue |
| DeltaNet / Gated DeltaNet | 每层快权重状态 | delta/门控写入 | 每层私有、固定容量；无深度快慢组织、无上层线索 |
| TTT | hidden model 的权重 | 自监督梯度 | 增加小模型/优化器状态；不是同一套 W；无深度组织 |
| Titans | attention + neural memory | surprise/momentum/forgetting | 两个模块；无深度组织；无 top-down cue |
| uTTT | 跨层共享 fast-weight 记忆 | 时间+深度递归 | 共享快权重；不是“前层快/公用 + 后层慢/线索门控” |
| Nested Learning | 多级嵌套优化/记忆 | 多更新频率 | 多时间尺度，但不是深度空间组织 + 线索回激活 |
| MoRAM | rank-1 权重原子 | self-activation；top-k；只训练被选原子 | 原子是额外 adapter/记忆模块；不是跨时刻激活状态与深度快慢 |
| Local Pheromone Network | 局部突触权重+信息素痕 | 局部 Hebbian/consolidation | 小规模局部网络；非深层全局架构；无上层瓶颈 |
| CLS / 双系统 | 海马快 + 皮层慢 | 快速学习 + replay | 双系统；我们是单网络多时间尺度，需要证明可达到类似稳定性 |
| Transformer-XL / RMT | 激活缓存/memory tokens | 段级递归 | 固定窗口/容量；无慢权重巩固、无学习衰减、无上层线索 |
| MemGPT/Mem0/A-MEM/xMemory/HiGram/MemOS | 外部 store/图/OS | 检索/paging/rewrite | store 与模型分离；construction/retrieval 成本；不可端到端 |
| MoE/MoT/MoD/MoR | 参数/计算路由 | 学习/规则路由 | 关注计算效率；无跨时刻记忆状态；MoT 是按模态规则路由 |
| PathNet/HAT/RigL | 稀疏参数子集 | 路径/掩码/梯度 | 只更新活跃参数的先例；无状态化记忆/衰减/线索再激活 |

### 7.3 一句话贡献句（候选）

> We study whether fast and slow memory can be organized across network depth as one activation-state system—early shared fast activations, late slow preferences, and top-down bottleneck cues that reactivate long-term paths—without adding a dedicated memory module or external store.

中文：我们研究能否把快/慢记忆按网络深度组织成同一个激活状态系统：前层公用快激活、后层慢偏好、上层瓶颈线索回激活长程路径，而不增加专门的记忆模块或外部 store。

### 7.4 可证伪预测

1. 在无外部 store 的网络中，经历后的部分线索可以重新激活该经历对应的激活路径并恢复信息；路径消融会破坏恢复。
2. 一次更新中，未被激活门选中的参数保持不变，或只在声明的时间尺度上被动变化。
3. 前层快/公用、后层慢/条件化的分配，应比“所有层同一时间常数”或“并列快慢模块”在延迟召回/干扰/容量上更好。
4. 去掉上层瓶颈线索（或打乱瓶颈-后层映射）会选择性损害长程回忆，而不等程度地损害短程/即时感知。
5. 回忆触发的刷新应受证据/预测误差门控；无门控的“回忆即增强”会出现回音室或过度泛化。
6. 与 TTT/Titans/uTTT/MoRAM 等“增加记忆模块/状态”的模型相比，我们的优势应体现在等参数/等状态/等计算下的深度组织收益，而不是参数规模本身。

## 8　实验对比矩阵

### 8.1 第一阶段只检验核心命题

**核心命题 H5**：在同一计算网络中，不借助外部记忆库，一次经历所携带的信息可以作为被激活的路径留在网络里；之后一个部分线索能重新激活该路径并恢复该信息，而且更新只发生在被激活的支持集上。

最小实验要求：
1. 部分线索复现；
2. 路径消融（清零/随机化路径上的门控或权重）后复现下降；
3. 路径外扰动不破坏复现；
4. 支持集外参数不变（或只在声明时间尺度变化）；
5. 与无记忆、普通外部记忆/检索基线对比。

### 8.2 后续扩展矩阵（论文阶段）

| 对比家族 | 代表工作 | 检验什么 | 我们的对照/消融 | 关键指标 |
|---|---|---|---|---|
| 无记忆/直接微调 | no-memory, dense fine-tune, LoRA | 记忆是否来自参数更新本身 | 冻结 W、仅更新 p、仅更新 W、p+W | 延迟召回、遗忘、参数改变量 |
| 内部激活记忆 | LSTM, reservoir, SSM, Mamba, Transformer-XL, RMT | 快状态是否足够 | 去掉慢 p/W；均匀 vs 分层时间常数 | retention curve、容量、干扰 |
| 联想记忆 | Hopfield, modern Hopfield, SDM | 吸引子/模式补全 | 部分线索、噪声、相关模式 | recall accuracy、容量/干扰曲线 |
| 快权重/Delta 写入 | fast weights, DeltaNet, Gated DeltaNet | 差异写入是否足够 | delta vs 共激活/衰减规则 | MQAR、长上下文检索、state size |
| 额外记忆模块 | TTT, Titans, uTTT, Nested Learning | 增加模块是否必要 | 等参数/等状态/等计算对照 | ppl/accuracy vs cost、memory footprint |
| 稀疏路由/更新 | MoE, MoT, PEER, MoD, MoR, MoRAM, PathNet, HAT, RigL | 稀疏激活/只更新活跃路径是否有额外收益 | 稀疏度、dead unit、负载均衡、路径选择规则 | active fraction、利用率、召回、稳定性 |
| 外部记忆 | MemGPT, Mem0, A-MEM, xMemory, HiGram, MemOS | store 边界是否有代价 | 同 backbone/token/latency/memory budget | quality、construction cost、p95 latency、失败类型 |
| 遗忘/持续学习 | EWC, MemoryBank, Generative Agents | 衰减/巩固是否解释 | 两类遗忘来源的干预 | BWT、retention、选择性遗忘、更新成功率 |

### 8.3 任务与指标

- **核心合成任务**：延迟联想回忆、部分线索补全、容量/干扰、序列路径回忆。
- **长上下文/检索**：MQAR、Zoology 类 associative recall、needle/passkey、RULER（后续再决定）。
- **持续学习/遗忘**：顺序任务、领域序列、干扰/冲突记忆；BWT/遗忘率/保留率。
- **Agent memory**：LoCoMo、LongMemEval；同时报告 construction tokens、inference tokens、p95 latency、memory footprint。
- **机制指标**：path ablate 效应、active support 比例、激活相关性/瓶颈宽度、慢变量时间常数、更新局部性、门控开关率。
- **公平性**：等参数、等状态、等计算、同 backbone、同 judge、同随机种子；预注册 dev/test 分离。

## 9　风险与未决问题

1. **“激活状态”是否包括 slow/silent variables**：必须；否则被 activity-silent 证据反驳。需要明确 \(a\)、\(p\)、\(G\)、\(W\) 的边界。
2. **深度位置 vs 序列位置**：我们的“前/后”暂按网络深度理解；若原意是序列时间位置，需要改写。
3. **可辨识性**：\(p\)、\(G\)、\(W\) 对行为的影响如何分离？需要消融和参数恢复实验。
4. **容量与干扰**：稀疏门控/深度分配能否真正提升可用容量，而不是只增加组合数？需要容量曲线。
5. **训练信号**：硬门控/top-k/路径选择如何训练？Bengio 等（2013）的梯度估计、负载均衡、dead unit 问题必须处理。
6. **回忆刷新与自我强化**：回忆写入 \(p\) 可能形成回音室；必须有证据/预测误差门控，并区分“可用性”与“置信度”。
7. **外部记忆的优势**：provenance、精确检索、可编辑性、世界知识容量；我们的 scope 应限定为交互/经历记忆，并明确 hybrid 的可能性。
8. **与最近工作的差异**：MoRAM、uTTT、Nested Learning、LPN、Wakhloo 等已经覆盖了很多部件；必须在论文中逐项对比，并用实验证明深度组织/线索门控的增量。
9. **评审风险**：任何“首次把记忆放进模型/首次无外部记忆”的表述都会被直接反驳；不要这样写。

## 10　检索与核验说明

- **日期**：2026-12-24。
- **来源**：arXiv API、OpenAlex、Crossref、Europe PMC、NeurIPS/ICML/ICLR/ACL 官方页面、OpenReview、Google/web search。
- **不是系统综述**：本文没有做 PRISMA 式筛选、双人复核或完整数据库遍历；它是有针对性的 scoping review，用于定位和选择 baseline。正式论文前需要对关键主张做一次引文追踪和数据库补搜。
- **预印本/会议状态**：TTT、Titans、Nested Learning、uTTT、MoRAM、LPN、Kanth 等未全部确认最终发表状态；xMemory、HiGram、MemOS、Zep、HippoRAG、MemGPT 等部分为 arXiv/预印本。写作前需复查正式版本、卷期和 DOI。
- **核验**：关键 DOI/arXiv 已通过官方页面或 API 核对标题、作者、年份；正式论文写作前仍需逐条核对原文和被引用论断。

## 11　参考文献

### 11.1 神经科学与认知科学

- Fuster, J. M., & Alexander, G. E. (1971). Neuron activity related to short-term memory. *Science*, 173(3997), 652–654. https://doi.org/10.1126/science.173.3997.652
- Hopfield, J. J. (1982). Neural networks and physical systems with emergent collective computational abilities. *PNAS*, 79(8), 2554–2558. https://doi.org/10.1073/pnas.79.8.2554
- Amit, D. J., & Brunel, N. (1997). Model of global spontaneous activity and local structured activity during delay periods in the cerebral cortex. *Cerebral Cortex*, 7(3), 237–252. https://doi.org/10.1093/cercor/7.3.237
- Compte, A., Brunel, N., Goldman-Rakic, P. S., & Wang, X.-J. (2000). Synaptic mechanisms and network dynamics underlying spatial working memory in a cortical network model. *Cerebral Cortex*, 10(9), 910–923. https://doi.org/10.1093/cercor/10.9.910
- Wang, X.-J. (2001). Synaptic reverberation underlying mnemonic persistent activity. *Trends in Neurosciences*, 24(8), 455–463. https://doi.org/10.1016/S0166-2236(00)01868-3
- Mongillo, G., Barak, O., & Tsodyks, M. (2008). Synaptic theory of working memory. *Science*, 319(5869), 1543–1546. https://doi.org/10.1126/science.1150769
- Stokes, M. G. (2015). 'Activity-silent' working memory in prefrontal cortex: a dynamic coding framework. *Trends in Cognitive Sciences*, 19(7), 394–405. https://doi.org/10.1016/j.tics.2015.05.004
- Miller, E. K., Lundqvist, M., & Bastos, A. M. (2018). Working Memory 2.0. *Neuron*, 100(2), 463–475. https://doi.org/10.1016/j.neuron.2018.09.023
- Bouchacourt, F., & Buschman, T. J. (2019). A flexible model of working memory. *Neuron*, 103(1), 147–160.e8. https://doi.org/10.1016/j.neuron.2019.04.020
- Rose, N. S., LaRocque, J. J., Riggall, A. C., Gosseries, O., Starrett, M. J., Meyering, E. E., & Postle, B. R. (2016). Reactivation of latent working memories with transcranial magnetic stimulation. *Science*, 354(6316), 1136–1139. https://doi.org/10.1126/science.aah7011
- Wolff, M. J., Jochim, J., Akyürek, E. G., & Stokes, M. G. (2017). Dynamic hidden states underlying working-memory-guided behavior. *Nature Neuroscience*, 20(6), 864–871. https://doi.org/10.1038/nn.4546
- Barbosa, J., Stein, H., Martinez, R. L., Galan-Gadea, A., Li, S., Dalmau, J., et al. (2020). Interplay between persistent activity and activity-silent dynamics in the prefrontal cortex underlies serial biases in working memory. *Nature Neuroscience*, 23(8), 1016–1024. https://doi.org/10.1038/s41593-020-0644-4
- Trübutschek, D., Marti, S., Ueberschär, H., & Dehaene, S. (2019). Probing the limits of activity-silent non-conscious working memory. *PNAS*, 116(28), 14358–14367. https://doi.org/10.1073/pnas.1820730116
- Josselyn, S. A., & Tonegawa, S. (2020). Memory engrams: Recalling the past and imagining the future. *Science*, 367(6473), eaaw4325. https://doi.org/10.1126/science.aaw4325
- Liu, X., Ramirez, S., Pang, P. T., Puryear, C. B., Govindarajan, A., Deisseroth, K., & Tonegawa, S. (2012). Optogenetic stimulation of a hippocampal engram activates fear memory recall. *Nature*, 484(7394), 381–385. https://doi.org/10.1038/nature11028
- Nader, K., Schafe, G. E., & LeDoux, J. E. (2000). Fear memories require protein synthesis in the amygdala for reconsolidation after retrieval. *Nature*, 406(6797), 722–726. https://doi.org/10.1038/35021052
- Lee, J. L. C., Nader, K., & Schiller, D. (2017). An update on memory reconsolidation updating. *Trends in Cognitive Sciences*, 21(7), 531–545. https://doi.org/10.1016/j.tics.2017.04.006
- Roediger, H. L., & Karpicke, J. D. (2006). Test-enhanced learning: Taking memory tests improves long-term retention. *Psychological Science*, 17(3), 249–255. https://doi.org/10.1111/j.1467-9280.2006.01693.x
- Hardt, O., Nader, K., & Nadel, L. (2013). Decay happens: the role of active forgetting in memory. *Trends in Cognitive Sciences*, 17(3), 111–120. https://doi.org/10.1016/j.tics.2013.01.001
- Richards, B. A., & Frankland, P. W. (2017). The persistence and transience of memory. *Neuron*, 94(6), 1071–1084. https://doi.org/10.1016/j.neuron.2017.04.037
- McClelland, J. L., McNaughton, B. L., & O'Reilly, R. C. (1995). Why there are complementary learning systems in the hippocampus and neocortex. *Psychological Review*, 102(3), 419–457. https://doi.org/10.1037/0033-295X.102.3.419
- Kumaran, D., Hassabis, D., & McClelland, J. L. (2016). What learning systems do intelligent agents need? Complementary learning systems theory updated. *Trends in Cognitive Sciences*, 20(7), 512–534. https://doi.org/10.1016/j.tics.2016.05.004
- Benna, M. K., & Fusi, S. (2016). Computational principles of synaptic memory consolidation. *Nature Neuroscience*, 19(12), 1697–1706. https://doi.org/10.1038/nn.4401
- Fusi, S., Drew, P. J., & Abbott, L. F. (2005). Cascade models of synaptically stored memories. *Neuron*, 45(4), 599–611. https://doi.org/10.1016/j.neuron.2005.02.001
- Frey, U., & Morris, R. G. M. (1997). Synaptic tagging and long-term potentiation. *Nature*, 385(6616), 533–536. https://doi.org/10.1038/385533a0
- Murray, J. D., Bernacchia, A., Freedman, D. J., Romo, R., Wallis, J. D., Cai, X., et al. (2014). A hierarchy of intrinsic timescales across primate cortex. *Nature Neuroscience*, 17(12), 1661–1663. https://doi.org/10.1038/nn.3862
- Wilson, M. A., & McNaughton, B. L. (1994). Reactivation of hippocampal ensemble memories during sleep. *Science*, 265(5172), 676–679. https://doi.org/10.1126/science.8036517
- Nakazawa, K., Quirk, M. C., Chitwood, R. A., Watanabe, M., Yeckel, M. F., Sun, L. D., et al. (2002). Requirement for hippocampal CA3 NMDA receptors in associative memory recall. *Science*, 297(5579), 211–218. https://doi.org/10.1126/science.1071795
- Brunel, N. (2005). Course 10: Network models of memory. In *Methods and Models in Neurophysics* (Les Houches). https://doi.org/10.1016/S0924-8099(05)80016-2
- Wakhloo, A. J., Clark, D. G., & Abbott, L. F. (2026). Associative synaptic plasticity creates dynamic persistent activity. *PNAS*, 123(40), e2526156123. https://doi.org/10.1073/pnas.2526156123
- Roth, Z. N., & Merriam, E. P. (2023). Representations in human primary visual cortex drift over time. *Nature Communications*. https://doi.org/10.1038/s41467-023-40144-w

### 11.2 模型内部记忆与机器学习

- Krotov, D., & Hopfield, J. J. (2016). Dense associative memory for pattern recognition. *NeurIPS 2016*. https://arxiv.org/abs/1606.01164
- Ramsauer, H., Schäfl, B., Lehner, J., Seidl, P., Widrich, M., Adler, T., et al. (2021). Hopfield networks is all you need. *ICLR 2021*. https://arxiv.org/abs/2008.02217
- Kanerva, P. (1988). *Sparse Distributed Memory*. MIT Press. https://mitpress.mit.edu/9780262111324/sparse-distributed-memory/
- Bricken, T., & Pehlevan, C. (2021). Attention approximates sparse distributed memory. *NeurIPS 2021*. https://arxiv.org/abs/2111.05498
- Schmidhuber, J. (1992). Learning to control fast-weight memories: An alternative to dynamic recurrent networks. *Neural Computation*, 4(1), 131–139. https://doi.org/10.1162/neco.1992.4.1.131
- Ba, J., Hinton, G. E., Mnih, V., Leibo, J. Z., & Ionescu, C. (2016). Using fast weights to attend to the recent past. *NeurIPS 2016*. https://arxiv.org/abs/1610.06258
- Miconi, T., Clune, J., & Stanley, K. O. (2018). Differentiable plasticity: training plastic neural networks with backpropagation. *ICML 2018*. https://arxiv.org/abs/1804.02464
- Schlag, I., Irie, K., & Schmidhuber, J. (2021). Linear transformers are secretly fast weight programmers. *ICML 2021*. https://arxiv.org/abs/2102.11174
- Irie, K., Schlag, I., Csordás, R., & Schmidhuber, J. (2021). Going beyond linear transformers with recurrent fast weight programmers. *NeurIPS 2021*. https://arxiv.org/abs/2106.06295
- Yang, S., Wang, B., Zhang, Y., Shen, Y., & Kim, Y. (2024). Parallelizing linear transformers with the delta rule over sequence length. *NeurIPS 2024*. https://arxiv.org/abs/2406.06484
- Yang, S., Kautz, J., & Hatamizadeh, A. (2025). Gated delta networks: Improving Mamba2 with delta rule. *ICLR 2025*. https://arxiv.org/abs/2412.06464
- Sun, Y., Li, X., Dalal, K., Xu, J., Vikram, A., Zhang, G., et al. (2025). Learning to (learn at test time): RNNs with expressive hidden states. *ICML 2025*. https://arxiv.org/abs/2407.04620
- Behrouz, A., Zhong, P., & Mirrokni, V. (2025). Titans: Learning to memorize at test time. *NeurIPS 2025*. https://arxiv.org/abs/2501.00663
- Behrouz, A., Razaviyayn, M., Zhong, P., & Mirrokni, V. (2025). Nested learning: The illusion of deep learning architectures. *NeurIPS 2025*. https://arxiv.org/abs/2512.24695
- Cai, Z., Hu, Q., Ma, Z., Tan, H., & Hu, J. (2026). Universal test-time training. https://arxiv.org/abs/2610.05484
- Hochreiter, S., & Schmidhuber, J. (1997). Long short-term memory. *Neural Computation*, 9(8), 1735–1780. https://doi.org/10.1162/neco.1997.9.8.1735
- Jaeger, H. (2001). The "echo state" approach to analysing and training recurrent neural networks. *GMD Report 148*. https://www.ai.rug.nl/minds/uploads/EchoStatesTechRep.pdf
- Maass, W., Natschläger, T., & Markram, H. (2002). Real-time computing without stable states. *Neural Computation*, 14(11), 2531–2560. https://doi.org/10.1162/089976602760407955
- Gu, A., Goel, K., & Ré, C. (2022). Efficiently modeling long sequences with structured state spaces. *ICLR 2022*. https://arxiv.org/abs/2111.00396
- Gu, A., & Dao, T. (2024). Mamba: Linear-time sequence modeling with selective state spaces. *COLM 2024*. https://arxiv.org/abs/2312.00752
- Peng, B., et al. (2023). RWKV: Reinventing RNNs for the transformer era. *Findings of EMNLP 2023*. https://arxiv.org/abs/2305.13048
- Koutník, J., Greff, K., Gomez, F., & Schmidhuber, J. (2014). A clockwork RNN. *ICML 2014*. https://arxiv.org/abs/1402.3511
- Lample, G., Sablayrolles, A., Ranzato, M., Denoyer, L., & Jégou, H. (2019). Large memory layers with product keys. *NeurIPS 2019*. https://arxiv.org/abs/1907.05242
- Berges, V.-P., Oğuz, B., Haziza, D., Yih, W., Zettlemoyer, L., & Ghosh, G. (2025). Memory layers at scale. *ICML 2025*. https://arxiv.org/abs/2412.09764
- Geva, M., Schuster, R., Berant, J., & Levy, O. (2021). Transformer feed-forward layers are key-value memories. *EMNLP 2021*. https://arxiv.org/abs/2012.14913
- Kirkpatrick, J., Pascanu, R., Rabinowitz, N., Veness, J., Desjardins, G., Rusu, A. A., et al. (2017). Overcoming catastrophic forgetting in neural networks. *PNAS*, 114(13), 3521–3526. https://doi.org/10.1073/pnas.1611835114
- Omidi, P., Huang, X., Laborieux, A., Nikpour, B., Shi, T., & Eshaghi, A. (2025). Memory-augmented transformers: A systematic review from neuroscience principles to enhanced model architectures. https://arxiv.org/abs/2508.10824
- Lu, H., Zhao, C., Xue, M., Yao, L., Moore, K., & Gong, D. (2026). Little by little: Continual learning via incremental mixture of rank-1 associative memory experts. *ICML 2026*. https://arxiv.org/abs/2506.21035
- Fu, X., Chen, X., & Li, Z. (2026). Local pheromone network: Sparse local learning with multi-scale synaptic trails, consolidation, and replay. https://arxiv.org/abs/2606.30669
- Kanth, C. P. (2026). From context to plasticity: A three-timescale architecture for persistent memory and recursive online learning. Zenodo. https://doi.org/10.5281/zenodo.22842041

### 11.3 外部记忆、Agent 记忆与基准

- Graves, A., Wayne, G., & Danihelka, I. (2014). Neural Turing machines. https://arxiv.org/abs/1410.5401
- Graves, A., Wayne, G., Reynolds, M., et al. (2016). Hybrid computing using a neural network with dynamic external memory. *Nature*, 538(7626), 471–476. https://doi.org/10.1038/nature20101
- Weston, J., Chopra, S., & Bordes, A. (2015). Memory networks. *ICLR 2015*. https://arxiv.org/abs/1410.3916
- Sukhbaatar, S., Szlam, A., Weston, J., & Fergus, R. (2015). End-to-end memory networks. *NeurIPS 2015*. https://arxiv.org/abs/1503.08895
- Dai, Z., Yang, Z., Yang, Y., Carbonell, J., Le, Q. V., & Salakhutdinov, R. (2019). Transformer-XL: Attentive language models beyond a fixed-length context. *ACL 2019*. https://doi.org/10.18653/v1/P19-1285
- Rae, J. W., Potapenko, A., Jayakumar, S. M., Hillier, C., & Lillicrap, T. P. (2020). Compressive transformers for long-range sequence modelling. *ICLR 2020*. https://arxiv.org/abs/1911.05507
- Bulatov, A., Kuratov, Y., & Burtsev, M. S. (2022). Recurrent memory transformer. *NeurIPS 2022*. https://arxiv.org/abs/2207.06881
- Wu, Y., Rabe, M. N., Hutchins, D., & Szegedy, C. (2022). Memorizing transformers. *ICLR 2022*. https://arxiv.org/abs/2203.08913
- Borgeaud, S., Mensch, A., Hoffmann, J., et al. (2022). Improving language models by retrieving from trillions of tokens. *ICML 2022*. https://arxiv.org/abs/2112.04426
- Lewis, P., Perez, E., Piktus, A., Petroni, F., Karpukhin, V., Goyal, N., et al. (2020). Retrieval-augmented generation for knowledge-intensive NLP tasks. *NeurIPS 2020*. https://arxiv.org/abs/2005.11401
- Packer, C., Wooders, S., Lin, K., Fang, V., Patil, S. G., Stoica, I., & Gonzalez, J. E. (2023). MemGPT: Towards LLMs as operating systems. https://arxiv.org/abs/2310.08560
- Park, J. S., O'Brien, J. C., Cai, C. J., Morris, M. R., Liang, P., & Bernstein, M. S. (2023). Generative agents: Interactive simulacra of human behavior. *UIST 2023*. https://doi.org/10.1145/3586183.3606763
- Chhikara, P., Khant, D., Aryan, S., Singh, T., & Yadav, D. (2025). Mem0: Building production-ready AI agents with scalable long-term memory. https://arxiv.org/abs/2504.19413
- Xu, W., Liang, Z., Mei, K., Gao, H., Tan, J., & Zhang, Y. (2025). A-MEM: Agentic memory for LLM agents. *NeurIPS 2025*. https://arxiv.org/abs/2502.12110
- Hu, Z., Zhu, Q., Zhao, R., Liang, D., Yan, H., He, Y., & Gui, L. (2026). Beyond RAG for agent memory: Retrieval by decoupling and aggregation (xMemory). *NeurIPS 2026*. https://arxiv.org/abs/2602.02007
- Yue, X., Wang, B., Zhang, X., Zheng, S., & Zhang, Z. (2026). Hierarchical graph memory for LLM agents with path-level localization and rewrite (HiGram). https://arxiv.org/abs/2608.05095
- Li, Z., Xi, C., Li, C., Chen, D., Chen, B., Song, S., et al. (2025). MemOS: A memory OS for AI system. https://arxiv.org/abs/2507.03724
- Kang, J., Ji, M., Zhao, Z., & Bai, T. (2025). Memory OS of AI agent. *EMNLP 2025*. https://doi.org/10.18653/v1/2025.emnlp-main.1318
- Zhong, W., Guo, L., Gao, Q., Ye, H., & Wang, Y. (2024). MemoryBank: Enhancing large language models with long-term memory. *AAAI 2024*. https://doi.org/10.1609/aaai.v38i17.29946
- Rasmussen, P., Paliychuk, P., Beauvais, T., Ryan, J., & Chalef, D. (2025). Zep: A temporal knowledge graph architecture for agent memory. https://arxiv.org/abs/2501.13956
- Gutiérrez, B. J., Shu, Y., Gu, Y., Yasunaga, M., & Su, Y. (2024). HippoRAG: Neurobiologically inspired long-term memory for large language models. *NeurIPS 2024*. https://arxiv.org/abs/2405.14831
- Wu, D., Wang, H., Yu, W., Zhang, Y., Chang, K.-W., & Yu, D. (2025). LongMemEval: Benchmarking chat assistants on long-term interactive memory. *ICLR 2025*. https://arxiv.org/abs/2410.10813
- Maharana, A., Lee, D.-H., Tulyakov, S., Bansal, M., Barbieri, F., & Fang, Y. (2024). Evaluating very long-term conversational memory of LLM agents. *ACL 2024*. https://arxiv.org/abs/2402.17753
- Hu, Y., Liu, S., Yue, Y., Zhang, G., et al. (2025). Memory in the age of AI agents. https://arxiv.org/abs/2512.13564
- Tang, Z., He, X., Zhao, T., et al. (2026). LLM agent memory: A survey from a unified representation–management perspective. *AACL-IJCNLP 2026*, 3750–3785. https://aclanthology.org/2026.aacl-long.169/
- Zhang, Z., Dai, Q., Bo, X., Ma, C., Li, R., & Chen, X. (2025). A survey on the memory mechanism of large language model-based agents. *ACM Transactions on Information Systems*. https://doi.org/10.1145/3748302

### 11.4 稀疏路由、条件计算与稀疏更新

- Jacobs, R. A., Jordan, M. I., Nowlan, S. J., & Hinton, G. E. (1991). Adaptive mixtures of local experts. *Neural Computation*, 3(1), 79–87. https://doi.org/10.1162/neco.1991.3.1.79
- Bengio, Y., Léonard, N., & Courville, A. (2013). Estimating or propagating gradients through stochastic neurons for conditional computation. https://arxiv.org/abs/1308.3432
- Shazeer, N., Mirhoseini, A., Maziarz, K., Davis, A., Le, Q., Hinton, G., & Dean, J. (2017). Outrageously large neural networks: The sparsely-gated mixture-of-experts layer. *ICLR 2017*. https://arxiv.org/abs/1701.06538
- Lepikhin, D., Lee, H., Xu, Y., Chen, D., Firat, O., Huang, Y., et al. (2021). GShard: Scaling giant models with conditional computation and automatic sharding. *ICLR 2021*. https://arxiv.org/abs/2006.16668
- Fedus, W., Zoph, B., & Shazeer, N. (2022). Switch transformers: Scaling to trillion parameter models with simple and efficient sparsity. *JMLR*, 23(120), 1–39. https://arxiv.org/abs/2101.03961
- Zhou, Y., Lei, T., Liu, H., Du, N., Huang, Y., Zhao, V., et al. (2022). Mixture-of-experts with expert choice routing. *NeurIPS 2022*. https://arxiv.org/abs/2202.09368
- Dai, D., Deng, C., Zhao, C., Xu, R. X., Gao, H., Chen, D., et al. (2024). DeepSeekMoE: Towards ultimate expert specialization in mixture-of-experts language models. *ACL 2024*. https://doi.org/10.18653/v1/2024.acl-long.70
- He, X. O. (2024). Mixture of a million experts (PEER). https://arxiv.org/abs/2407.04153
- Raposo, D., Ritter, S., Richards, B., Lillicrap, T., Humphreys, P. C., & Santoro, A. (2024). Mixture-of-depths: Dynamically allocating compute in transformer-based language models. https://arxiv.org/abs/2404.02258
- Liang, W., Yu, L., Luo, L., Iyer, S., Dong, N., Zhou, C., et al. (2024/2025). Mixture-of-Transformers: A sparse and scalable architecture for multi-modal foundation models. *TMLR 2025*. https://arxiv.org/abs/2411.04996
- Bae, S., Kim, Y., Bayat, R., Kim, S., Ha, J., Schuster, T., et al. (2025). Mixture-of-recursions: Learning dynamic recursive depths for adaptive token-level computation. *NeurIPS 2025*. https://arxiv.org/abs/2507.10524
- Liu, Z., Wang, J., Dao, T., Zhou, T., Yuan, B., Song, Z., et al. (2023). Deja Vu: Contextual sparsity for efficient LLMs at inference time. *ICML 2023*. https://arxiv.org/abs/2310.17157
- Evci, U., Gale, T., Menick, J., Castro, P. S., & Elsen, E. (2020). Rigging the lottery: Making all tickets winners. *ICML 2020*. https://arxiv.org/abs/1911.11134
- Fernando, C., Banarse, D., Blundell, C., Zwols, Y., Ha, D., Rusu, A. A., et al. (2017). PathNet: Evolution channels gradient descent in super neural networks. https://arxiv.org/abs/1701.08734
- Serrà, J., Surís, D., Miron, M., & Karatzoglou, A. (2018). Overcoming catastrophic forgetting with hard attention to the task. *ICML 2018*. https://arxiv.org/abs/1801.01423

---

**写作注意**：本稿中的“第一/首次/未见”都应理解为“在本次定向检索范围内未找到直接对应”，不是全领域断言。正式论文前必须做一次系统检索和引文追踪，并逐条核对原文中的主张、实验条件与边界。
