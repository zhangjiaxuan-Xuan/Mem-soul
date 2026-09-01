# 自塑形、自描述的记忆图  
## 从“彗星感知”到查询自适应检索的统一理论与数学推导

> **工作名称（暂定）**  
> 中文：**查询自适应的自描述记忆图**  
> 英文：**Query-Adaptive Self-Descriptive Memory Graph，QASDMG**  
> 动力学子模块：**自塑形记忆图上的彗星联想动力学**  
> 英文：**Comet Associative Dynamics on a Self-Plastic Memory Graph**
>
> **文档性质**：理论构型与数学草案，版本 v0.1，2026-09-01。  
> 本文试图把一组连续形成的记忆哲学直觉，压缩成可实现、可分析、可反驳的数学对象。本文不把“相邻思想的组合”直接等同于已经确认的学术新颖性；真正的新颖性仍需在完成更系统的文献检索、形式证明和实验比较后判断。

---

## 摘要

传统数据检索通常把“数据内容”和“搜索索引”分开：数据负责被读取，关键词、标签、ID、向量或图路由节点负责找到数据。传统记忆模型也常把记忆视为一个相对静态的容器，检索被表述为对固定表示空间的相似度计算，或者在固定图上的局部扩散。

本文提出另一种统一视角：

1. **记忆不是静态仓库，而是会被读取过程持续改写的关系空间。**
2. **回忆不是从地址中取出对象，而是在记忆结构上生成一条受历史、目标与上下文共同调制的访问路径。**
3. **反复发生的多步联想会在图中生成新的非局部捷径。**  
   原本的
   $$
   a\rightarrow b\rightarrow c\rightarrow d\rightarrow e
   $$
   会在外界持续需要 $e$、且 $a$ 是高频稳定入口时，逐渐生成
   $$
   a\rightarrow e.
   $$
   新路径通过路径竞争吸收访问概率，使原长路径退出默认检索，但原始知识关系可继续保留以支持解释、纠错与反事实推理。
4. **搜索标签不必是信息贫乏的符号。**  
   一个层级代表节点可以同时是压缩记忆、搜索入口、局部回答、路由依据和关联枢纽。
5. **共有信息与独特信息应被分区储存，但“共有”不是纯统计重合，而是相对于未来查询分布具有预测价值的共同结构。**
6. **查询本身可以临时成为记忆图中的节点。**  
   每一次搜索都会生成路径，而路径又成为新的经验，继续塑造图。

在此基础上，本文建立一个多关系动态图，区分：

- 原始知识关系；
- 共有—独特的层级索引；
- 动态联想关系；
- 检索轨迹诱导的捷径；
- 来源与解释关系。

随后给出：

- 内容型代表节点的信息瓶颈定义；
- 彗星感知的非马尔可夫状态方程；
- 基于自由能的随机化路径选择；
- 需求门控的捷径出生规则；
- 原路径衰减与剪枝规则；
- 代表节点的创建、分裂、合并与晋升条件；
- 统一的检索—储存—更新联合目标函数；
- 从全局目标函数到局部在线更新规则的推导；
- 稳定性条件、相变条件与失败模式；
- 可证伪实验设计。

本文最终得到的核心命题是：

> **索引节点本身就是压缩但充分的记忆；共有信息塑造搜索层级，独特信息保留精确证据，而反复发生的检索轨迹会把层级搜索逐渐编译为直接联想。**

---

## 目录

1. [问题的逻辑哲学起点](#1-问题的逻辑哲学起点)  
2. [三个必须严格区分的结构](#2-三个必须严格区分的结构)  
3. [与现有理论的关系及边界](#3-与现有理论的关系及边界)  
4. [统一数学对象：多关系自塑形记忆图](#4-统一数学对象多关系自塑形记忆图)  
5. [共有—独特分区与内容型代表节点](#5-共有独特分区与内容型代表节点)  
6. [查询节点与彗星感知状态](#6-查询节点与彗星感知状态)  
7. [检索作为图上的受控随机路径](#7-检索作为图上的受控随机路径)  
8. [路径诱导的捷径生成](#8-路径诱导的捷径生成)  
9. [新捷径如何压低旧路径的访问概率](#9-新捷径如何压低旧路径的访问概率)  
10. [层级结构的动态创建、分裂、合并与晋升](#10-层级结构的动态创建分裂合并与晋升)  
11. [统一优化目标](#11-统一优化目标)  
12. [从全局目标到局部更新规则](#12-从全局目标到局部更新规则)  
13. [若干命题与证明草图](#13-若干命题与证明草图)  
14. [完整在线算法](#14-完整在线算法)  
15. [复杂度与可实现近似](#15-复杂度与可实现近似)  
16. [稳定性、相变与失败模式](#16-稳定性相变与失败模式)  
17. [实验验证方案](#17-实验验证方案)  
18. [可能的学术贡献与新颖性边界](#18-可能的学术贡献与新颖性边界)  
19. [最小研究路线](#19-最小研究路线)  
20. [符号表](#20-符号表)  
21. [参考文献](#21-参考文献)

---

# 1. 问题的逻辑哲学起点

## 1.1 记忆不应被理解为“被动存放的内容”

最常见的计算机隐喻是：

$$
\text{写入}\rightarrow\text{储存}\rightarrow\text{按地址读取}.
$$

在这种图景里，记忆内容相对固定，检索只是一个外部操作。即使使用向量数据库，基本逻辑仍常被写为：

$$
q
\overset{\operatorname{sim}}{\longrightarrow}
\operatorname{TopK}\{x_i\}.
$$

这里的相似度空间在一次检索发生之前已经给定；检索结果不会自然改变下一次检索空间。

本文采取更强的立场：

$$
\boxed{
\text{一次记忆访问，本身也是一次记忆写入。}
}
$$

读取某条关系会改变它的未来可达性；反复经过某条多步路径，会改变图的局部拓扑；被频繁需要的结果，会逐渐获得更短、更稳定的访问入口。因此，记忆结构和记忆活动不能分开描述。

记忆系统应写成一个闭环：

$$
\text{当前结构}
\rightarrow
\text{本次检索路径}
\rightarrow
\text{本次结果与行为}
\rightarrow
\text{结构更新}
\rightarrow
\text{下一次检索路径}.
$$

---

## 1.2 回忆不是“取回对象”，而是“生成路径”

当一个人从概念 $a$ 联想到概念 $e$ 时，主观上未必存在一个预先给定的绝对地址。更自然的描述是：

$$
a\rightarrow b\rightarrow c\rightarrow d\rightarrow e.
$$

其中每一个中间状态都改变了后续可访问区域。因此，回忆至少包含两部分：

1. **目标内容**：最终到达了什么；
2. **访问过程**：通过什么关系到达。

同一个目标 $e$ 可以通过不同路径被唤起：

$$
\pi_1:a\rightarrow b\rightarrow e,
$$

$$
\pi_2:a\rightarrow c\rightarrow d\rightarrow e,
$$

$$
\pi_3:f\rightarrow g\rightarrow e.
$$

所以记忆距离不应只由静态嵌入距离决定，而应由当前情境下的**可达性、代价和路径分布**决定。

---

## 1.3 联想距离是动态的，不是固定的

传统几何通常假设两个对象之间的距离固定：

$$
d(i,j)=\text{constant}.
$$

但记忆中的“近”取决于：

- 当前任务；
- 行为意向；
- 最近经历；
- 使用频率；
- 时间；
- 当前观察；
- 先前路径；
- 环境需求。

因此更合理的写法是：

$$
d_t(i,j\mid h_t,\mathcal H_t),
$$

其中：

- $h_t$ 是当前上下文、目标与行为意向；
- $\mathcal H_t$ 是历史轨迹；
- 下标 $t$ 表示图和权重随时间变化。

于是同一对节点可以满足：

$$
d_t(i,j\mid h_1)
\neq
d_t(i,j\mid h_2).
$$

这意味着学习不只是增加内容，也是在重塑记忆空间的几何。

---

## 1.4 高频联想会被“编译”为直接访问

最关键的动态直觉是：

初始阶段，系统需要完整经过

$$
a\rightarrow b\rightarrow c\rightarrow d\rightarrow e.
$$

如果外界频繁需要 $e$，并且 $a$ 经常作为稳定入口，那么系统会积累“从 $a$ 最终到达 $e$”的跨步证据，形成新的直接访问边：

$$
a\rightarrow e.
$$

随后：

$$
P(a\rightarrow e)\uparrow,
$$

$$
P(a\rightarrow b\rightarrow c\rightarrow d\rightarrow e)\downarrow.
$$

这不是把 $a,b,c,d,e$ 压成一个超边，也不是宣称 $a$ 在逻辑上直接导致 $e$。它是：

$$
\boxed{
\text{访问拓扑的重写，而非原始知识关系的改写。}
}
$$

原长路径可以继续保存，但从默认检索路径退化为：

- 解释路径；
- 验证路径；
- 纠错路径；
- 环境变化后的备用路径。

---

## 1.5 索引不必是记忆之外的“空标签”

传统索引通常是：

$$
\text{keyword/category/ID}
\rightarrow
\text{content}.
$$

标签本身的信息量可能很低。本文提出：

$$
\boxed{
\text{索引节点本身就是第一类记忆节点。}
}
$$

一个代表节点不仅告诉系统“往哪里走”，还可以包含：

- 该区域最稳定的共有知识；
- 能够直接回答宽泛问题的压缩内容；
- 区分下层分支所需的路由特征；
- 来源、置信度和覆盖范围；
- 与其他区域的横向联想；
- 自己的访问频率和更新历史。

因此，一个节点同时执行：

$$
\operatorname{answer},
\quad
\operatorname{route},
\quad
\operatorname{associate},
\quad
\operatorname{update}.
$$

---

## 1.6 共有与独特必须分区，但“共有”是任务相关的

设一组记忆为：

$$
x_i=C\oplus U_i,
$$

其中：

- $C$ 是共有结构；
- $U_i$ 是第 $i$ 个记忆的独特残差。

简单做法是重复储存：

$$
x_1=C+U_1,\quad
x_2=C+U_2,\quad
\dots,\quad
x_n=C+U_n.
$$

本文希望形成：

$$
r_C\rightarrow U_1,U_2,\dots,U_n,
$$

其中 $r_C$ 真实储存共有内容 $C$。

但是，并非所有统计共性都值得建立代表节点。例如“这些文件都是 PDF”可能真实，却对未来查询没有帮助。因此，真正的共有性应定义为：

$$
\boxed{
\text{对未来查询结果具有预测价值的共同信息。}
}
$$

这使“共有—独特分解”从纯压缩问题，变成一个**查询分布条件下的最小充分表示问题**。

---

## 1.7 搜索本身会成为新的记忆经验

查询不应只被视为一个向量。它可以被表示成一个临时节点：

$$
\tilde q_t=
(\text{内容},\text{上下文},\text{目标},\text{时间},\text{近期轨迹}).
$$

然后一次搜索成为：

$$
\tilde q_t
\rightarrow
r_1
\rightarrow
r_2
\rightarrow
x_i.
$$

搜索结束后，这条路径不应被丢弃，而应成为结构更新的证据。因此：

$$
\boxed{
\text{搜索不是对记忆的外部操作，而是记忆动力学的一部分。}
}
$$

---

# 2. 三个必须严格区分的结构

为了避免概念混淆，本文区分三种结构。

## 2.1 原始知识关系

原始知识关系描述内容之间真实存在的语义、因果、时序、组成或推导关系：

$$
a\rightarrow b\rightarrow c\rightarrow d\rightarrow e.
$$

这条链可能表示：

- 一个推理过程；
- 一个事件链；
- 一个因果链；
- 一个事实来源链；
- 一个技能执行链。

它回答：

> **知识本身如何组织？**

---

## 2.2 内容型层级索引

内容型层级索引描述共有信息到独特残差的组织：

$$
r_0\rightarrow r_1\rightarrow r_2\rightarrow x_i.
$$

其中每个 $r_k$ 都不是空标签，而是拥有实际内容的代表节点。

它回答：

> **为了理解和定位记忆，应该先读取哪些压缩但充分的代表？**

---

## 2.3 动态访问捷径

动态访问捷径由反复发生的检索轨迹产生：

$$
r_0\rightarrow r_1\rightarrow r_2\rightarrow x_i
\quad\Longrightarrow\quad
r_0\rightarrow x_i.
$$

它回答：

> **为了让未来高频访问更快，默认检索拓扑应该如何改变？**

---

## 2.4 为什么不能把三者混成一张无类型图

如果把所有边都写成同一种 $i\rightarrow j$，系统会产生严重歧义：

- “快速想到”可能被误当成“逻辑推出”；
- “层级包含”可能被误当成“因果关系”；
- “高频共现”可能被误当成“事实依赖”；
- 删除低频访问边可能意外删除原始证据。

因此，本文采用多关系图，并至少区分：

$$
E^{K}:\text{knowledge/content},
$$

$$
E^{H}:\text{hierarchy},
$$

$$
E^{A}:\text{association},
$$

$$
E^{S}:\text{shortcut},
$$

$$
E^{P}:\text{provenance}.
$$

其中：

- $E^K$ 与 $E^P$ 强调真实性和可解释性；
- $E^H$ 强调共有—独特组织；
- $E^A$ 强调一般联想；
- $E^S$ 强调查询需求塑造的快速访问。

这一区分是整个理论的结构底座。

---

# 3. 与现有理论的关系及边界

本节不把相关工作当作“已经解决本文问题”，而是将其视为数学零件。

## 3.1 图论与时序网络

图论提供节点、边、路径、连通性和最短路径等基础对象。时序网络允许：

$$
G_t=(V_t,E_t,W_t)
$$

随时间变化。

但本文还要求节点状态与拓扑共同演化：

$$
X_{t+1}=F(X_t,G_t),
$$

$$
G_{t+1}=U(G_t,X_t,X_{t+1}).
$$

这与自适应网络所研究的“网络上的动力学”和“网络拓扑”相互反馈相邻 [1]。

---

## 3.2 强化随机游走

边强化随机游走中，经过一条边会增加其未来被选择的概率：

$$
P(X_{t+1}=j\mid X_t=i,\mathcal H_t)
\propto
w_{ij}(t).
$$

这解释了历史依赖和非马尔可夫性。概念网络上的创新模型也曾让随机游走经过的边被强化 [2]。

但普通强化只做：

$$
w_{ab}\uparrow,\quad
w_{bc}\uparrow,\quad
w_{cd}\uparrow.
$$

本文还要求：

$$
(a,e)\notin E_t
\quad\Longrightarrow\quad
(a,e)\in E_{t+1},
$$

即根据整条轨迹生成一条原本不存在的非局部边。

---

## 3.3 Successor Representation

Successor Representation 定义：

$$
M^\pi
=
I+\gamma P^\pi+\gamma^2(P^\pi)^2+\cdots
=
(I-\gamma P^\pi)^{-1}.
$$

$M^\pi_{ij}$ 表示从状态 $i$ 出发，在策略 $\pi$ 下未来访问 $j$ 的折扣期望 [3]。

它提供一个重要思想：

$$
\text{相关性}
\approx
\text{策略条件下的未来可达性},
$$

而不是只有静态嵌入相似度。

本文继承这一思想，但进一步让可达性反过来决定新边的出生。

---

## 3.4 随机化最短路径

随机化最短路径在最短路径和随机游走之间插值。其基本形式是在路径空间上定义 Gibbs 分布：

$$
P(\pi)
\propto
P_0(\pi)\exp\left(-\frac{C(\pi)}{\tau}\right).
$$

当 $\tau\rightarrow0$ 时，分布集中于最小代价路径；当 $\tau$ 增大时，多条路径共同参与 [4]。

本文使用该框架描述：

- 联想不是唯一确定路径；
- 新旧路径之间存在概率竞争；
- “最小联想路径”应被推广为“最小自由能路径”。

---

## 3.5 HNSW

HNSW 让真实数据节点本身构成多层可导航图，并利用高层稀疏节点完成粗搜索 [5]。这证明“数据节点可以同时是搜索路标”。

但 HNSW 的路由主要基于固定度量空间中的邻近性；高层节点不会主动储存其下属区域的共有知识，也不会由查询需求生成内容和捷径。

---

## 3.6 Key–Value Memory

Key–Value Memory Networks 区分寻址 key 与输出 value，说明搜索 key 可以包含丰富语义，而不只是整数 ID [6]。

本文进一步把 key 升级为完整记忆节点：

$$
\text{key}
=
\text{content}
+
\text{router}
+
\text{associative state}
+
\text{update state}.
$$

---

## 3.7 RAPTOR 与层级摘要检索

RAPTOR 通过递归聚类和摘要构造树，在多个抽象层级检索 [7]。这与“上层节点自带信息”直接相邻。

区别在于：

- RAPTOR 的摘要树主要由语料结构构造；
- 本文的代表内容由查询分布塑造；
- 本文允许跨层联想和动态捷径；
- 本文显式研究读取路径如何反过来重写索引。

---

## 3.8 Semantic ID

TIGER 等生成式检索方法将对象编码为语义 ID：

$$
[c_1,c_2,\dots,c_L],
$$

其中共享前缀表达粗粒度语义，完整序列唯一标识对象 [8]。

这与“共有前缀—独特后缀”相邻，但语义 ID token 仍主要是代码。本文的代表节点可以：

- 独立回答；
- 保存来源；
- 表达不确定性；
- 横向联想；
- 被分裂、合并和改写。

---

## 3.9 A-MEM、xMemory 与 HiGram

A-MEM 为记忆生成包含上下文、关键词、标签等属性的综合笔记，并动态建立链接和更新已有节点 [9]。

xMemory 将高度相关记忆拆成语义组件，再进行自顶向下层级检索，以降低冗余并保留时间证据 [10]。

HiGram 构造粗到细的层级图，并对查询或更新影响到的证据路径进行局部定位与协同改写 [11]。

这些工作说明：

$$
\text{动态记忆节点}
+
\text{层级组织}
+
\text{图更新}
$$

已经是活跃方向。

本文潜在的区别不在任何单一组件，而在是否能统一形式化：

$$
\boxed{
\text{内容型代表}
+
\text{查询条件的共有—独特分解}
+
\text{彗星式历史轨迹}
+
\text{需求门控的跨路径边生成}
+
\text{访问路径与索引结构的闭环共演化}.
}
$$

---

## 3.10 自适应重连与路径压缩

自适应重连研究会向高信号流区域添加连接，并删除低使用率连接 [12]。并查集中的 path compression 则会把路径上的节点直接指向根，以降低未来查询成本。

它们在拓扑形态上与

$$
a\rightarrow b\rightarrow c\rightarrow d\rightarrow e
\Longrightarrow
a\rightarrow e
$$

相邻。

本文增加的约束是：

- $e$ 必须具有持续外界需求；
- $a$ 必须是稳定、高频、具有预测特异性的入口；
- 新边必须带有上下文门控；
- 新边是访问捷径，不自动成为知识事实；
- 原始路径可继续保留以支持解释。

---

## 3.11 Options 与时间抽象

强化学习中的 options 把一段长动作序列抽象成宏动作 [13]。但 option 的内部通常仍执行原动作链。本文允许在检索层真正建立直接激活边，因此更接近：

$$
\text{时间抽象}
+
\text{访问拓扑重写}.
$$

---

## 3.12 信息瓶颈与形式概念分析

信息瓶颈寻找一个短表示 $S$，使其尽可能压缩原变量 $X$，同时保留对目标 $Y$ 有用的信息 [14]：

$$
\min I(X;S)-\beta I(S;Y).
$$

这为“内容型代表节点”提供理论基础。

形式概念分析则根据对象与属性的共有关系构造概念格，并允许一个对象属于多个交叠概念 [15]。这说明共有结构不必是一棵严格树，而可以是 DAG 或格。

---

# 4. 统一数学对象：多关系自塑形记忆图

## 4.1 图的定义

定义时刻 $t$ 的记忆系统为：

$$
\mathcal G_t
=
\left(
V_t,
E_t^K,
E_t^H,
E_t^A,
E_t^S,
E_t^P
\right).
$$

节点集合进一步分为：

$$
V_t
=
V_t^{\mathrm{atom}}
\cup
V_t^{\mathrm{rep}}
\cup
V_t^{\mathrm{ctx}}
\cup
V_t^{\mathrm{query}}.
$$

其中：

- $V^{\mathrm{atom}}$：原子或细粒度记忆；
- $V^{\mathrm{rep}}$：自带内容的代表节点；
- $V^{\mathrm{ctx}}$：任务、时间、角色、环境等上下文节点；
- $V^{\mathrm{query}}$：一次检索期间临时生成的查询节点。

---

## 4.2 节点状态

每个节点 $v$ 的状态写为：

$$
z_v(t)
=
\left(
s_v,
r_v,
\Sigma_v,
\mathcal D_v,
\mathcal P_v,
f_v(t),
d_v(t)
\right).
$$

含义为：

- $s_v$：节点可读取的内容表示；
- $r_v$：用于路由到下层或邻居的区分信息；
- $\Sigma_v$：不确定性、置信度或覆盖误差；
- $\mathcal D_v$：该节点覆盖的下属记忆集合；
- $\mathcal P_v$：来源与证据指针；
- $f_v(t)$：访问频率；
- $d_v(t)$：外界需求强度。

代表节点必须满足：

$$
\mathcal D_v\neq\varnothing,
$$

而原子节点通常有：

$$
\mathcal D_v=\{v\}.
$$

---

## 4.3 边状态

对每一类关系 $\tau\in\{K,H,A,S,P\}$，边

$$
e=(i,j,\tau)
$$

具有状态：

$$
z_e(t)
=
\left(
w_e(t),
c_e(t),
n_e(t),
\rho_e(t),
g_e(h),
\chi_e
\right).
$$

其中：

- $w_e(t)$：激活强度；
- $c_e(t)$：访问代价；
- $n_e(t)$：近期使用量；
- $\rho_e(t)$：可靠性；
- $g_e(h)\in[0,1]$：上下文门控；
- $\chi_e$：边的不可删除级别或真实性类型。

特别地：

- 知识边和来源边通常具有较高 $\chi_e$；
- 快捷边允许衰减、关闭或删除；
- 同一对节点可以拥有多种类型的边。

---

## 4.4 两张逻辑图与一张执行图

为了保证解释性，可把系统理解为：

### 内容图

$$
G_t^{\mathrm{content}}
=
(V_t,E_t^K\cup E_t^P).
$$

它保存“为什么”和“从哪里来”。

### 组织图

$$
G_t^{\mathrm{organization}}
=
(V_t,E_t^H\cup E_t^A).
$$

它保存抽象、共有结构和一般联想。

### 访问图

$$
G_t^{\mathrm{access}}
=
(V_t,E_t^H\cup E_t^A\cup E_t^S).
$$

它决定本次检索怎样走。

实际搜索在访问图上进行，但最终答案可以回到内容图核验。

---

# 5. 共有—独特分区与内容型代表节点

## 5.1 最一般的分解

设某个代表区域覆盖原子记忆集合：

$$
\mathcal D_r=\{x_1,x_2,\dots,x_n\}.
$$

希望得到：

$$
x_i
=
\operatorname{Dec}(S_r,U_i)+\varepsilon_i,
$$

其中：

- $S_r$：代表节点储存的共有信息；
- $U_i$：第 $i$ 个对象的独特残差；
- $\varepsilon_i$：重构误差。

对于多层结构：

$$
x_i
=
\operatorname{Dec}
\left(
S_{r_0},
\Delta_{r_1},
\dots,
\Delta_{r_L},
U_i
\right)
+\varepsilon_i.
$$

越靠上，内容越广泛；越靠下，内容越具体。

---

## 5.2 最小描述长度视角

若每个对象独立储存，总描述长度为：

$$
L_{\mathrm{flat}}
=
\sum_{i=1}^{n}L(x_i).
$$

采用共有—独特分解后：

$$
L_{\mathrm{factor}}
=
L(S_r)
+
\sum_{i=1}^{n}L(U_i\mid S_r)
+
L(E_r^H).
$$

其中 $L(E_r^H)$ 是维护层级关系的成本。

只有当：

$$
L_{\mathrm{flat}}
-
L_{\mathrm{factor}}
>
0
$$

时，纯储存角度才值得创建代表节点。

但是，本文的代表节点还具有检索价值，因此真正条件应加入访问收益。

---

## 5.3 查询条件下的共同信息

定义随机变量：

- $X_r$：区域 $\mathcal D_r$ 中的完整记忆；
- $Q$：未来查询；
- $Y$：查询所需的正确证据或答案；
- $S_r$：代表节点内容。

理想代表节点是关于 $Y$ 的压缩充分统计量：

$$
Y\perp X_r\mid(S_r,Q)
$$

近似成立，且 $S_r$ 尽量短。

信息瓶颈目标为：

$$
\boxed{
\mathcal L_{\mathrm{IB}}(r)
=
I(X_r;S_r)
-
\beta I(S_r;Y\mid Q).
}
$$

第一项要求压缩：

$$
I(X_r;S_r)\downarrow.
$$

第二项要求保留查询相关信息：

$$
I(S_r;Y\mid Q)\uparrow.
$$

这一定义带来一个重要结论：

$$
S_r^*(Q_1)
\neq
S_r^*(Q_2)
$$

通常成立。即同一组底层记忆，在不同查询分布下，最优共有表示可能不同。

---

## 5.4 加入重构、来源与路由约束

仅使用信息瓶颈可能生成不可解释的压缩码。本文要求代表节点同时可读、可验证、可导航，因此定义：

$$
\begin{aligned}
\mathcal L_{\mathrm{rep}}(r)
={}&
I(X_r;S_r)
-\beta I(S_r;Y\mid Q)\\
&+\lambda_{\mathrm{rec}}
\mathbb E[d(X_r,\hat X_r)]\\
&+\lambda_{\mathrm{prov}}
\mathcal L_{\mathrm{provenance}}(S_r,\mathcal P_r)\\
&+\lambda_{\mathrm{route}}
\mathcal L_{\mathrm{route}}(r).
\end{aligned}
$$

其中：

- $\hat X_r=\operatorname{Dec}(S_r,U)$；
- $\mathcal L_{\mathrm{provenance}}$ 惩罚无法回溯来源的表述；
- $\mathcal L_{\mathrm{route}}$ 惩罚不能区分下层分支的代表内容。

---

## 5.5 “能够回答”与“能够路由”的双重条件

对于查询 $q$，代表节点 $r$ 有两个不同能力。

### 回答充分性

$$
\operatorname{Suf}(q,r)
=
1-
\frac{
H(Y\mid q,S_r)
}{
H(Y\mid q)+\epsilon
}.
$$

$\operatorname{Suf}$ 越高，读取 $S_r$ 后剩余不确定性越低。

### 路由信息增益

若子节点集合为 $\operatorname{Ch}(r)$，定义：

$$
\operatorname{IG}(q,r)
=
H(Y\mid q,S_r)
-
\mathbb E_{c\sim P(c\mid q,r)}
H(Y\mid q,S_r,S_c).
$$

代表节点可能：

- 已足够回答；
- 自身不足，但能有效决定下一分支；
- 既不能回答，也不能路由。

第三类节点不应长期存在。

---

## 5.6 可变分辨率检索

若：

$$
\operatorname{Suf}(q,r)\ge\tau_{\mathrm{stop}},
$$

系统可在代表节点处提前停止。

宽泛查询可能只访问：

$$
q\rightarrow r_0.
$$

具体查询可能继续：

$$
q\rightarrow r_0\rightarrow r_1\rightarrow x_i.
$$

这使检索分辨率由问题决定，而非由预设层数决定。

---

## 5.7 为什么结构通常应是 DAG 而非树

同一记忆可能同时属于多个共有结构：

$$
x_i\leftarrow r_{\mathrm{RFID}},
$$

$$
x_i\leftarrow r_{\mathrm{wearable}},
$$

$$
x_i\leftarrow r_{\mathrm{motion}}.
$$

如果强制单父节点，会丢失交叠概念。因此：

$$
G^H
$$

更合理地是有向无环图，必要时可借鉴概念格，而不是严格树。

---

# 6. 查询节点与彗星感知状态

## 6.1 临时查询节点

一次查询定义为：

$$
\tilde q_t
=
\left(
q_t^{\mathrm{text}},
h_t,
g_t,
\tau_t,
\mathcal H_t^{\mathrm{recent}}
\right),
$$

其中：

- $q_t^{\mathrm{text}}$：显式查询内容；
- $h_t$：上下文；
- $g_t$：行为目标；
- $\tau_t$：时间信息；
- $\mathcal H_t^{\mathrm{recent}}$：近期感知与搜索历史。

在搜索期间：

$$
\tilde q_t\in V_t^{\mathrm{query}}.
$$

搜索结束后，查询节点可被删除，或在高重复条件下被固化为查询模式节点。

---

## 6.2 彗星头：当前激活分布

当前认知状态不是单一节点，而是节点集合上的概率分布：

$$
p_t\in\Delta^{|V_t|-1}.
$$

其中：

$$
p_t(i)\ge0,
\qquad
\sum_i p_t(i)=1.
$$

彗星中心可定义为：

$$
v_t^*=\arg\max_i p_t(i),
$$

而高概率邻域构成彗星头部。

---

## 6.3 彗星尾：衰减历史测度

定义有限历史尾迹：

$$
\mu_t
=
\frac{1}{Z_L}
\sum_{\ell=0}^{L}
\rho^\ell p_{t-\ell},
\qquad
0<\rho<1,
$$

其中：

$$
Z_L=\sum_{\ell=0}^{L}\rho^\ell.
$$

较近状态权重更高。由于下一步依赖 $\mu_t$，系统不再是仅由当前位置决定的普通一阶马尔可夫过程。

---

## 6.4 上下文门控

设上下文表示为 $h_t$，每条边有门控函数：

$$
g_{ij}^{(\tau)}(h_t)\in[0,1].
$$

有效边权为：

$$
\tilde w_{ij}^{(\tau)}(t,h_t)
=
w_{ij}^{(\tau)}(t)
g_{ij}^{(\tau)}(h_t).
$$

这允许：

$$
a\xrightarrow{h_1}e,
\qquad
a\xrightarrow{h_2}f,
$$

避免把所有联想压缩为无条件边。

---

## 6.5 下一节点的激活方程

对当前候选前沿 $\mathcal F_t$ 中的节点 $j$，定义未归一化得分：

$$
\begin{aligned}
\ell_t(j)
={}&
\alpha\,\operatorname{Rel}(q_t,S_j)\\
&+\beta
\sum_i\mu_t(i)
\sum_{\tau}
\tilde w_{ij}^{(\tau)}(t,h_t)\\
&+\chi\,\operatorname{IG}(q_t,j)\\
&+\psi\,d_j(t\mid h_t)\\
&-\delta\,C_{\mathrm{read}}(j)\\
&-\zeta\,U(j).
\end{aligned}
$$

其中：

- $\operatorname{Rel}$：内容相关性；
- 第二项：历史尾迹沿图传播；
- $\operatorname{IG}$：预期信息增益；
- $d_j$：当前需求；
- $C_{\mathrm{read}}$：读取成本；
- $U(j)$：不确定性或风险。

转移概率为：

$$
p_{t+1}(j)
=
\frac{
\exp(\ell_t(j)/T)
}{
\sum_{k\in\mathcal F_t}\exp(\ell_t(k)/T)
}.
$$

温度 $T$ 控制搜索的集中程度。

---

# 7. 检索作为图上的受控随机路径

## 7.1 路径及其代价

一条从查询节点到目标证据的路径为：

$$
\pi=(v_0,v_1,\dots,v_L),
\qquad
v_0=\tilde q.
$$

定义路径代价：

$$
C_t(\pi\mid h)
=
\sum_{\ell=0}^{L-1}
c_{v_\ell v_{\ell+1}}(t,h)
+
\sum_{\ell=1}^{L}
c_{\mathrm{read}}(v_\ell).
$$

它同时考虑边移动和节点读取。

---

## 7.2 参考路径分布

设 $P_0(\pi\mid q,h)$ 是没有任务优化时的基础游走分布，例如由一般关联强度决定。

本文寻找优化后的路径分布 $P(\pi)$：

$$
\min_{P}
\mathbb E_{P}[C_t(\pi)]
+
T\,D_{\mathrm{KL}}(P\Vert P_0).
$$

第一项偏好低代价路径；第二项阻止路径分布完全偏离已有结构。

---

## 7.3 Gibbs 路径分布的推导

加入约束：

$$
\sum_\pi P(\pi)=1.
$$

拉格朗日函数为：

$$
\mathcal J(P,\lambda)
=
\sum_\pi P(\pi)C(\pi)
+
T\sum_\pi P(\pi)
\log\frac{P(\pi)}{P_0(\pi)}
+
\lambda\left(\sum_\pi P(\pi)-1\right).
$$

对 $P(\pi)$ 求偏导：

$$
\frac{\partial\mathcal J}{\partial P(\pi)}
=
C(\pi)
+
T\left[
\log\frac{P(\pi)}{P_0(\pi)}+1
\right]
+\lambda.
$$

令其为零：

$$
\log\frac{P(\pi)}{P_0(\pi)}
=
-\frac{C(\pi)}{T}
-\frac{\lambda}{T}
-1.
$$

因此：

$$
P^*(\pi)
=
\frac{
P_0(\pi)
\exp[-C(\pi)/T]
}{
Z
},
$$

其中：

$$
Z
=
\sum_{\pi}
P_0(\pi)\exp[-C(\pi)/T].
$$

---

## 7.4 自由能联想距离

定义：

$$
F_T(s,g)
=
-T\log
\sum_{\pi:s\leadsto g}
P_0(\pi)
\exp[-C(\pi)/T].
$$

当：

$$
T\rightarrow0,
$$

有：

$$
F_T(s,g)\rightarrow
\min_{\pi:s\leadsto g}C(\pi).
$$

因此普通最短路径是该模型的低温极限。

当 $T$ 较大时，多个近似合理路径共同贡献，这更接近开放联想。

---

## 7.5 路径熵

定义：

$$
H_t(s,g)
=
-\sum_{\pi:s\leadsto g}
P_t(\pi)\log P_t(\pi).
$$

- 低路径熵：联想被固化为少数路径；
- 高路径熵：存在多种联想解释；
- 过低可能导致路径锁定；
- 过高可能导致搜索发散。

---

## 7.6 最优停止

到达代表节点 $r$ 后，系统有两个选择：

1. 停止并直接回答；
2. 支付成本继续展开。

定义停止风险：

$$
R_{\mathrm{stop}}(q,r)
=
\mathbb E[\mathcal L_{\mathrm{answer}}\mid q,S_r].
$$

定义继续价值：

$$
R_{\mathrm{cont}}(q,r)
=
c_{\mathrm{expand}}(r)
+
\mathbb E_{c\sim P(c\mid q,r)}
V(q,c).
$$

Bellman 方程为：

$$
V(q,r)
=
\min
\left\{
R_{\mathrm{stop}}(q,r),
R_{\mathrm{cont}}(q,r)
\right\}.
$$

因此停止条件是：

$$
\boxed{
R_{\mathrm{stop}}(q,r)
\le
c_{\mathrm{expand}}(r)
+
\mathbb E[V(q,c)].
}
$$

用信息增益近似：

$$
\operatorname{IG}(q,r)
\le
\lambda c_{\mathrm{expand}}(r)
$$

时停止。

---

# 8. 路径诱导的捷径生成

## 8.1 目标现象

设系统反复经历：

$$
\pi_{\mathrm{old}}
=
a\rightarrow b\rightarrow c\rightarrow d\rightarrow e.
$$

我们希望得到：

$$
(a,e)\notin E_t^S
\quad\Longrightarrow\quad
(a,e)\in E_{t+1}^S.
$$

但不能只因 $e$ 很常见就连接所有节点到 $e$。捷径出生必须同时满足：

1. $a$ 是高频或稳定入口；
2. $e$ 被外界反复需要；
3. 从 $a$ 经已有路径到 $e$ 具有可靠可达性；
4. $a$ 对 $e$ 有条件预测特异性；
5. 新边能显著降低未来检索成本；
6. 存储和误连风险可接受。

---

## 8.2 入口频率

定义节点 $i$ 作为检索入口或早期节点的指数滑动频率：

$$
F_{i,t+1}
=
(1-\omega_F)F_{i,t}
+
\omega_F
\mathbf 1[i\in\operatorname{Prefix}(\pi_t)].
$$

也可以按出现位置折扣：

$$
F_{i,t+1}
=
(1-\omega_F)F_{i,t}
+
\omega_F\gamma^{\operatorname{pos}(i,\pi_t)}.
$$

越靠前的节点贡献越大。

---

## 8.3 目标需求

若本次检索最终需要目标 $y_t$，定义：

$$
D_{j,t+1}
=
(1-\omega_D)D_{j,t}
+
\omega_D\mathbf 1[j=y_t].
$$

如果目标具有外部效用 $u_t$，可写为：

$$
D_{j,t+1}
=
(1-\omega_D)D_{j,t}
+
\omega_D u_t\mathbf 1[j=y_t].
$$

这样“经常出现但无用”和“经常被任务需要”被区分开。

---

## 8.4 间接可达性

由当前转移矩阵 $P_t(h)$ 定义：

$$
R_{ij,t}^{\mathrm{ind}}(h)
=
\sum_{k=2}^{H}
\gamma^k
[P_t(h)^k]_{ij}.
$$

从 $k=2$ 开始是为了排除直接边。

若主要路径长度为 4：

$$
[P_t^4]_{ae}
\approx
P_{ab}P_{bc}P_{cd}P_{de}.
$$

即使 $P_{ae}=0$，间接可达性仍可很高。

---

## 8.5 预测特异性

定义条件点互信息式分数：

$$
\operatorname{Spec}_t(i,j\mid h)
=
\left[
\log
\frac{
P_t(j\mid i,h)+\epsilon
}{
P_t(j\mid h)+\epsilon
}
\right]_+.
$$

若 $j$ 在任何情况下都常见，则：

$$
P(j\mid i,h)\approx P(j\mid h),
$$

特异性接近 0，不应形成大量虚假捷径。

---

## 8.6 压缩收益

当前从 $i$ 到 $j$ 的最优访问代价：

$$
C_t^*(i\leadsto j\mid h)
=
\min_{\pi:i\leadsto j}
C_t(\pi\mid h).
$$

候选新边的成本为：

$$
c_{ij}^{\mathrm{new}}(h).
$$

定义收益：

$$
\Delta C_{ij,t}(h)
=
\left[
C_t^*(i\leadsto j\mid h)
-
c_{ij}^{\mathrm{new}}(h)
\right]_+.
$$

---

## 8.7 捷径效用

定义候选边 $(i,j)$ 的瞬时效用：

$$
\begin{aligned}
U_{ij,t}(h)
={}&
F_{i,t}
D_{j,t}
R_{ij,t}^{\mathrm{ind}}(h)
\operatorname{Spec}_t(i,j\mid h)
\Delta C_{ij,t}(h)\\
&-\lambda_{\mathrm{wire}}K_{ij}^{\mathrm{store}}\\
&-\lambda_{\mathrm{hub}}K_{ij}^{\mathrm{hub}}\\
&-\lambda_{\mathrm{risk}}K_{ij}^{\mathrm{error}}.
\end{aligned}
$$

其中：

- $K^{\mathrm{store}}$：新边维护成本；
- $K^{\mathrm{hub}}$：超级枢纽惩罚；
- $K^{\mathrm{error}}$：上下文误连风险。

---

## 8.8 轨迹级资格迹

直接计算所有 $P^k$ 很昂贵。在线系统可使用资格迹。

定义节点资格：

$$
z_{i,t}
=
\gamma\lambda_z z_{i,t-1}
+
p_t(i).
$$

当本次检索到达结果 $j$ 时，所有近期节点获得折扣信用：

$$
A_{ij,t+1}
=
(1-\beta_A)A_{ij,t}
+
\eta_A
z_{i,t}
u_t
\operatorname{Spec}_t(i,j\mid h_t)
\Delta C_{ij,t}(h_t).
$$

这使早期节点能够因最终目标而积累跨时间证据。

---

## 8.9 边出生规则

确定性规则：

$$
(i,j,h)\in E_{t+1}^S
$$

当且仅当：

$$
A_{ij,t}
>
\theta_{\mathrm{add}}
+
\lambda_{\deg}
\log(1+d_i^S+d_j^S)
+
\lambda_{\mathrm{unc}}
\sigma_{ij}.
$$

概率化规则：

$$
P\left(
(i,j,h)\in E_{t+1}^S
\right)
=
\sigma
\left(
\frac{
A_{ij,t}-\theta_{ij,t}
}{
T_{\mathrm{birth}}
}
\right).
$$

其中 $\sigma$ 是 sigmoid。

---

## 8.10 新边的初始状态

新快捷边不是事实边，因此需要记录：

$$
e_{ij}^S
=
\left(
w_{ij}^{S},
c_{ij}^{S},
h,
\mathcal P_{ij}^{S},
\rho_{ij}^{S}
\right).
$$

来源指针保存触发它的原路径集合：

$$
\mathcal P_{ij}^{S}
=
\{\pi^{(1)},\pi^{(2)},\dots\}.
$$

初始成本可设为：

$$
c_{ij}^{S}(t_0)
=
\max
\left\{
c_{\min},
\mathbb E[C(\pi)\mid i\leadsto j]-b_{ij}
\right\},
$$

其中 $b_{ij}$ 是已学习的压缩收益。

---

## 8.11 为什么是从 $a$ 延伸到 $e$

若候选起点集合为路径前缀节点：

$$
\mathcal I_t(e)
=
\{v_\ell:\ell<L\},
$$

最优起点：

$$
a^*
=
\arg\max_{i\in\mathcal I_t(e)}
U_{ie,t}(h).
$$

因此并非总是最早节点，也并非总是最近节点。它是入口频率、预测特异性、压缩收益和风险共同决定的节点。

在用户提出的典型情形中，$a$ 由于出现概率最高且长期稳定，会使：

$$
U_{ae}>U_{be},U_{ce},U_{de},
$$

于是首先生成：

$$
a\rightarrow e.
$$

---

# 9. 新捷径如何压低旧路径的访问概率

## 9.1 路径竞争

设：

$$
\pi_{\mathrm{old}}
=
a\rightarrow b\rightarrow c\rightarrow d\rightarrow e,
$$

$$
\pi_{\mathrm{new}}
=
a\rightarrow e.
$$

由 Gibbs 路径分布：

$$
\frac{
P(\pi_{\mathrm{new}})
}{
P(\pi_{\mathrm{old}})
}
=
\frac{
P_0(\pi_{\mathrm{new}})
}{
P_0(\pi_{\mathrm{old}})
}
\exp
\left[
\frac{
C(\pi_{\mathrm{old}})
-
C(\pi_{\mathrm{new}})
}{T}
\right].
$$

若：

$$
C(\pi_{\mathrm{new}})
<
C(\pi_{\mathrm{old}}),
$$

则新路径获得更高概率。

---

## 9.2 不需要立即删除旧路径

建立 $a\rightarrow e$ 后，不应立刻删除：

$$
a\rightarrow b\rightarrow c\rightarrow d\rightarrow e.
$$

仅通过概率竞争即可出现：

$$
P(a\rightarrow e)\uparrow,
$$

$$
P(a\rightarrow b)\downarrow.
$$

这样系统保留可逆性与解释性。

---

## 9.3 使用依赖的权重更新

对访问边定义：

$$
n_{ij,t+1}
=
\rho_n n_{ij,t}
+
\mathbf 1[(i,j)\in\pi_t].
$$

权重更新：

$$
w_{ij,t+1}
=
w_{\min}
+
(1-\lambda_w)
(w_{ij,t}-w_{\min})
+
\eta_w n_{ij,t+1}.
$$

若某条旧访问边长期不再使用：

$$
n_{ij,t}\rightarrow0,
$$

则：

$$
w_{ij,t}\rightarrow w_{\min}.
$$

---

## 9.4 访问边剪枝

快捷边或纯访问边可在满足下式时删除：

$$
w_{ij,t}<\theta_{\mathrm{del}},
$$

$$
n_{ij,t}<\nu_{\mathrm{del}},
$$

$$
\rho_{ij,t}<\rho_{\mathrm{min}},
$$

且：

$$
(i,j)\notin E^K\cup E^P.
$$

最后一项保证不会因为“不常走”而删除真实知识或来源关系。

---

## 9.5 默认路径与解释路径分离

系统可以保留：

$$
G^{\mathrm{fast}}
=
(V,E^H\cup E^A\cup E^S)
$$

用于快速访问，以及：

$$
G^{\mathrm{proof}}
=
(V,E^K\cup E^P)
$$

用于解释与验证。

回答时可先通过：

$$
a\rightarrow e
$$

快速定位，再根据需要回溯：

$$
a\rightarrow b\rightarrow c\rightarrow d\rightarrow e.
$$

---

# 10. 层级结构的动态创建、分裂、合并与晋升

## 10.1 代表节点创建条件

对候选集合 $\mathcal D$，无代表时的期望检索成本为：

$$
C_{\mathrm{flat}}(\mathcal D).
$$

建立代表节点 $r$ 后：

$$
C_{\mathrm{rep}}(\mathcal D)
=
c_{\mathrm{read}}(r)
+
P(\text{需要细节}\mid\mathcal D)
C_{\mathrm{detail}}
+
C_{\mathrm{maint}}(r).
$$

储存冗余减少量：

$$
\Delta R_{\mathrm{dup}}
=
L_{\mathrm{flat}}-L_{\mathrm{factor}}.
$$

代表节点创建收益：

$$
G_{\mathrm{create}}(r)
=
P(Q\in\mathcal D)
[
C_{\mathrm{flat}}-C_{\mathrm{rep}}
]
+
\mu_R\Delta R_{\mathrm{dup}}
-
\lambda_E\Delta\mathcal L_{\mathrm{retrieval}}.
$$

若：

$$
G_{\mathrm{create}}(r)>0,
$$

则建立代表节点有净收益。

---

## 10.2 一个简单的提前停止阈值

设：

- 读取代表节点成本为 $c_r$；
- 继续读取细节成本为 $c_d$；
- 平面检索成本为 $c_f$；
- 代表节点足以回答的概率为 $s$。

则：

$$
C_{\mathrm{hier}}
=
c_r+(1-s)c_d.
$$

层级结构优于平面结构当：

$$
c_r+(1-s)c_d<c_f.
$$

解得：

$$
\boxed{
s>
1-\frac{c_f-c_r}{c_d}.
}
$$

这给出一个可直接测量的必要收益条件。

---

## 10.3 分裂条件

一个代表节点覆盖的区域过于混杂时：

$$
H(Y\mid Q,S_r)
$$

会升高。

设把 $\mathcal D_r$ 分为 $\mathcal D_1,\mathcal D_2$，分裂收益：

$$
\begin{aligned}
G_{\mathrm{split}}(r)
={}&
\mathcal L_{\mathrm{retrieval}}(r)
-
\left[
\mathcal L_{\mathrm{retrieval}}(r_1)
+
\mathcal L_{\mathrm{retrieval}}(r_2)
\right]\\
&-\lambda_S
\left[
L(S_{r_1})+L(S_{r_2})-L(S_r)
\right]\\
&-\lambda_U C_{\mathrm{rewrite}}.
\end{aligned}
$$

若：

$$
G_{\mathrm{split}}(r)>0,
$$

则分裂。

---

## 10.4 合并条件

对两个代表节点 $r_1,r_2$，合并收益：

$$
\begin{aligned}
G_{\mathrm{merge}}
={}&
\mu_R
\left[
L(S_{r_1})+L(S_{r_2})-L(S_{12})
\right]\\
&+\lambda_C
\left[
C_{\mathrm{route}}^{\mathrm{sep}}
-
C_{\mathrm{route}}^{\mathrm{merge}}
\right]\\
&-\lambda_L
\Delta\mathcal L_{\mathrm{retrieval}}\\
&-\lambda_U C_{\mathrm{rewrite}}.
\end{aligned}
$$

若 $G_{\mathrm{merge}}>0$，合并有利。

---

## 10.5 原子节点晋升为代表节点

某个原子记忆 $x_i$ 可能因高频访问逐渐成为局部入口。定义晋升分数：

$$
P_i^{\mathrm{promote}}
=
F_iD_i
\operatorname{Centrality}_i
\operatorname{CoverageGain}_i
-
\lambda_{\mathrm{hub}}\operatorname{HubRisk}_i.
$$

当：

$$
P_i^{\mathrm{promote}}>\theta_{\mathrm{promote}},
$$

节点可以获得代表属性，储存其邻域的压缩共有信息。

这说明“代表性”不是静态类别身份，而是可以由实际使用产生。

---

## 10.6 查询模式固化

若许多查询节点具有相似结构：

$$
\tilde q^{(1)},\tilde q^{(2)},\dots,
$$

可以形成查询模式节点 $q^\star$：

$$
q^\star
\rightarrow
r
\rightarrow
x_i.
$$

若该路径继续高频发生，还可生成：

$$
q^\star\rightarrow x_i.
$$

这相当于把常见问题的检索过程编译为可复用入口。

---

# 11. 统一优化目标

## 11.1 单次检索损失

对查询—答案样本 $(q,y)$，定义：

$$
\begin{aligned}
\ell_t(q,y;\mathcal G_t)
={}&
\mathcal L_{\mathrm{answer}}(q,y)\\
&+\lambda_V N_{\mathrm{visit}}(q)\\
&+\lambda_T T_{\mathrm{read}}(q)\\
&+\lambda_P C_{\mathrm{path}}(q)\\
&+\lambda_E \mathcal L_{\mathrm{evidence}}(q).
\end{aligned}
$$

其中：

- $\mathcal L_{\mathrm{answer}}$：答案误差；
- $N_{\mathrm{visit}}$：访问节点数；
- $T_{\mathrm{read}}$：读取 token 或字节数；
- $C_{\mathrm{path}}$：边移动与推理成本；
- $\mathcal L_{\mathrm{evidence}}$：证据不足或来源错误。

---

## 11.2 结构成本

图结构成本定义为：

$$
\begin{aligned}
\Omega(\mathcal G_t)
={}&
\mu_S C_{\mathrm{storage}}(\mathcal G_t)\\
&+\mu_R C_{\mathrm{redundancy}}(\mathcal G_t)\\
&+\mu_H C_{\mathrm{hubness}}(\mathcal G_t)\\
&+\mu_F C_{\mathrm{faithfulness}}(\mathcal G_t)\\
&+\mu_C C_{\mathrm{context\ confusion}}(\mathcal G_t).
\end{aligned}
$$

---

## 11.3 更新成本

为了避免图在噪声下剧烈变化，定义：

$$
C_{\mathrm{update}}
=
d_{\mathcal G}(\mathcal G_t,\mathcal G_{t-1}),
$$

其中可以包括：

- 新增或删除边数；
- 节点改写长度；
- 层级移动数量；
- 需要重新编码的下属记忆数。

---

## 11.4 在线长期目标

最终目标为：

$$
\boxed{
\min_{\{\mathcal G_t,\Theta_t\}_{t=1}^{T}}
\sum_{t=1}^{T}
\mathbb E_{(q,y)\sim Q_t}
\left[
\ell_t(q,y;\mathcal G_t,\Theta_t)
\right]
+
\sum_{t=1}^{T}\Omega(\mathcal G_t)
+
\kappa
\sum_{t=2}^{T}
d_{\mathcal G}(\mathcal G_t,\mathcal G_{t-1}).
}
$$

这里同时优化：

- 检索与回答准确性；
- 访问成本；
- 储存冗余；
- 图规模；
- 更新稳定性；
- 解释与来源；
- 查询分布变化后的适应能力。

---

## 11.5 结构本身是一种决策

可以把图更新视为动作：

$$
a_t^{\mathrm{graph}}
\in
\{
\text{add edge},
\text{delete edge},
\text{create rep},
\text{split},
\text{merge},
\text{rewrite}
\}.
$$

系统状态：

$$
s_t^{\mathrm{graph}}
=
(\mathcal G_t,Q_t,\text{usage statistics}).
$$

于是图学习可以被写成一个元层决策过程：

$$
\pi_{\mathrm{graph}}
(a_t^{\mathrm{graph}}\mid s_t^{\mathrm{graph}}),
$$

其奖励是未来检索损失的下降减去更新成本。

---

# 12. 从全局目标到局部更新规则

## 12.1 为什么应当添加一条捷径

考虑候选边 $e=(i,j,h)$。

添加前后的目标差为：

$$
\Delta\mathcal J_e
=
\mathcal J(\mathcal G+e)
-
\mathcal J(\mathcal G).
$$

近似展开：

$$
\begin{aligned}
\Delta\mathcal J_e
\approx{}&
-
P_t(i\rightsquigarrow j\mid h)
\Delta C_{ij}(h)\\
&+
\mu_S C_e^{\mathrm{store}}\\
&+
\mu_U C_e^{\mathrm{update}}\\
&+
\mu_H\Delta C_e^{\mathrm{hub}}\\
&+
\mu_F R_e^{\mathrm{false}}.
\end{aligned}
$$

因此添加边的严格原则是：

$$
\boxed{
\Delta\mathcal J_e<0.
}
$$

即：

$$
P_t(i\rightsquigarrow j\mid h)
\Delta C_{ij}(h)
>
\text{储存成本}
+
\text{更新成本}
+
\text{枢纽风险}
+
\text{误连风险}.
$$

前文的 $U_{ij}$ 正是这一不等式的在线可估计近似。

---

## 12.2 为什么代表节点应由查询分布塑造

考虑创建代表节点 $r$。

目标变化：

$$
\begin{aligned}
\Delta\mathcal J_r
\approx{}&
-
P(Q\in\mathcal D_r)
\Delta C_{\mathrm{read}}\\
&-
\mu_R\Delta C_{\mathrm{redundancy}}\\
&+
\lambda_L\Delta\mathcal L_{\mathrm{retrieval}}\\
&+
\mu_S L(S_r)\\
&+
\mu_U C_{\mathrm{maint}}(r).
\end{aligned}
$$

如果一个共有模式在数据中很强，但从不帮助未来查询，则：

$$
\Delta C_{\mathrm{read}}\approx0.
$$

它可能不值得显式成为代表节点。

因此，层级结构不能仅由数据聚类决定。

---

## 12.3 为什么高频路径会突然被压缩

设 $x(t)$ 表示快捷边 $a\rightarrow e$ 的强度。

其被选择概率近似：

$$
P_{\mathrm{new}}(x)
=
\sigma[\beta(x-\Delta)],
$$

其中 $\Delta$ 表示旧路径相对优势。

边强度动力学：

$$
\dot x
=
\eta D_e P_{\mathrm{new}}(x)
-
\lambda x.
$$

固定点满足：

$$
x
=
\frac{\eta D_e}{\lambda}
\sigma[\beta(x-\Delta)].
$$

右侧斜率最大为：

$$
\frac{\eta D_e\beta}{4\lambda}.
$$

因此，当：

$$
\boxed{
\frac{\eta D_e\beta}{4\lambda}>1
}
$$

时，系统可能出现多个固定点与双稳态：

- 弱捷径状态；
- 强捷径状态；
- 中间不稳定阈值。

这意味着学习可能表现为：

$$
\text{缓慢积累}
\rightarrow
\text{突然结构重组}.
$$

这是一种候选的“联想压缩相变”。

---

## 12.4 为什么旧访问边会自然衰减

若旧边的更新为：

$$
\dot w_{\mathrm{old}}
=
\eta u_{\mathrm{old}}
-
\lambda(w_{\mathrm{old}}-w_{\min}),
$$

而新捷径吸收访问后：

$$
u_{\mathrm{old}}\rightarrow0,
$$

则微分方程解为：

$$
w_{\mathrm{old}}(t)
=
w_{\min}
+
[
w_{\mathrm{old}}(0)-w_{\min}
]
e^{-\lambda t}.
$$

因此旧访问边向非零基线收敛，而不是瞬间消失。

---

## 12.5 为什么需要上下文门控

假设不区分上下文，使用：

$$
P(e\mid a)
$$

生成边。

若：

$$
P(e\mid a,h_1)\gg P(e\mid h_1),
$$

但：

$$
P(e\mid a,h_2)\ll P(e\mid h_2),
$$

无条件边会在 $h_2$ 中制造错误联想。

正确做法是学习：

$$
w_{ae}(h)
$$

或一组条件边：

$$
a\xrightarrow{h_1}e.
$$

这相当于把环境和意向纳入记忆几何。

---

## 12.6 为什么应当保留慢速证明图

若只保留快捷图，建立边 $a\rightarrow e$ 后，系统无法判断：

- 它来自哪几次经验；
- 原因链是什么；
- 环境变化后哪个环节失效；
- 快捷结论是否仍成立。

因此，快速检索和真实性验证必须解耦：

$$
\text{fast access}
\neq
\text{epistemic justification}.
$$

这是该数据结构与简单缓存的重要区别。

---

# 13. 若干命题与证明草图

以下命题是在简化假设下的理论草图，用于明确可证明方向。

## 命题 1：重复的正效用路径最终触发捷径

设：

$$
A_{ij,t+1}
=
(1-\beta)A_{ij,t}
+
\eta u,
$$

其中每次出现 $i\leadsto j$ 时 $u>0$ 为常数，且该事件以频率 $p>0$ 出现。

则其期望满足：

$$
\mathbb E[A_{t+1}]
=
(1-\beta)\mathbb E[A_t]
+
\eta pu.
$$

稳态：

$$
A^*
=
\frac{\eta pu}{\beta}.
$$

若：

$$
\frac{\eta pu}{\beta}
>
\theta_{\mathrm{add}},
$$

则在足够长时间内，边出生阈值会以高概率被跨越。

### 解释

捷径是否形成由四个量控制：

- 重复频率 $p$；
- 单次效用 $u$；
- 学习率 $\eta$；
- 证据衰减 $\beta$。

---

## 命题 2：低代价捷径提高自身路径概率

由 Gibbs 路径分布：

$$
\frac{P(\pi_{\mathrm{new}})}{P(\pi_{\mathrm{old}})}
=
\frac{P_0(\pi_{\mathrm{new}})}{P_0(\pi_{\mathrm{old}})}
e^{(C_{\mathrm{old}}-C_{\mathrm{new}})/T}.
$$

在基础先验相同时，若：

$$
C_{\mathrm{new}}<C_{\mathrm{old}},
$$

则：

$$
P(\pi_{\mathrm{new}})>P(\pi_{\mathrm{old}}).
$$

且差值：

$$
C_{\mathrm{old}}-C_{\mathrm{new}}
$$

越大，优势按指数增长。

---

## 命题 3：不再使用的访问边收敛至基线

若：

$$
w_{t+1}
=
w_{\min}
+
(1-\lambda)(w_t-w_{\min}),
$$

则：

$$
w_t-w_{\min}
=
(1-\lambda)^t(w_0-w_{\min}),
$$

因此：

$$
\lim_{t\rightarrow\infty}w_t=w_{\min}.
$$

---

## 命题 4：内容型代表节点存在明确的效率阈值

若层级检索期望成本：

$$
C_h=c_r+(1-s)c_d,
$$

平面检索成本为 $c_f$，则层级方法更优当且仅当：

$$
s>
1-\frac{c_f-c_r}{c_d}.
$$

因此，“代表节点内容越丰富越好”并不成立。丰富内容会增加 $c_r$；只有它提高的充分回答概率 $s$ 足以覆盖读取成本时才有效。

---

## 命题 5：纯频率捷径会产生热门节点偏置

若捷径评分仅为：

$$
U_{ij}=F_iD_j,
$$

则对任意两个目标 $j_1,j_2$，若：

$$
D_{j_1}>D_{j_2},
$$

在其他条件相同时：

$$
U_{ij_1}>U_{ij_2}
$$

对所有入口 $i$ 成立。

因此热门目标会无差别吸收边。加入：

$$
\operatorname{Spec}(i,j\mid h)
$$

是抑制该退化的必要机制之一。

---

## 命题 6：查询漂移会改变最优代表内容

信息瓶颈目标为：

$$
\mathcal L_Q(S)
=
I(X;S)-\beta I(S;Y\mid Q).
$$

若查询分布从 $Q_1$ 变为 $Q_2$，且：

$$
P(Y\mid X,Q_1)\neq P(Y\mid X,Q_2),
$$

则第二项的最优保留信息发生变化，因此一般有：

$$
S^*_{Q_1}\neq S^*_{Q_2}.
$$

这说明静态摘要并非长期最优索引。

---

# 14. 完整在线算法

## 14.1 检索阶段

```text
Input:
    query q
    current graph G_t
    context h_t
    retrieval budget B

1. Create temporary query node q_tilde.
2. Initialize frontier F with top-level representative nodes
   and context-compatible associative neighbors.
3. Initialize comet head p_0 at q_tilde.
4. For step k = 0, 1, ..., B:
      a. Score each node v in frontier using:
           relevance
         + expected information gain
         + comet-trace activation
         + demand
         - read cost
         - uncertainty
      b. Update p_{k+1} by softmax.
      c. Read selected node(s); update comet tail mu_k.
      d. If optimal stopping condition holds:
           stop and form answer.
      e. Otherwise expand:
           hierarchy children
           associative neighbors
           shortcut neighbors
      f. Preserve the traversed path and evidence provenance.
5. Verify final answer against content/provenance graph when needed.
Output:
    answer, evidence, retrieval path pi_t
```

---

## 14.2 结构更新阶段

```text
Input:
    retrieval path pi_t
    final target/evidence y_t
    utility u_t
    context h_t

1. Update node entry frequencies F_i.
2. Update target demand D_y.
3. Update used edge counts and edge strengths.
4. Update eligibility traces z_i.
5. For candidate pairs (i, y) with i in the path prefix:
      compute specificity
      estimate saved path cost
      estimate hub and error risk
      accumulate shortcut evidence A_iy
6. If A_iy exceeds context-dependent birth threshold:
      add shortcut edge i -> y under context h_t
      attach original path(s) as provenance
7. Decay unused access edges.
8. Delete only low-value access/shortcut edges;
   do not delete protected content/provenance edges.
9. Periodically evaluate representative nodes:
      create / split / merge / promote / rewrite
10. Penalize excessive graph change.
Output:
    updated graph G_{t+1}
```

---

## 14.3 代表节点维护阶段

```text
For each active region D:

1. Estimate current query distribution Q_t over the region.
2. Learn candidate shared representation S_D.
3. Estimate:
      retrieval loss
      early-stop probability
      routing information gain
      storage saving
      maintenance cost
4. Create representative node if total objective decreases.
5. Split if routing ambiguity and answer entropy remain high.
6. Merge neighboring representatives if redundancy saving
   exceeds retrieval degradation.
7. Rewrite representative content under query drift,
   while preserving provenance.
```

---

# 15. 复杂度与可实现近似

## 15.1 不应显式计算所有多步可达性

直接计算：

$$
\sum_{k=2}^{H}\gamma^kP^k
$$

对大图成本过高。

可采用：

- 本次路径上的资格迹；
- 局部 Monte Carlo 游走；
- 稀疏矩阵截断；
- 只维护高频入口—高需求目标对；
- top-$K$ 候选边池；
- sketch 或 Count-Min 统计；
- 周期性离线合并。

---

## 15.2 检索复杂度

设：

- 每层保留 $B$ 个候选；
- 平均展开深度为 $L$；
- 每个节点平均扩展 $k$ 个邻居。

粗略检索成本：

$$
O(BLk)
$$

加上节点内容编码与打分成本。

如果代表节点可以高概率提前停止，实际 $L$ 会下降。

---

## 15.3 在线捷径维护复杂度

若一条路径长度为 $L$，只对前缀节点与最终目标建立候选，则单次更新：

$$
O(L).
$$

若考虑路径内所有节点对，则为：

$$
O(L^2),
$$

通常没有必要。

---

## 15.4 结构维护复杂度

代表节点分裂、合并和改写不宜每次执行。可采用双时间尺度：

### 快时间尺度

- 更新使用频率；
- 更新边权；
- 更新资格迹；
- 生成少量快捷边。

### 慢时间尺度

- 重写代表内容；
- 分裂或合并区域；
- 重构大范围层级；
- 清理长期无效结构。

这与“突触可塑性快、结构重组慢”的一般直觉一致，也能降低计算成本。

---

## 15.5 储存收益

平面储存：

$$
C_{\mathrm{flat}}
=
\sum_i L(x_i).
$$

因子化储存：

$$
C_{\mathrm{factor}}
=
\sum_rL(S_r)
+
\sum_iL(U_i\mid\operatorname{Anc}(i))
+
L(E^H)+L(E^S).
$$

定义压缩率：

$$
\operatorname{CR}
=
1-
\frac{
C_{\mathrm{factor}}
}{
C_{\mathrm{flat}}
}.
$$

但不能只优化 $\operatorname{CR}$，否则会牺牲精确检索。必须与答案和证据损失联合报告。

---

# 16. 稳定性、相变与失败模式

## 16.1 超级枢纽

高需求节点可能吸收大量快捷边。

约束方法：

$$
K_{ij}^{\mathrm{hub}}
=
\log(1+d_i^S+d_j^S),
$$

或加入度数预算：

$$
d_i^S\le d_{\max}.
$$

也可以让边带上下文，使同一目标不在所有情境下激活。

---

## 16.2 过度压缩

若系统只追求短路径，会把相关性误写成直接事实。

解决：

- 快捷边与知识边类型分离；
- 快捷边必须保存来源路径；
- 高风险回答回到原始证据；
- 定期测试捷径在当前环境下是否仍有效。

---

## 16.3 早期错误路由

层级搜索若每层只保留一个节点，会发生不可逆错误。

应保留小型 beam：

$$
\mathcal F_t=\{v_1,\dots,v_B\},
$$

并允许横向联想与回溯。

---

## 16.4 表示漂移

查询分布变化后，旧代表内容可能继续压缩“过去有用的信息”。

可监测：

$$
D_{\mathrm{KL}}(Q_t\Vert Q_{t-\Delta})
$$

或代表节点的条件答案熵：

$$
H_t(Y\mid Q,S_r).
$$

超过阈值时触发重写。

---

## 16.5 快捷边自强化错误

一条偶然错误捷径被使用后可能进一步强化自身。

需要：

- 边出生使用高阈值、边强化使用低学习率；
- 负反馈：错误答案降低 $\rho_{ij}$；
- 反事实验证：绕开快捷边重新走证明图；
- 探索概率：保留一定旧路径访问；
- 置信区间而非仅点估计。

---

## 16.6 图爆炸

若每个高频路径都生成边，最终趋近完全图。

加入全局预算：

$$
|E^S_t|\le B_S,
$$

并用边的边际价值排序：

$$
\operatorname{MV}(e)
=
\frac{
\text{expected future cost saving}
}{
\text{storage + maintenance cost}
}.
$$

只保留最高价值边。

---

## 16.7 路径锁定与探索不足

路径熵过低时：

$$
H_t(s,g)\rightarrow0,
$$

系统可能无法发现环境变化。

可使用温度下限：

$$
T\ge T_{\min},
$$

或混合策略：

$$
P_{\mathrm{mix}}
=
(1-\epsilon)P_{\mathrm{learned}}
+
\epsilon P_0.
$$

---

## 16.8 结构振荡

查询分布短期波动可能导致节点反复分裂、合并。

需要滞回阈值：

$$
\theta_{\mathrm{split}}
>
\theta_{\mathrm{merge}},
$$

并加入最小保持时间和图变化惩罚。

---

# 17. 实验验证方案

## 17.1 合成世界：验证最核心动力学

构造包含以下因素的数据：

1. 共有因素 $C_k$；
2. 独特残差 $U_i$；
3. 多步关系链；
4. 重叠类别；
5. 上下文条件；
6. 查询分布随时间漂移；
7. 某些目标逐渐变成高需求；
8. 少量热门但无特异性的干扰目标。

生成：

$$
x_i=\operatorname{Dec}(C_{a(i)},C_{b(i)},U_i).
$$

并预设初始图：

$$
a\rightarrow b\rightarrow c\rightarrow d\rightarrow e.
$$

在训练后半段提高 $e$ 的查询需求，观察是否自发产生：

$$
a\rightarrow e.
$$

---

## 17.2 基线

至少比较：

1. 平面关键词或 BM25；
2. 平面向量检索；
3. HNSW；
4. 静态层级摘要树；
5. RAPTOR；
6. Semantic ID / 生成式检索；
7. 静态知识图搜索；
8. A-MEM 类动态图；
9. xMemory；
10. HiGram；
11. 仅强化已有边；
12. 本文完整模型。

---

## 17.3 核心指标

### 检索效果

$$
\operatorname{Recall@K},
\quad
\operatorname{MRR},
\quad
\operatorname{NDCG},
\quad
\operatorname{AnswerAcc}.
$$

### 访问效率

$$
N_{\mathrm{visit}},
\quad
T_{\mathrm{read}},
\quad
C_{\mathrm{path}},
\quad
\text{latency}.
$$

### 储存效率

$$
\operatorname{CR},
\quad
C_{\mathrm{redundancy}},
\quad
|V^{\mathrm{rep}}|,
\quad
|E^S|.
$$

### 动态适应

$$
T_{\mathrm{adapt}},
\quad
\operatorname{Regret}_{1:T},
\quad
\text{shortcut birth delay}.
$$

### 结构指标

$$
\Delta F_t(i,j)
=
F_{T,0}(i,j)-F_{T,t}(i,j),
$$

$$
H_t(i,j),
$$

$$
R_t=
\frac{|E_{t+1}\triangle E_t|}{|E_t|},
$$

$$
\operatorname{Hubness}(G_t).
$$

### 可解释性

- 快捷答案能否回溯原路径；
- 来源覆盖率；
- 错误捷径撤销时间；
- 原始证据恢复率。

---

## 17.4 必须做的消融

1. 去掉彗星尾迹 $\mu_t$；
2. 去掉上下文门控；
3. 去掉预测特异性；
4. 去掉快捷边生成，只强化已有边；
5. 去掉代表节点内容，只保留空标签；
6. 去掉共有—独特分解；
7. 去掉原始证明图；
8. 去掉图变化成本；
9. 只用静态查询分布；
10. 只使用唯一贪心路径，不保留 beam。

---

## 17.5 可证伪假设

### 假设 H1

重复多步检索会降低对应入口—目标之间的自由能距离：

$$
\Delta F_t(a,e)>0.
$$

若未出现，则捷径机制没有按预期工作。

### 假设 H2

内容型代表节点会降低宽泛查询的平均访问深度：

$$
\mathbb E[L_{\mathrm{ours}}\mid Q_{\mathrm{broad}}]
<
\mathbb E[L_{\mathrm{flat}}].
$$

### 假设 H3

共有—独特分区会在相同答案准确率下减少重复储存。

### 假设 H4

加入特异性项后，热门目标的错误入边数显著下降。

### 假设 H5

查询分布漂移后，动态代表节点比静态摘要树更快恢复性能。

### 假设 H6

保留证明图可以在几乎不影响日常检索速度的情况下，提高错误捷径的可撤销性和解释率。

### 假设 H7

彗星尾迹提高连续任务中的检索稳定性，但尾迹过长会降低任务切换速度，存在最优 $\rho$ 或 $L$。

---

# 18. 可能的学术贡献与新颖性边界

## 18.1 已经存在的组成部分

以下思想分别已有清晰前例：

- 图上的最短路径和随机游走；
- 自适应网络；
- 强化随机游走；
- successor representation；
- 随机化最短路径；
- 真实数据节点作为路由节点；
- 内容型层级摘要；
- 语义 ID；
- 动态记忆图；
- 层级记忆与路径级改写；
- 自适应重连；
- 信息瓶颈；
- 时间抽象。

因此不能把任一单项直接宣称为新。

---

## 18.2 最有潜力形成独立贡献的耦合

候选核心贡献是：

$$
\boxed{
\begin{aligned}
&\text{第一类、可独立回答的自描述索引节点}\\
+{}&\text{查询分布条件下的共有—独特分解}\\
+{}&\text{带历史尾迹的非马尔可夫检索过程}\\
+{}&\text{需求、特异性与收益共同门控的非局部边出生}\\
+{}&\text{快捷访问图与知识证明图的双图分离}\\
+{}&\text{检索轨迹和索引结构的闭环共演化}.
\end{aligned}
}
$$

真正的论文贡献应落在以下至少一项：

1. 一个明确的新优化问题；
2. 一个具有可证明性质的在线结构更新算法；
3. 一个现有方法无法覆盖的动态检索基准；
4. 一个稳定、显著优于强基线的实现；
5. 一个解释人类或人工记忆现象的可证伪动力学结果。

---

## 18.3 不应过早使用的主张

在系统检索未完成前，不宜写：

- “首次提出动态图记忆”；
- “首次提出层级记忆”；
- “首次让节点自带信息”；
- “首次使用检索路径更新图”；
- “首次使用捷径”。

更安全的表述是：

> 本框架研究这些机制在统一目标函数下的耦合，并重点分析查询需求如何同时塑造代表内容、层级结构和访问捷径。

---

# 19. 最小研究路线

## 阶段 0：最小数学模拟

只保留：

$$
p_t,\quad
\mu_t,\quad
W_t,\quad
A_t,\quad
D_t.
$$

在几十个节点的合成图上验证：

- 长路径到短边；
- 相变；
- 路径熵；
- 旧路径衰减；
- 上下文门控。

---

## 阶段 1：共有—独特合成检索

构造有精确 ground truth 的数据：

$$
x_i=C_k\oplus U_i.
$$

验证：

- 代表节点是否学习到查询相关共有性；
- 是否能提前停止；
- 是否减少储存冗余；
- 查询漂移后是否重构。

---

## 阶段 2：文本检索原型

实现：

- 原子记忆；
- 内容型代表节点；
- DAG 层级；
- 横向联想；
- 快捷边；
- 来源图；
- beam 搜索；
- 在线更新。

先使用可控文档集合，不立即进入大型 agent。

---

## 阶段 3：长期 agent memory

在长期对话或交互任务中测试：

- 用户偏好变化；
- 反复任务的路径编译；
- 冲突事实更新；
- 快速回答与证据回溯；
- 查询分布长期漂移。

---

## 阶段 4：理论论文与系统论文分离

理论论文可聚焦：

$$
\text{需求门控的轨迹诱导捷径生成}
$$

及其稳定性、相变和遗憾界。

系统论文可聚焦：

$$
\text{自描述代表节点}
+
\text{动态图检索}
$$

在真实记忆任务中的效率与准确性。

将两部分完全捆绑可能使第一篇工作过重。

---

# 20. 符号表

| 符号 | 含义 |
|---|---|
| $\mathcal G_t$ | 时刻 $t$ 的多关系记忆图 |
| $V^{\mathrm{atom}}$ | 原子记忆节点 |
| $V^{\mathrm{rep}}$ | 内容型代表节点 |
| $V^{\mathrm{ctx}}$ | 上下文节点 |
| $V^{\mathrm{query}}$ | 临时查询节点 |
| $E^K$ | 原始知识关系 |
| $E^H$ | 层级关系 |
| $E^A$ | 一般联想关系 |
| $E^S$ | 动态访问捷径 |
| $E^P$ | 来源与证明关系 |
| $S_r$ | 代表节点的共有内容 |
| $U_i$ | 原子记忆的独特残差 |
| $p_t$ | 当前彗星头激活分布 |
| $\mu_t$ | 带衰减的彗星尾迹 |
| $h_t$ | 当前上下文与行为意向 |
| $P_t$ | 图上的局部转移矩阵 |
| $F_{i,t}$ | 节点作为入口的频率 |
| $D_{j,t}$ | 目标节点的外界需求 |
| $R^{\mathrm{ind}}_{ij}$ | 间接多步可达性 |
| $\operatorname{Spec}(i,j\mid h)$ | 条件预测特异性 |
| $\Delta C_{ij}$ | 建立捷径可节省的路径成本 |
| $A_{ij,t}$ | 捷径形成的累积证据 |
| $T$ | 路径选择温度 |
| $F_T(s,g)$ | 自由能联想距离 |
| $H_t(s,g)$ | 路径熵 |
| $Q_t$ | 当前查询分布 |
| $\mathcal L_{\mathrm{answer}}$ | 回答或检索误差 |
| $d_{\mathcal G}$ | 图更新幅度 |

---

# 21. 参考文献

[1] T. Gross and B. Blasius. **Adaptive coevolutionary networks: a review.** *Journal of the Royal Society Interface*, 2008.  
https://arxiv.org/abs/0709.1858

[2] I. Iacopini, S. Milojević, and V. Latora. **Network Dynamics of Innovation Processes.** *Physical Review Letters*, 2018.  
https://doi.org/10.1103/PhysRevLett.120.048301

[3] P. Dayan. **Improving Generalization for Temporal Difference Learning: The Successor Representation.** *Neural Computation*, 1993.  
https://doi.org/10.1162/neco.1993.5.4.613

[4] I. Kivimäki, M. Shimbo, and M. Saerens. **Developments in the Theory of Randomized Shortest Paths with a Comparison of Graph Node Distances.** *Physica A*, 2014.  
https://arxiv.org/abs/1212.1666

[5] Y. A. Malkov and D. A. Yashunin. **Efficient and Robust Approximate Nearest Neighbor Search Using Hierarchical Navigable Small World Graphs.** *IEEE TPAMI*, 2020.  
https://arxiv.org/abs/1603.09320

[6] A. Miller, A. Fisch, J. Dodge, A.-H. Karimi, A. Bordes, and J. Weston. **Key-Value Memory Networks for Directly Reading Documents.** 2016.  
https://arxiv.org/abs/1606.03126

[7] P. Sarthi, S. Abdullah, A. Tuli, S. Khanna, A. Goldie, and C. D. Manning. **RAPTOR: Recursive Abstractive Processing for Tree-Organized Retrieval.** 2024.  
https://arxiv.org/abs/2401.18059

[8] S. Rajput et al. **Recommender Systems with Generative Retrieval.** 2023.  
https://arxiv.org/abs/2305.05065

[9] W. Xu, Z. Liang, K. Mei, H. Gao, J. Tan, and Y. Zhang. **A-MEM: Agentic Memory for LLM Agents.** 2025.  
https://arxiv.org/abs/2502.12110

[10] **Beyond RAG for Agent Memory: Retrieval by Decoupling and Aggregation.** 2026.  
Z. Hu, Q. Zhu, R. Zhao, D. Liang, H. Yan, Y. He, and L. Gui.  
https://arxiv.org/abs/2602.02007

[11] X. Yue, B. Wang, X. Zhang, S. Zheng, and Z. Zhang. **Hierarchical Graph Memory for LLM Agents with Path-level Localization and Rewrite.** 2026.  
https://arxiv.org/abs/2608.05095

[12] J. Li et al. **Functional and Spatial Rewiring Principles Jointly Regulate Context-Sensitive Computation.** *PLOS Computational Biology*, 2023.  
https://doi.org/10.1371/journal.pcbi.1011325

[13] R. S. Sutton, D. Precup, and S. Singh. **Between MDPs and Semi-MDPs: A Framework for Temporal Abstraction in Reinforcement Learning.** *Artificial Intelligence*, 1999.  
https://doi.org/10.1016/S0004-3702(99)00052-1

[14] N. Tishby, F. C. Pereira, and W. Bialek. **The Information Bottleneck Method.** 2000.  
https://arxiv.org/abs/physics/0004057

[15] D. I. Ignatov. **Introduction to Formal Concept Analysis and Its Applications in Information Retrieval and Related Fields.** 2017.  
https://arxiv.org/abs/1703.02819

---

# 结论

本文将最初的记忆哲学直觉压缩为一个明确的数学系统：

$$
\boxed{
\text{记忆内容}
+
\text{内容型索引}
+
\text{动态联想}
+
\text{访问捷径}
+
\text{来源证明}
}
$$

共同组成多关系记忆图。

查询作为临时节点进入图；彗星头和尾迹共同决定检索运动；内容型代表节点允许系统在不同抽象层级回答或继续搜索；反复发生且具有外界效用的长路径积累跨时间信用，并在满足入口频率、目标需求、间接可达性、预测特异性和成本收益条件时生成新的快捷边；新边通过自由能路径竞争吸收访问概率；旧访问路径逐渐退出默认检索，但知识和来源结构仍被保留。

因此，这套理论最凝练的表达是：

> **记忆并非先被组织、后被查询。记忆组织本身就是历次查询留下的结构化历史。**

以及：

> **一个成熟的检索系统不只学习“什么与什么相关”，还学习“哪些共同信息值得成为入口、哪些多步搜索值得被编译、哪些捷径必须保留其原始证明”。**
