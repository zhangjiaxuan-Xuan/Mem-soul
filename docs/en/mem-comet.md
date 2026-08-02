# Mem-Comet: 彗星感知的动态记忆系统数学模型

**文件名**：`mem-comet.md`  
**模型名称**：Mem-Comet / Comet-like Perceptual Walk in Memory Manifold  
**中文名称**：彗星感知的动态记忆系统 / 记忆流形中的彗星式感知游走模型  
**版本**：v0.1 theory draft  
**目标**：建立一个从外界观测、自我状态、感知降落、记忆检索、门控后感知、中心写入、行为模型输出、世界状态更新到下一时刻感知的完整闭环数学模型。

---

## 0. 总体思想

Mem-Comet 理论认为：人类当前感知并不是一个孤立的外界观测，而是一个在长期记忆相关性分布中连续游走的动态范围点。这个范围点像一颗彗星：前端是当前感知中心，后方拖着短时间历史轨迹。彗星区域提供当前后感知的信息来源，而真正被写入长期记忆的是彗星中心点。

该系统的核心闭环为：

\[
\text{World/Self}
\rightarrow
\text{Observation}
\rightarrow
\text{Perceptual Landing}
\rightarrow
\text{Comet Field}
\rightarrow
\text{Memory Retrieval}
\rightarrow
\text{Post-Perception Center}
\rightarrow
\text{Center Write}
\rightarrow
\text{Behavior Model}
\rightarrow
\text{World/Self Update}
\]

其中，外部观测不是直接变成感知，而是在上一时刻后感知中心、彗星尾迹、行为意向、世界连续性和当前观测证据的共同约束下，逐渐“降落”到记忆空间中的一个新位置。

本模型的核心主张包括：

1. 当前感知是记忆空间中的动态范围点，而不是静态输入向量。
2. 后感知来源于彗星状局部区域，而写入位置是彗星中心。
3. 记忆检索不应只基于相似度，而应基于相关性。
4. 回忆是门控偏向记忆后形成的内部感知循环。
5. 外部行为看似非马尔科夫不连续，但在内部记忆相关性空间中可以沿共享信息维度保持连续。
6. 学习本质上是对记忆相关性分布和行为映射的共同更新。
7. 早期记忆能力来自发育先验：先稳定基础信息，再在基础结构和跨模态支撑之上稳定复杂记忆。

---

## 1. 空间定义

### 1.1 外部世界空间

\[
e_t \in \mathcal{E}
\]

其中 \(e_t\) 表示时间 \(t\) 的外部世界状态，例如场景、物体位置、任务环境、物理状态等。

### 1.2 自我状态空间

\[
s_t \in \mathcal{S}
\]

其中 \(s_t\) 表示个体自身状态，包括身体姿态、内部需求、注意状态、情绪状态、动作状态、自我状态等。

### 1.3 外部观测空间

\[
o_t \in \mathcal{O}
\]

外部观测由世界状态和自身状态共同生成：

\[
o_t = O(e_t,s_t)
\]

这里 \(O\) 是观测函数。注意，\(o_t\) 属于外部观测空间，不直接属于记忆空间。

### 1.4 记忆/感知潜空间

\[
z \in \mathcal{Z}
\]

\(\mathcal{Z}\) 是记忆空间、感知空间、语义相关性空间的统一潜空间。感知中心、记忆位置、后感知中心都在该空间中表达。

### 1.5 行为空间

\[
u_t \in \mathcal{U}
\]

行为输出并不只包括外部动作，还包括内部注意方向、下一查询意向、下一时刻检索数量和门控状态：

\[
u_t = (a_t,\iota_t,K_{t+1},g_{t+1})
\]

其中：

\[
a_t
\]

表示外部动作；

\[
\iota_t
\]

表示内部意向或下一查询方向；

\[
K_{t+1}
\]

表示下一时刻需要检索的记忆数量；

\[
g_{t+1}
\]

表示下一时刻记忆门控强度。

---

## 2. 关键变量总表

| 符号 | 所属空间 | 含义 | 在闭环中的作用 |
|---|---|---|---|
| \(e_t\) | \(\mathcal{E}\) | 外部世界状态 | 生成外部观测 |
| \(s_t\) | \(\mathcal{S}\) | 自我状态 | 参与观测生成和行为反馈 |
| \(o_t\) | \(\mathcal{O}\) | 外部观测 | 感知降落的观测证据 |
| \(x_t\) | 编码空间 | 外界观测和自身状态的编码 | 进入感知模型 |
| \(p_t\) | \(\mathcal{Z}\) | 前感知中心 | 观测降落后的初始感知位置 |
| \(\mathcal{C}_t(z)\) | \(\mathcal{Z}\) 上的分布 | 彗星感知区域 | 后感知的信息来源 |
| \(r_t\) | \(\mathcal{Z}\) | 记忆返回信息 | 由局部相关记忆加权得到 |
| \(g_t\) | \([0,1]\) | 记忆门控 | 控制外界感知和记忆信息的融合比例 |
| \(c_t\) | \(\mathcal{Z}\) | 后感知中心 / 写入中心 | 行为模型输入和记忆写入位置 |
| \(v_t\) | \(\mathcal{Z}\) | 感知中心速度 | 约束下一感知中心的连续移动 |
| \(\bar c_t\) | \(\mathcal{Z}\) | 下一感知先验中心 | 感知降落初始点 |
| \(M_i(t)\) | 记忆对象 | 第 \(i\) 条长期记忆 | 被检索、更新、遗忘 |
| \(z_i(t)\) | \(\mathcal{Z}\) | 第 \(i\) 条记忆的位置 | 参与相关性检索和写入覆盖判断 |
| \(A_t(i,j)\) | 图结构 | 记忆相关性边 | 决定非相似但相关的记忆能否被检索 |
| \(d_{\mathrm{rel}}\) | 标量 | 相关性距离 | 局部记忆检索的核心距离 |
| \(w_i(t)\) | 权重 | 第 \(i\) 条记忆的检索权重 | 加权形成记忆返回信息 |
| \(\rho_i(t)\) | \([0,1]\) | 当前写入中心和旧记忆的覆盖度 | 决定 new / replace / second-order trace |
| \(q_i(t)\) | \([0,1]\) | 第 \(i\) 条记忆清晰度 | 决定替换、过滤和遗忘倾向 |
| \(\lambda_i(t)\) | 正数 | 第 \(i\) 条记忆遗忘因子 | 控制内容衰减速度 |
| \(n_i(t)\) | 非负数 | 累计调用/写入次数 | 决定遗忘因子平台化 |
| \(B_t\) | 正数 | 动态遗忘边界 | 决定记忆存活区域 |
| \(m_t\) | \(\mathcal{Z}\) | 记忆分布中心 | 动态高斯弱趋向的中心 |
| \(\sigma_t^2\) | 正数 | 记忆分布尺度 | 动态高斯弱趋向的方差 |
| \(b_t\) | \([0,1]\) | 行为模型成熟度 | 影响可显式记忆形成 |
| \(g^{\mathrm{dev}}(t)\) | \([0,1]\) | 复杂记忆成熟度 | 控制复杂信息衰减速度 |

---

## 3. 单条记忆定义

第 \(i\) 条长期记忆定义为：

\[
M_i(t)=\left\{z_i(t),C_i^{(1)}(t),C_i^{(2)}(t),q_i(t),\lambda_i(t),n_i(t),M_i^{(2)}(t)\right\}
\]

其中：

\[
z_i(t)\in\mathcal{Z}
\]

表示记忆位置；

\[
C_i^{(1)}(t)
\]

表示第一类自然信息，包括 image、audio、touch、raw sensory、raw proprioception；

\[
C_i^{(2)}(t)
\]

表示第二类处理信息，包括 language、action、plan、semantic interpretation、behavior transition；

\[
q_i(t)\in[0,1]
\]

表示记忆清晰度；

\[
\lambda_i(t)>0
\]

表示遗忘因子；

\[
n_i(t)\geq0
\]

表示累计调用/写入次数；

\[
M_i^{(2)}(t)
\]

表示二阶记忆轨迹，即该记忆被再次感知、再次确认、再次回忆时形成的元信息。

---

## 4. 完整信息流闭环

整个系统在时间 \(t\) 的闭环为：

\[
e_t,s_t \rightarrow o_t \rightarrow \bar c_t \rightarrow p_t \rightarrow \mathcal{C}_t \rightarrow \mathcal{K}_t \rightarrow r_t \rightarrow c_t \rightarrow \mathcal{M}_{t+1} \rightarrow u_t \rightarrow e_{t+1},s_{t+1}
\]

展开为：

1. 外界世界状态和自身状态生成观测：

\[
o_t=O(e_t,s_t)
\]

2. 上一后感知中心和行为意向生成下一感知先验中心：

\[
\bar c_t=c_{t-1}+\alpha_v v_{t-1}+\alpha_\iota H(\iota_{t-1})
\]

3. 观测在先验牵引下通过感知降落形成前感知中心：

\[
p_t=\arg\min_z\mathcal{E}_{\mathrm{perc}}(z;o_t,\bar c_t,\mathcal{C}_{t-1})
\]

4. 前感知中心和短时历史轨迹形成彗星区域：

\[
\mathcal{C}_t(z)=\omega_h\mathcal{N}(z;p_t,\Sigma_h)+(1-\omega_h)\sum_{\tau=1}^{T}\alpha_\tau\mathcal{N}(z;c_{t-\tau},\Sigma_\tau)
\]

5. 彗星区域附近进行相关性检索：

\[
\mathcal{K}_t=\mathrm{TopK}\left(-d_{\mathrm{rel}}^2(p_t,z_i),K_t\right)
\]

6. 检索记忆加权返回：

\[
r_t=\sum_{i\in\mathcal{K}_t}w_i(t)D(M_i(t))
\]

7. 前感知与记忆返回门控融合，形成后感知中心：

\[
c_t=(1-g_t)p_t+g_t r_t
\]

8. 后感知中心是写入位置：

\[
\mathcal{M}_{t+1}=\mathrm{Write}(\mathcal{M}_t,c_t,\mathcal{C}_t,o_t,s_t)
\]

9. 后感知中心进入行为模型：

\[
u_t=B_\theta(c_t)
\]

10. 行为改变世界和自身状态：

\[
e_{t+1}=F(e_t,a_t)
\]

\[
s_{t+1}=G(s_t,a_t,e_{t+1})
\]

11. 下一时刻重新观测：

\[
o_{t+1}=O(e_{t+1},s_{t+1})
\]

由此形成闭环。

---

## 5. 彗星感知区域

### 5.1 彗星头部

当前前感知中心 \(p_t\) 形成彗星头部：

\[
\mathcal{P}_t(z)=\mathcal{N}(z;p_t,\Sigma_h)
\]

其中 \(\Sigma_h\) 表示当前感知头部的不确定性或注意宽度。

### 5.2 彗星尾迹

过去的后感知中心形成短时尾迹：

\[
\mathcal{H}_t(z)=\sum_{\tau=1}^{T}\alpha_\tau\mathcal{N}(z;c_{t-\tau},\Sigma_\tau)
\]

其中：

\[
\alpha_\tau=\frac{e^{-\tau/\tau_c}}{\sum_{k=1}^{T}e^{-k/\tau_c}}
\]

\(\tau_c\) 是短时轨迹衰减常数。

### 5.3 完整彗星区域

\[
\mathcal{C}_t(z)=\omega_h\mathcal{P}_t(z)+(1-\omega_h)\mathcal{H}_t(z)
\]

即：

\[
\mathcal{C}_t(z)=\omega_h\mathcal{N}(z;p_t,\Sigma_h)+(1-\omega_h)\sum_{\tau=1}^{T}\alpha_\tau\mathcal{N}(z;c_{t-\tau},\Sigma_\tau)
\]

其中 \(\omega_h\in[0,1]\) 控制当前感知头部和短时尾迹的比例。

### 5.4 逻辑意义

彗星区域不是最终写入对象，而是后感知的信息来源。当前后感知从这个局部区域附近的相关记忆中生成。彗星头部表示当前感知，彗星尾巴表示短时历史。尾巴让当前感知具有时间连续性，因此神经计算即使离散，主观体验仍然可以连续。

---

## 6. 观测到感知的降落动力学

### 6.1 下一感知先验中心

上一时刻后感知中心为 \(c_{t-1}\)，感知速度为：

\[
v_{t-1}=c_{t-1}-c_{t-2}
\]

行为模型上一时刻输出的内部意向为 \(\iota_{t-1}\)。下一感知先验中心为：

\[
\bar c_t=c_{t-1}+\alpha_vv_{t-1}+\alpha_\iota H(\iota_{t-1})
\]

其中：

\[
\alpha_v
\]

表示世界时间连续性和感知路径惯性的权重；

\[
\alpha_\iota
\]

表示行为意向对下一感知中心的牵引权重；

\[
H(\iota_{t-1})
\]

表示将行为模型的内部意向映射为记忆空间方向的函数。

### 6.2 内部神经处理时间

从外部观测到最终感知不是瞬时完成的。设内部神经处理时间为：

\[
\tau\in[0,1]
\]

感知候选点 \(z_t(\tau)\) 的动力学为：

\[
\frac{dz_t(\tau)}{d\tau}=-\nabla_z\mathcal{E}_{\mathrm{perc}}(z_t(\tau))
\]

初始条件为：

\[
z_t(0)=\bar c_t
\]

最终前感知中心为：

\[
p_t=z_t(1)
\]

或者等价地：

\[
p_t=\arg\min_z\mathcal{E}_{\mathrm{perc}}(z;o_t,\bar c_t,\mathcal{C}_{t-1})
\]

### 6.3 感知降落能量函数

感知降落能量由四部分组成：

\[
\mathcal{E}_{\mathrm{perc}}(z)=\mathcal{E}_{\mathrm{obs}}(z;o_t)+\mathcal{E}_{\mathrm{prior}}(z;\bar c_t)+\mathcal{E}_{\mathrm{tail}}(z;\mathcal{C}_{t-1})+\mathcal{E}_{\mathrm{curv}}(z;c_{t-1},v_{t-1})
\]

#### 6.3.1 观测证据项

\[
\mathcal{E}_{\mathrm{obs}}(z;o_t)=\frac{\|G_\psi(z)-o_t\|^2}{2\sigma_o^2}
\]

其中 \(G_\psi\) 是从记忆空间到观测空间的预测解码器。该项表示如果当前潜在感知为 \(z\)，系统预测应该看到 \(G_\psi(z)\)。若预测和真实观测 \(o_t\) 差异大，则能量高。

#### 6.3.2 上一后感知先验项

\[
\mathcal{E}_{\mathrm{prior}}(z;\bar c_t)=\frac{\|z-\bar c_t\|^2}{2\sigma_p^2(t)}
\]

该项让新的感知点倾向于落在上一后感知中心的前方区域。

#### 6.3.3 彗星尾迹相关性项

\[
\mathcal{E}_{\mathrm{tail}}(z;\mathcal{C}_{t-1})=-\beta_T\log\left[\epsilon+\int\mathcal{C}_{t-1}(u)e^{-\frac{d_{\mathrm{rel}}^2(z,u)}{2\sigma_T^2}}du\right]
\]

如果 \(z\) 与上一时刻彗星尾迹相关，则该项降低总能量，使 \(z\) 更容易成为新的前感知中心。

#### 6.3.4 路径曲率项

\[
\mathcal{E}_{\mathrm{curv}}(z;c_{t-1},v_{t-1})=\frac{\|(z-c_{t-1})-v_{t-1}\|^2}{2\sigma_v^2}
\]

该项鼓励新的感知中心沿上一时刻速度方向继续向前，而不是突然转直角弯。

### 6.4 完整降落方程

综合得：

\[
\mathcal{E}_{\mathrm{perc}}(z)=
\frac{\|G_\psi(z)-o_t\|^2}{2\sigma_o^2}
+
\frac{\|z-\bar c_t\|^2}{2\sigma_p^2(t)}
-
\beta_T\log\left[\epsilon+\int\mathcal{C}_{t-1}(u)e^{-\frac{d_{\mathrm{rel}}^2(z,u)}{2\sigma_T^2}}du\right]
+
\frac{\|(z-c_{t-1})-v_{t-1}\|^2}{2\sigma_v^2}
\]

\[
p_t=\arg\min_z\mathcal{E}_{\mathrm{perc}}(z)
\]

该式表达了：外部观测会拉动感知点，但上一后感知中心、彗星尾迹和时间连续性会约束它不要随机跳跃。

---

## 7. 新环境、新鲜感与彗星转弯

### 7.1 观测预测误差

\[
\varepsilon_t=\|G_\psi(p_t)-o_t\|^2
\]

### 7.2 累计观测误差

\[
E_t^{\mathrm{cum}}=\rho_EE_{t-1}^{\mathrm{cum}}+\varepsilon_t
\]

当观测长期无法被旧记忆预测时，累计误差增大。

### 7.3 先验精度下降

\[
\frac{1}{\sigma_p^2(t)}=\frac{1}{\sigma_{p0}^2}e^{-\zeta E_t^{\mathrm{cum}}}
\]

因此：

\[
E_t^{\mathrm{cum}}\uparrow\Rightarrow \sigma_p^2(t)\uparrow\Rightarrow \text{prior constraint weakens}
\]

这表示：当旧知识长期解释不了新观测时，系统会逐渐放松旧先验，允许感知点转向新的记忆区域。

### 7.4 感知路径曲率

\[
\kappa_t=\frac{\|(c_t-c_{t-1})-(c_{t-1}-c_{t-2})\|}{\|c_{t-1}-c_{t-2}\|+\epsilon}
\]

\(\kappa_t\) 表示彗星尾迹的转弯强度。

### 7.5 新异度

\[
\nu_t=1-\max_i\mathrm{rel}(c_t,z_i)
\]

如果当前后感知中心和所有已有记忆的相关性都低，则新异度高。

### 7.6 新鲜感

\[
\mathcal{N}_t=\sigma\left(a_\varepsilon\varepsilon_t+a_\kappa\kappa_t+a_\nu\nu_t-\theta_N\right)
\]

该式表达：

\[
\text{novelty}\approx\text{prediction error}+\text{trajectory curvature}+\text{low memory relatedness}
\]

也就是说，新鲜感不是单纯来自新观测，而是来自旧轨迹解释失败后，彗星感知路径发生明显转弯。

---

## 8. 相关性记忆检索

### 8.1 为什么使用相关性而不是相似度

相似度只衡量两个对象是否“像”。相关性衡量两个对象是否在经验、语义、行为、时间、目标或因果中有关联。

例如：发动机和螺丝刀在视觉上不相似，但在“组装发动机”的任务记忆中高度相关。因此，检索不能只依赖相似度，而应使用相关性距离。

### 8.2 相关性距离

\[
d_{\mathrm{rel}}^2(p_t,z_i)=\|\phi(p_t)-\phi(z_i)\|^2-\xi A_t(p_t,z_i)
\]

其中：

\[
\phi(\cdot)
\]

是基础感知/语义嵌入；

\[
A_t(p_t,z_i)
\]

表示当前感知位置和第 \(i\) 条记忆之间的相关性强度；

\[
\xi>0
\]

表示相关性对距离的缩短作用。

如果两个对象不相似但高度相关：

\[
A_t(p_t,z_i)\uparrow\Rightarrow d_{\mathrm{rel}}^2(p_t,z_i)\downarrow
\]

### 8.3 局部 Top-K 检索

\[
\mathcal{K}_t=\mathrm{TopK}\left(-d_{\mathrm{rel}}^2(p_t,z_i),K_t\right)
\]

这里 \(K_t\) 由行为模型或使用层传入，表示当前任务需要多少条相关记忆。

### 8.4 检索权重

\[
w_i(t)=\frac{e^{-\frac{d_{\mathrm{rel}}^2(p_t,z_i)}{2\sigma_R^2}}}{\sum_{j\in\mathcal{K}_t}e^{-\frac{d_{\mathrm{rel}}^2(p_t,z_j)}{2\sigma_R^2}}},\quad i\in\mathcal{K}_t
\]

对于 \(i\notin\mathcal{K}_t\)：

\[
w_i(t)=0
\]

### 8.5 记忆返回

\[
r_t=\sum_{i\in\mathcal{K}_t}w_i(t)D(M_i(t))
\]

其中 \(D(M_i(t))\) 是记忆解码器。

---

## 9. 门控后感知

前感知中心为 \(p_t\)，记忆返回为 \(r_t\)。后感知中心为：

\[
c_t=(1-g_t)p_t+g_tr_t
\]

其中 \(g_t\in[0,1]\) 是记忆门控。

当：

\[
g_t\approx0
\]

则：

\[
c_t\approx p_t
\]

系统处于外界感知主导状态。

当：

\[
g_t\approx1
\]

则：

\[
c_t\approx r_t
\]

系统处于记忆主导状态，即回忆状态。

因此回忆不是独立模块，而是同一门控融合机制中 \(g_t\) 偏向记忆后的特殊状态。

---

## 10. 回忆循环

回忆状态下，外部观测仍然存在，但被门控弱化。系统主要围绕记忆返回信息形成后感知：

\[
g_t\uparrow\Rightarrow c_t\approx r_t
\]

行为模型接收到的不是外界主导的后感知，而是记忆主导的后感知：

\[
u_t=B_\theta(c_t)
\]

此时 \(u_t\) 可以主要是内部意向：

\[
u_t\approx(0,\iota_t,K_{t+1},g_{t+1})
\]

其中 \(a_t\approx0\) 表示外部动作很弱或没有外部动作，\(\iota_t\) 表示下一回忆方向。

回忆循环为：

\[
c_t\rightarrow B_\theta(c_t)\rightarrow \iota_t\rightarrow \bar c_{t+1}\rightarrow p_{t+1}\rightarrow r_{t+1}\rightarrow c_{t+1}
\]

即：

\[
\text{memory-dominant post-perception}\rightarrow\text{internal intention}\rightarrow\text{next memory query center}
\]

---

## 11. 后感知中心写入

### 11.1 写入位置

本理论中，真正被写入长期记忆的是后感知中心：

\[
c_t
\]

写入函数为：

\[
\mathcal{M}_{t+1}=\mathrm{Write}(\mathcal{M}_t,c_t,\mathcal{C}_t,o_t,s_t)
\]

彗星区域 \(\mathcal{C}_t\) 提供后感知的信息来源，但写入发生在中心 \(c_t\)。

### 11.2 覆盖度

当前写入中心 \(c_t\) 对旧记忆 \(M_i\) 的覆盖度为：

\[
\rho_i(t)=\exp\left(-\frac{d_{\mathrm{rel}}^2(c_t,z_i)}{2\sigma_w^2}\right)
\]

其中 \(\sigma_w\) 是写入覆盖尺度。

### 11.3 三种写入状态

定义最大覆盖度：

\[
\rho_{\max}(t)=\max_i\rho_i(t)
\]

如果：

\[
\rho_{\max}(t)<\tau_{\mathrm{new}}
\]

则新建记忆。

如果：

\[
\rho_i(t)>\tau_{\mathrm{rep}},\quad q_i(t)<\tau_q
\]

则旧记忆已经模糊，执行替换。

如果：

\[
\rho_i(t)>\tau_2,\quad q_i(t)>\tau_{q2}
\]

则旧记忆清晰且位置高度重叠，不做简单覆盖，而是形成二阶记忆痕迹。

---

## 12. 新建、替换与二阶记忆

### 12.1 新建记忆

当：

\[
\rho_{\max}(t)<\tau_{\mathrm{new}}
\]

新建：

\[
M_{\mathrm{new}}(t)=\{z_{\mathrm{new}}=c_t,C_{\mathrm{new}}^{(1)},C_{\mathrm{new}}^{(2)},q_{\mathrm{new}}=1,\lambda_{\mathrm{new}}=\lambda_0,n_{\mathrm{new}}=1,M_{\mathrm{new}}^{(2)}=\emptyset\}
\]

其中：

\[
C_{\mathrm{new}}^{(1)}=E_1(o_t,s_t)
\]

\[
C_{\mathrm{new}}^{(2)}=E_2(c_t,u_t,s_t)
\]

### 12.2 第一类自然信息替换

替换门为：

\[
g_i^{\mathrm{rep}}(t)=\sigma\left(\frac{\rho_i(t)-\tau_{\mathrm{rep}}}{\epsilon_\rho}\right)\sigma\left(\frac{\tau_q-q_i(t)}{\epsilon_q}\right)
\]

当覆盖度高且旧记忆清晰度低时，替换门增大。

第一类自然信息更新为：

\[
C_i^{(1)}(t+1)=\left(1-g_i^{\mathrm{rep}}(t)\right)C_i^{(1)}(t)+g_i^{\mathrm{rep}}(t)C_{\mathrm{new}}^{(1)}(t)
\]

该规则表示：image、audio、touch 等自然信息在旧版本模糊且新输入高度相关时，可以被新观测替换。

### 12.3 第二类处理信息 filter + stitch

第二类信息不直接覆盖，而是：

\[
C_i^{(2)}(t+1)=\mathrm{Stitch}\left(\mathrm{Filter}(C_i^{(2)}(t),q_i(t)),C_{\mathrm{new}}^{(2)}(t)\right)
\]

简化形式可写成：

\[
\mathrm{Filter}(C_i^{(2)}(t),q_i(t))=q_i(t)C_i^{(2)}(t)
\]

因此：

\[
C_i^{(2)}(t+1)=\left[q_i(t)C_i^{(2)}(t),C_{\mathrm{new}}^{(2)}(t)\right]
\]

这里 \([\cdot,\cdot]\) 表示拼接。

该规则表达：语言、动作、计划、自我状态等第二类信息具有继承关系，不能简单覆盖，而应保留高清晰旧片段并拼接当前新片段。

### 12.4 二阶记忆痕迹

当：

\[
\rho_i(t)>\tau_2,\quad q_i(t)>\tau_{q2}
\]

生成二阶记忆门：

\[
g_i^{(2)}(t)=\sigma\left(\frac{\rho_i(t)-\tau_2}{\epsilon_\rho}\right)\sigma\left(\frac{q_i(t)-\tau_{q2}}{\epsilon_q}\right)
\]

写入二阶痕迹：

\[
M_i^{(2)}(t+1)=\mathrm{Stitch}\left(M_i^{(2)}(t),[c_{t-1},c_t,g_t,\rho_i(t),w_i(t),\Delta c_t]\right)
\]

其中：

\[
\Delta c_t=c_t-c_{t-1}
\]

二阶记忆表示“该记忆被再次感知、再次回忆、再次确认”的元信息。它解释了为什么重复回忆不会只是增强原始记忆，还会增加熟悉感、确认感、回忆上下文和自我状态层。

---

## 13. 记忆衰减与遗忘因子平台化

### 13.1 累计调用/写入

\[
n_i(t+1)=n_i(t)+w_i(t)+\mathbf{1}_{i=i^\star(t)}
\]

其中 \(i^\star(t)\) 是当前被写入或替换的记忆。

### 13.2 遗忘因子

\[
\lambda_i(t)=\lambda_{\min}+(\lambda_0-\lambda_{\min})(1+n_i(t))^{-\beta}
\]

其中：

\[
\lambda_0
\]

是初始遗忘因子；

\[
\lambda_{\min}>0
\]

是最低遗忘因子；

\[
\beta>0
\]

控制熟练化速度。

当 \(n_i(t)\) 增大：

\[
n_i(t)\uparrow\Rightarrow\lambda_i(t)\downarrow
\]

但：

\[
\lambda_i(t)\geq\lambda_{\min}>0
\]

因此，反复调用只能降低遗忘速度，不能让记忆永生。

### 13.3 内容衰减

第一类基础内容：

\[
C_{i,0}(t+1)=C_{i,0}(t)e^{-\lambda_i(t)\Delta t}
\]

复杂内容：

\[
C_{i,1}(t+1)=C_{i,1}(t)e^{-\lambda_i(t)e^{-\kappa g^{\mathrm{dev}}(t)}\Delta t}
\]

其中 \(g^{\mathrm{dev}}(t)\) 是复杂记忆成熟度。当系统成熟：

\[
g^{\mathrm{dev}}(t)\uparrow\Rightarrow e^{-\kappa g^{\mathrm{dev}}(t)}\downarrow
\]

复杂内容衰减变慢。

### 13.4 清晰度

\[
q_i(t)=1-e^{-\frac{\|C_i^{(1)}(t)\|^2+\|C_i^{(2)}(t)\|^2}{E_i(0)+\epsilon}}
\]

其中 \(E_i(0)\) 是记忆建立时的初始内容能量。

---

## 14. 动态高斯弱趋向与遗忘边界

### 14.1 记忆分布中心

\[
m_t=(1-\eta_m)m_{t-1}+\eta_m\frac{1}{N_t}\sum_{i=1}^{N_t}z_i(t)
\]

### 14.2 记忆分布尺度

\[
\sigma_t^2=(1-\eta_\sigma)\sigma_{t-1}^2+\eta_\sigma\frac{1}{N_t}\sum_{i=1}^{N_t}\|z_i(t)-m_t\|^2
\]

为避免跳变，可以设置：

\[
|\sigma_t^2-\sigma_{t-1}^2|\leq\delta_\sigma
\]

### 14.3 动态边界

\[
B_t=B_{t-1}+\eta_B\left[\nu_t-\bar\lambda_t(B_{t-1}-B_0)\right]\Delta t
\]

其中：

\[
\bar\lambda_t=\frac{1}{N_t}\sum_i\lambda_i(t)
\]

\[
\nu_t=1-\max_i\mathrm{rel}(c_t,z_i)
\]

当新异输入多：

\[
\nu_t\uparrow\Rightarrow B_t\uparrow
\]

当长期高输入导致记忆被反复调用：

\[
\bar\lambda_t\downarrow
\]

边界回缩变慢，系统形成新的稳定容量。

### 14.4 存活距离与遗忘

\[
D_i(t)=\frac{\|z_i(t)-m_t\|^2}{\sigma_t^2+\epsilon}
\]

若：

\[
D_i(t)>B_t
\]

则：

\[
M_i(t)\rightarrow\Omega_{\mathrm{free}}
\]

该式表达：记忆遗忘不是单纯强度低，也不是单纯离中心远，而是在动态高斯边界外被释放。

---

## 15. 发育先验与复杂记忆成熟

### 15.1 基础记忆稳定度

\[
S_0(t)=\frac{1}{N_t}\sum_i q_i(t)e^{-D_i(t)}
\]

\(S_0(t)\) 表示基础记忆是否清晰、稳定、靠近当前分布中心。

### 15.2 跨模态支撑

\[
X(t)=\mathrm{sim}(x_t^{(1)},x_t^{(2)})
\]

其中 \(x_t^{(1)}\) 是第一类自然信息，\(x_t^{(2)}\) 是第二类处理信息。

### 15.3 复杂记忆成熟度

\[
g^{\mathrm{dev}}(t+1)=\mathrm{clip}\left(g^{\mathrm{dev}}(t)+\eta_g[S_0(t)+X(t)-g^{\mathrm{dev}}(t)]\Delta t,0,1\right)
\]

早期：

\[
S_0(t)\text{ low},\quad X(t)\text{ low}\Rightarrow g^{\mathrm{dev}}(t)\text{ low}
\]

复杂内容衰减快。

成熟后：

\[
S_0(t)\uparrow,\quad X(t)\uparrow\Rightarrow g^{\mathrm{dev}}(t)\uparrow
\]

复杂内容衰减变慢。

这表达了：记忆系统先稳定基础感官结构，再在基础结构和跨模态支撑之上稳定复杂记忆。

---

## 16. 记忆相关性图学习

### 16.1 相关性图

定义记忆之间的相关性图：

\[
A_t(i,j)
\]

表示记忆 \(M_i\) 和 \(M_j\) 的相关性强度。

### 16.2 相关性更新

\[
A_{t+1}(i,j)=(1-\rho_A)A_t(i,j)+\eta_Aw_i(t)w_j(t)+\eta_C\mathrm{cooccur}_{ij}(t)
\]

其中：

\[
w_i(t)w_j(t)
\]

表示共同检索；

\[
\mathrm{cooccur}_{ij}(t)
\]

表示共同出现。

如果两个记忆频繁共同出现或共同检索：

\[
A_t(i,j)\uparrow
\]

则它们之间的相关性距离下降：

\[
d_{\mathrm{rel}}(i,j)\downarrow
\]

这就是记忆型学习的核心。

### 16.3 乘法口诀例子

一开始：

\[
6\times7\rightarrow42
\]

不能直接检索，需要沿序列：

\[
6\times1\rightarrow6\times2\rightarrow\cdots\rightarrow6\times7\rightarrow42
\]

多次学习后：

\[
A_t(6\times7,42)\uparrow
\]

于是：

\[
d_{\mathrm{rel}}(6\times7,42)\downarrow
\]

最终可以一次检索：

\[
6\times7\rightarrow42
\]

所以记忆型学习可以理解为：长路径检索逐渐压缩为直接边检索。

---

## 17. 行为模型与任务跳转

行为模型：

\[
u_t=B_\theta(c_t)
\]

其中：

\[
u_t=(a_t,\iota_t,K_{t+1},g_{t+1})
\]

行为模型不仅输出外部动作，还输出下一感知查询方向。

### 17.1 发动机—螺丝刀例子

当前后感知中心处于发动机组装分布：

\[
c_t\in\mathcal{D}_{\mathrm{engine}}
\]

如果后感知中包含“缺少螺丝刀”：

\[
\mathrm{missing}(\text{screwdriver})=1
\]

行为模型输出寻找螺丝刀的内部意向：

\[
\iota_t^{\mathrm{find}}=B_\theta(c_t,\mathrm{missing}(\text{screwdriver}))
\]

下一先验感知中心变为：

\[
\bar c_{t+1}=c_t+\alpha_vv_t+\alpha_\iota H(\iota_t^{\mathrm{find}})
\]

于是感知点从发动机组装区域转移到螺丝刀位置区域：

\[
\mathcal{D}_{\mathrm{engine}}\xrightarrow{\text{screwdriver}}\mathcal{D}_{\mathrm{screwdriver-location}}
\]

在外部行为序列上，这是非马尔科夫跳转；但在记忆相关性空间中，它沿“螺丝刀”这个共享相关维度保持连续。

---

## 18. 外部非马尔科夫与内部连续性

外部世界观测层面：

\[
P(o_{t+1}|o_t,a_t)
\]

往往不足以预测下一步，因为任务可能通过记忆发生概念跳转。

加入内部记忆状态后：

\[
P(o_{t+1},s_{t+1},c_{t+1}|o_t,s_t,c_t,\mathcal{M}_t,A_t,u_t)
\]

可以更接近马尔科夫闭环。

因此：

\[
\text{external observation process may be non-Markovian}
\]

但：

\[
\text{memory-augmented internal process can be locally continuous}
\]

这就是本理论对“智能行为跳转”的核心解释。

---

## 19. 从连续感知流到离散经验记忆

连续感知轨迹为：

\[
\Gamma(t)=\{c_\tau\}_{\tau\leq t}
\]

短时彗星尾迹为：

\[
\mathcal{H}_t(z)=\sum_{\tau=1}^{T}\alpha_\tau\mathcal{N}(z;c_{t-\tau},\Sigma_\tau)
\]

长期记忆并不保存所有连续点，而是将连续轨迹压缩为离散经验片段：

\[
M_k=\mathcal{C}\left(\Gamma(t_i:t_j)\right)
\]

其中 \(\mathcal{C}\) 是经验压缩算子。

事件边界可以由新异度、轨迹曲率和检索强度共同决定：

\[
e_t=\mathbf{1}\left[\nu_t+\alpha_\kappa\kappa_t+\alpha_r\sum_{i\in\mathcal{K}_t}w_i(t)>\tau_e\right]
\]

当 \(e_t=1\) 时，一段连续感知流被压缩成新的长期经验记忆。

---

## 20. 完整动力学方程组

下面给出 Mem-Comet 的核心动力学方程汇总。

### 20.1 世界和观测

\[
o_t=O(e_t,s_t)
\]

\[
e_{t+1}=F(e_t,a_t)
\]

\[
s_{t+1}=G(s_t,a_t,e_{t+1})
\]

### 20.2 先验中心和感知降落

\[
v_{t-1}=c_{t-1}-c_{t-2}
\]

\[
\bar c_t=c_{t-1}+\alpha_vv_{t-1}+\alpha_\iota H(\iota_{t-1})
\]

\[
p_t=\arg\min_z\mathcal{E}_{\mathrm{perc}}(z;o_t,\bar c_t,\mathcal{C}_{t-1})
\]

### 20.3 彗星区域

\[
\mathcal{C}_t(z)=\omega_h\mathcal{N}(z;p_t,\Sigma_h)+(1-\omega_h)\sum_{\tau=1}^{T}\alpha_\tau\mathcal{N}(z;c_{t-\tau},\Sigma_\tau)
\]

### 20.4 相关性检索

\[
d_{\mathrm{rel}}^2(p_t,z_i)=\|\phi(p_t)-\phi(z_i)\|^2-\xi A_t(p_t,z_i)
\]

\[
\mathcal{K}_t=\mathrm{TopK}\left(-d_{\mathrm{rel}}^2(p_t,z_i),K_t\right)
\]

\[
w_i(t)=\frac{e^{-\frac{d_{\mathrm{rel}}^2(p_t,z_i)}{2\sigma_R^2}}}{\sum_{j\in\mathcal{K}_t}e^{-\frac{d_{\mathrm{rel}}^2(p_t,z_j)}{2\sigma_R^2}}}
\]

\[
r_t=\sum_{i\in\mathcal{K}_t}w_i(t)D(M_i(t))
\]

### 20.5 后感知

\[
c_t=(1-g_t)p_t+g_tr_t
\]

### 20.6 写入

\[
\rho_i(t)=\exp\left(-\frac{d_{\mathrm{rel}}^2(c_t,z_i)}{2\sigma_w^2}\right)
\]

\[
\rho_{\max}(t)<\tau_{\mathrm{new}}\Rightarrow\text{new memory}
\]

\[
\rho_i(t)>\tau_{\mathrm{rep}},\ q_i(t)<\tau_q\Rightarrow\text{replace}
\]

\[
\rho_i(t)>\tau_2,
\ q_i(t)>\tau_{q2}\Rightarrow\text{second-order trace}
\]

### 20.7 衰减和清晰度

\[
\lambda_i(t)=\lambda_{\min}+(\lambda_0-\lambda_{\min})(1+n_i(t))^{-\beta}
\]

\[
q_i(t)=1-e^{-\frac{\|C_i^{(1)}(t)\|^2+\|C_i^{(2)}(t)\|^2}{E_i(0)+\epsilon}}
\]

### 20.8 动态高斯弱趋向

\[
m_t=(1-\eta_m)m_{t-1}+\eta_m\frac{1}{N_t}\sum_i z_i(t)
\]

\[
\sigma_t^2=(1-\eta_\sigma)\sigma_{t-1}^2+\eta_\sigma\frac{1}{N_t}\sum_i\|z_i(t)-m_t\|^2
\]

\[
B_t=B_{t-1}+\eta_B[\nu_t-\bar\lambda_t(B_{t-1}-B_0)]\Delta t
\]

\[
D_i(t)=\frac{\|z_i(t)-m_t\|^2}{\sigma_t^2+\epsilon}
\]

\[
D_i(t)>B_t\Rightarrow M_i(t)\rightarrow\Omega_{\mathrm{free}}
\]

### 20.9 相关性图学习

\[
A_{t+1}(i,j)=(1-\rho_A)A_t(i,j)+\eta_Aw_i(t)w_j(t)+\eta_C\mathrm{cooccur}_{ij}(t)
\]

### 20.10 行为模型

\[
u_t=B_\theta(c_t)=(a_t,\iota_t,K_{t+1},g_{t+1})
\]

---

## 21. 离散时间算法流程

```text
For each time step t:

1. Observe world and self:
   o_t = O(e_t, s_t)

2. Compute previous perceptual velocity:
   v_{t-1} = c_{t-1} - c_{t-2}

3. Predict next landing prior center:
   c_bar_t = c_{t-1} + alpha_v * v_{t-1} + alpha_iota * H(iota_{t-1})

4. Perceptual landing:
   p_t = argmin_z E_perc(z; o_t, c_bar_t, C_{t-1})

5. Build comet field:
   C_t(z) = current head distribution + short-term tail distribution

6. Retrieve related memories:
   compute d_rel(p_t, z_i)
   K_t = behavior-specified retrieval number
   K_set = local top-K memories
   w_i = softmax(-d_rel^2 / (2*sigma_R^2))

7. Decode memory return:
   r_t = sum_i w_i * D(M_i)

8. Gate fusion:
   c_t = (1-g_t) * p_t + g_t * r_t

9. Center write:
   compute coverage rho_i between c_t and memories
   if rho_max < tau_new:
       create new memory at c_t
   else if high coverage and low clarity:
       replace first-class natural content
       filter + stitch second-class processed content
   else if high coverage and high clarity:
       write second-order trace

10. Update memory decay and clarity:
    update n_i
    update lambda_i
    decay memory content
    update q_i

11. Update memory distribution:
    update m_t
    update sigma_t^2
    update B_t
    forget memories outside boundary

12. Update relatedness graph:
    A_{t+1}(i,j) from co-retrieval and co-occurrence

13. Behavior model:
    u_t = B_theta(c_t) = (a_t, iota_t, K_{t+1}, g_{t+1})

14. World/self update:
    e_{t+1} = F(e_t, a_t)
    s_{t+1} = G(s_t, a_t, e_{t+1})
```

---

## 22. 理论闭环的关键解释

### 22.1 后感知来源与写入位置不同

后感知来源于彗星区域：

\[
\mathcal{C}_t(z)
\]

但真正被写入的是中心：

\[
c_t
\]

这解释了为什么一个较宽范围的相关记忆可以影响当前感知，但最终长期记忆更新仍然是局部的。

### 22.2 覆盖不会必然导致遗忘

因为记忆空间是高维相关性空间，两个感知中心完全重叠很少见。即使覆盖度高，也分为：

\[
\text{low clarity}\Rightarrow\text{replace}
\]

\[
\text{high clarity}\Rightarrow\text{second-order trace}
\]

因此，覆盖不是简单删除，而是根据清晰度决定替换或形成元记忆。

### 22.3 感知连续性来自降落动力学

观测本身属于外部空间，感知属于记忆空间。二者之间通过能量最小化降落：

\[
p_t=\arg\min_z\mathcal{E}_{\mathrm{perc}}(z)
\]

上一后感知中心、速度、尾迹、行为意向都会约束新的感知落点，使感知轨迹光滑连续。

### 22.4 新鲜感来自彗星转弯

新鲜感由预测误差、轨迹曲率和低相关性共同决定：

\[
\mathcal{N}_t=\sigma(a_\varepsilon\varepsilon_t+a_\kappa\kappa_t+a_\nu\nu_t-\theta_N)
\]

新鲜感不是单纯“看见新东西”，而是“旧感知路径无法继续解释当前观测，彗星尾迹发生明显转弯”。

### 22.5 回忆是门控偏向记忆

回忆状态不是独立模块，而是：

\[
g_t\uparrow\Rightarrow c_t\approx r_t
\]

即后感知主要由记忆返回生成。

### 22.6 智能跳转来自行为模型对下一感知中心的输出

行为模型输出不仅是动作，还包括下一感知查询方向：

\[
u_t=(a_t,\iota_t,K_{t+1},g_{t+1})
\]

因此行为模型可以将任务从发动机组装跳转到寻找螺丝刀，虽然外部任务看似不连续，但内部记忆相关性空间沿共享语义维度连续。

---

## 23. 最小可验证实验建议

### 23.1 Comet Landing 实验

目标：验证感知点是否在上一后感知中心和彗星尾迹牵引下平滑移动。

输入：从地球场景逐渐切换到外星场景的 latent sequence。

观察变量：

\[
p_t,c_t,v_t,\kappa_t,\mathcal{N}_t
\]

期望现象：早期新观测被旧先验解释；持续不匹配后，彗星轨迹转弯，新鲜感升高；适应后轨迹重新稳定，新鲜感下降。

### 23.2 Center-Write 实验

目标：验证后感知中心写入不会造成灾难性覆盖。

输入：相同场景、相似场景、模糊旧记忆、高清晰旧记忆。

观察变量：

\[
\rho_i(t),q_i(t),g_i^{\mathrm{rep}}(t),g_i^{(2)}(t)
\]

期望现象：模糊旧记忆被替换，高清晰旧记忆生成二阶痕迹。

### 23.3 Relatedness Learning 实验

目标：验证相关性边更新能让长路径回忆变成直接回忆。

例子：乘法口诀。

观察：

\[
A_t(6\times7,42)\uparrow
\]

\[
d_{\mathrm{rel}}(6\times7,42)\downarrow
\]

期望现象：系统从序列检索变成直接检索。

### 23.4 Task Jump 实验

目标：验证行为模型是否可以通过共享语义诱导任务跳转。

例子：发动机组装缺少螺丝刀。

期望：

\[
\mathcal{D}_{\mathrm{engine}}\xrightarrow{\text{screwdriver}}\mathcal{D}_{\mathrm{screwdriver-location}}
\]

---

## 24. 当前版本的理论边界

该模型目前仍是一个计算认知假说，不是已经被完整实验验证的神经科学定律。它的部分组件可以与 cognitive map、representational drift、memory reconsolidation、event segmentation、POMDP belief state、active inference、memory-augmented RL 等方向对应，但完整的 Mem-Comet 闭环仍然需要后续仿真和实验验证。

当前版本最适合作为以下研究的理论基础：

1. 新一代具身智能长期记忆模块。
2. VLA / world model 中的长期记忆检索与行为跳转。
3. Agent memory 中的动态相关性学习。
4. 认知科学中的感知连续性与回忆门控建模。
5. 记忆发育、学习和自我状态形成的统一计算模型。

---

## 25. 最终压缩表达

Mem-Comet 的核心可以压缩为五个方程。

### 25.1 感知降落

\[
p_t=\arg\min_z\mathcal{E}_{\mathrm{perc}}(z;o_t,\bar c_t,\mathcal{C}_{t-1})
\]

### 25.2 彗星区域

\[
\mathcal{C}_t(z)=\omega_h\mathcal{N}(z;p_t,\Sigma_h)+(1-\omega_h)\sum_{\tau=1}^{T}\alpha_\tau\mathcal{N}(z;c_{t-\tau},\Sigma_\tau)
\]

### 25.3 相关性检索

\[
w_i(t)\propto e^{-\frac{\|\phi(p_t)-\phi(z_i)\|^2-\xi A_t(p_t,z_i)}{2\sigma_R^2}}
\]

### 25.4 后感知中心

\[
c_t=(1-g_t)p_t+g_t\sum_{i\in\mathcal{K}_t}w_i(t)D(M_i(t))
\]

### 25.5 闭环行为与写入

\[
\mathcal{M}_{t+1}=\mathrm{Write}(\mathcal{M}_t,c_t),\quad u_t=B_\theta(c_t),\quad o_{t+1}=O(F(e_t,a_t),G(s_t,a_t,e_{t+1}))
\]

这五个方程表达了整个模型：

**外界观测在上一后感知先验和彗星尾迹牵引下降落成前感知；前感知形成彗星区域并检索相关记忆；记忆和前感知门控融合为后感知中心；后感知中心被写入记忆并交给行为模型；行为模型改变世界、自身状态和下一感知方向，形成下一轮闭环。**
