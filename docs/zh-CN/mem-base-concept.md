# 动态高斯趋向长期记忆模型：闭环数学表达式

下面整理的是一个**可用于后续验证的完整闭环 mem 模块数学模型**。这个模型把长期记忆看成一个随外界连续信息流动态变化的系统。它不是强制保持标准正态分布，而是通过局部检索、连续写入、指数衰减、遗忘因子平台化、动态边界扩张/回缩，使记忆库整体**弱趋向于动态高斯形状**。

---

## 0. 核心思想概述

长期记忆库不是一个固定容量、固定阈值、固定 top-k 的静态数据库，而是一个连续时间动力学系统：

$$
o(t)\rightarrow U(t)\rightarrow \left(x^{(1)}(t),x^{(2)}(t),K(t)\right)\rightarrow \mathcal{M}(t)
$$

其中 $o(t)$ 是连续外界信息流，$U(t)$ 是使用层。使用层内部暂时不展开，只保留它向记忆库传入的三类信号：

$$
x^{(1)}(t):\text{第一类自然信息}
$$

$$
x^{(2)}(t):\text{第二类处理信息}
$$

$$
K(t):\text{当前任务需要的动态检索数量}
$$

第一类信息包括 image、audio、touch、raw proprioception 等自然感官信息。第二类信息包括 language、action、plan、semantic interpretation、behavior transition 等经过其他脑模块处理后的非自然信息。

记忆库在每个时间点都必须写入：

$$
\forall t,\quad \mathcal{W}_t\neq \varnothing
$$

不存在纯粹的 read-only 状态。每一时刻输入都要进入记忆库，只是写入形式可能是：

$$
\text{new},\quad \text{replace},\quad \text{filter+stitch}
$$

---

# 1. 单条长期记忆的状态定义

第 $i$ 条长期记忆定义为：

$$
M_i(t)=
\left\{
z_i(t),
C_i^{(1)}(t),
C_i^{(2)}(t),
\lambda_i(t),
\Sigma_i(t),
n_i(t),
b_i(t)
\right\}
$$

其中：

$$
z_i(t)=
\begin{bmatrix}
\mu_i(t)\\
\pi_i(t)\\
\chi_i(t)
\end{bmatrix}
$$

$\mu_i(t)$ 是记忆在感知—语义空间中的位置。

$\pi_i(t)$ 是调用优先级 latent variable。

$\chi_i(t)$ 是清晰度 latent variable。

$\lambda_i(t)$ 是遗忘因子。

$\Sigma_i(t)$ 是该记忆的局部可检索范围。

$n_i(t)$ 是累计调用/写入次数。

$b_i(t)\in[0,1]$ 是该 slot 的激活度。$b_i(t)=0$ 表示空白 slot，$b_i(t)=1$ 表示稳定记忆 slot。

清晰度由 $\chi_i(t)$ 映射得到：

$$
q_i(t)=\sigma(\chi_i(t))=\frac{1}{1+e^{-\chi_i(t)}}
$$

---

# 2. 记忆库的整体分布形式

长期记忆库整体写成：

$$
\mathcal{M}(t)=\{M_i(t)\}_{i=1}^{N(t)}\cup \Omega_{\mathrm{free}}(t)
$$

其中 $\Omega_{\mathrm{free}}(t)$ 表示尚未结构化或已遗忘释放出的均匀空白区。

记忆库的宏观统计形态近似为：

$$
p_{\mathcal{M},t}(z)
\approx
\alpha_t
\left[
\mathcal{N}
\left(
z;\bar z_t,\bar\Sigma_t
\right)
\right]_{\mathcal{E}_t(z)\leq R_t^2}
+
(1-\alpha_t)
U\left(\Omega_{\mathrm{free}}(t)\right)
$$

其中：

$$
\bar z_t=
\begin{bmatrix}
\bar\mu_t\\
\bar\pi_t\\
\bar\chi_t
\end{bmatrix}
$$

$$
\bar\Sigma_t=
\begin{bmatrix}
\Sigma_{\mu,t} & \Sigma_{\mu\pi,t} & \Sigma_{\mu\chi,t}\\
\Sigma_{\pi\mu,t} & \sigma_{\pi,t}^2 & \sigma_{\pi\chi,t}\\
\Sigma_{\chi\mu,t} & \sigma_{\chi\pi,t} & \sigma_{\chi,t}^2
\end{bmatrix}
$$

这里 $\bar\Sigma_t$ 不是标准单位方差，而是随时间变化的非标准协方差。

记忆的联合能量距离定义为：

$$
\mathcal{E}_i(t)=
\left(
z_i(t)-\bar z_t
\right)^\top
\bar\Sigma_t^{-1}
\left(
z_i(t)-\bar z_t
\right)
$$

存活条件为：

$$
M_i(t)\text{ survives}
\iff
\mathcal{E}_i(t)\leq R_t^2
$$

遗忘条件为：

$$
M_i(t)\text{ forgotten}
\iff
\mathcal{E}_i(t)>R_t^2
$$

因此遗忘不是“强度低”和“中心偏移”两个独立条件，而是：

$$
\mathcal{E}_i(t)>R_t^2
$$

这一统一动态截断面。

---

# 3. 弱高斯趋向约束

该模型不要求记忆库被强制投影到正态分布上，而是只要求整体形态弱趋向于动态高斯。

定义短时间窗口内新写入记忆形成的局部中心：

$$
\hat z_t=
\frac{
\int_0^t
e^{-\frac{t-s}{\tau_z(t)}}
w(s)z_{\mathrm{write}}(s)\,ds
}{
\int_0^t
e^{-\frac{t-s}{\tau_z(t)}}
w(s)\,ds+\epsilon
}
$$

局部协方差为：

$$
\hat\Sigma_t=
\frac{
\int_0^t
e^{-\frac{t-s}{\tau_\Sigma(t)}}
w(s)
\left(
z_{\mathrm{write}}(s)-\hat z_t
\right)
\left(
z_{\mathrm{write}}(s)-\hat z_t
\right)^\top
ds
}{
\int_0^t
e^{-\frac{t-s}{\tau_\Sigma(t)}}
w(s)\,ds+\epsilon
}
$$

总体中心连续更新：

$$
\begin{aligned}
\frac{d\bar z_t}{dt}

&= \alpha_z(t)
\left(
\hat z_t-\bar z_t
\right)
\end{aligned}
$$

总体协方差连续更新：

$$
\begin{aligned}
\frac{d\bar\Sigma_t}{dt}

&= \alpha_\Sigma(t)
\left(
\hat\Sigma_t-\bar\Sigma_t
\right)
-
\eta_\Sigma\bar\lambda_t
\left(
\bar\Sigma_t-\Sigma_0
\right)
\end{aligned}
$$

其中：

$$
\bar\lambda_t=
\frac{1}{N(t)}
\sum_{i=1}^{N(t)}
\lambda_i(t)
$$

第一项表示新事件流导致的动态正态形状变化。第二项表示记忆库向基础协方差 $\Sigma_0$ 的弱回缩趋势。

当外界短时间输入密度很高，例如旅游、学习新环境、大量新社交输入时：

$$
\hat\Sigma_t\uparrow
\Rightarrow
\bar\Sigma_t\uparrow
$$

于是记忆边界自然扩张。

当这种高输入状态长期持续，并且相关记忆被反复调用时：

$$
\lambda_i(t)\downarrow
\Rightarrow
\bar\lambda_t\downarrow
$$

回缩项减弱：

$$
\eta_\Sigma\bar\lambda_t
\left(
\bar\Sigma_t-\Sigma_0
\right)\downarrow
$$

于是短期扩张逐渐变成新的长期稳态。

---

# 4. 动态遗忘边界

遗忘边界不再由固定 $\theta_{\mathrm{forget}}$ 表示，而由动态半径 $R_t^2$ 和动态协方差 $\bar\Sigma_t$ 共同决定。

有效记忆体积为：

$$
\begin{aligned}
V_{\mathrm{mem}}(t)

&= c_D
R_t^D
|\bar\Sigma_t|^{1/2}
\end{aligned}
$$

其中 $D$ 是 $z$-space 的维度。

定义新异输入密度：

$$
\nu(t)=
\exp
\left(
-\frac{
\max_i \mathrm{sim}\left(x(t),\mu_i(t)\right)
}{
\tau_\nu
}
\right)
$$

当当前输入与已有记忆越不相似：

$$
\max_i\mathrm{sim}\left(x(t),\mu_i(t)\right)\downarrow
\Rightarrow
\nu(t)\uparrow
$$

边界半径连续更新：

$$
\begin{aligned}
\frac{dR_t^2}{dt}

&= \kappa_R\nu(t)
+
\kappa_\Sigma
\mathrm{Tr}
\left(
\bar\Sigma_t^{-1}
\frac{d\bar\Sigma_t}{dt}
\right)
-
\eta_R\bar\lambda_t
\left(
R_t^2-R_0^2
\right)
\end{aligned}
$$

其中第一项表示新异输入推动边界扩张，第二项表示协方差扩大推动边界扩张，第三项表示边界向基础半径 $R_0^2$ 的连续回缩。

稳态条件下：

$$
\frac{dR_t^2}{dt}=0
$$

因此：

$$
\begin{aligned}
R_{\infty}^2

&= R_0^2+
\frac{
\kappa_R\nu_\infty+
\kappa_\Sigma
\mathrm{Tr}
\left(
\bar\Sigma_\infty^{-1}
\dot{\bar\Sigma}_\infty
\right)
}{
\eta_R\bar\lambda_\infty
}
\end{aligned}
$$

如果长期高输入导致 $\bar\lambda_\infty$ 降低，则：

$$
R_\infty^2\uparrow
$$

这对应长期训练或长期高输入环境导致的记忆容量扩展。

---

# 5. 使用层输入与两类信息

使用层在每个时间点向记忆库传入：

$$
x^{(1)}(t)=E_1$o(t)$
$$

$$
x^{(2)}(t)=E_2(o(t),U(t))
$$

联合输入为：

$$
x(t)=
\begin{bmatrix}
x^{(1)}(t)\\
x^{(2)}(t)
\end{bmatrix}
$$

第一类信息：

$$
x^{(1)}(t)\in \mathcal{X}^{(1)}
$$

包括 image、audio、touch、raw sensory、raw proprioception。

第二类信息：

$$
x^{(2)}(t)\in \mathcal{X}^{(2)}
$$

包括 language、action、plan、semantic state、behavior transition。

使用层还传入动态检索数：

$$
K(t)=K_U(t)
$$

其中 $K(t)$ 由当前任务需求、外界不确定性、使用层负载决定。

---

# 6. 局部可变 $K$ 检索机制

检索不是全局 top-k，而是从当前优先检索中心向外扩张的局部检索。

定义查询中心：

$$
\begin{aligned}
c(t)=
\begin{bmatrix}
q_\mu(t)\\
q_\pi(t)\\
q_\chi(t)
\end{bmatrix}

&= Q\left(x^{(1)}(t),x^{(2)}(t),U(t)\right)
\end{aligned}
$$

其中 $q_\mu(t)$ 是当前输入在记忆空间的查询位置，$q_\pi(t)$ 是使用层期望的优先级中心，$q_\chi(t)$ 是使用层期望的清晰度中心。

定义局部检索距离：

$$
d_i^2(t)=
\left(
z_i(t)-c(t)
\right)^\top
\Gamma_t^{-1}
\left(
z_i(t)-c(t)
\right)
$$

其中：

$$
\Gamma_t=
\begin{bmatrix}
\Lambda_{\mu,t} & 0 & 0\\
0 & \sigma_{\pi,t}^2 & 0\\
0 & 0 & \sigma_{\chi,t}^2
\end{bmatrix}
$$

局部检索半径由 $K(t)$ 决定：

$$
r_K^2(t)=
\inf
\left\{
r^2:
\left|
\left\{
i:d_i^2(t)\leq r^2
\right\}
\right|
\geq K(t)
\right\}
$$

检索集合为：

$$
\mathcal{K}(t)=
\left\{
i:d_i^2(t)\leq r_K^2(t)
\right\}
$$

检索概率为局部高斯归一化：

$$
P_i^{\mathrm{ret}}(t)=
\frac{
e^{-\frac{1}{2}d_i^2(t)}
}{
\sum_{j\in\mathcal{K}(t)}
e^{-\frac{1}{2}d_j^2(t)}
},
\quad i\in\mathcal{K}(t)
$$

$$
P_i^{\mathrm{ret}}(t)=0,
\quad i\notin\mathcal{K}(t)
$$

因此调用概率、调用优先级、调用清晰度三者都可以看成联合动态高斯的投影：

$$
z=
\begin{bmatrix}
\mu\\
\pi\\
\chi
\end{bmatrix}
\sim
\mathcal{N}
\left(
\bar z_t,\bar\Sigma_t
\right)
$$

多元高斯的任意投影仍然是高斯，因此：

$$
p_t(\mu),\quad p_t(\pi),\quad p_t(\chi),\quad p_t(a^\top z)
$$

都保持动态正态形式。

---

# 7. 每个时间点的强制写入原则

每个时间点都执行写入算子：

$$
\mathcal{W}_t:
\left(
x^{(1)}(t),
x^{(2)}(t),
\mathcal{K}(t)
\right)
\rightarrow
\mathcal{M}(t+dt)
$$

不存在：

$$
\mathcal{W}_t=0
$$

因为纯 read-only 会导致调用概率分布、优先级分布、清晰度分布在时间上断裂，破坏动态正态连续演化。

定义相似度：

$$
s_i(t)=
\mathrm{sim}\left(x(t),\mu_i(t)\right)
$$

当前局部最相似记忆为：

$$
i^\star(t)=
\arg\max_{i\in\mathcal{K}(t)}s_i(t)
$$

如果：

$$
s_{i^\star}(t)<\tau_{\mathrm{new}}(t)
$$

则当前输入激活一个空白 slot，形成新记忆。

如果：

$$
s_{i^\star}(t)\geq\tau_{\mathrm{new}}(t)
$$

则当前输入写入已有记忆 $M_{i^\star}$。

这里 $\tau_{\mathrm{new}}(t)$ 可以是动态阈值：

$$
\begin{aligned}
\tau_{\mathrm{new}}(t)

&= \tau_0
+
\frac{a_\tau\nu(t)}{b_\tau R_t}
\end{aligned}
$$

当新异输入密度高时，系统更容易新建；当边界已经扩张时，系统对新建的压力下降。

---

# 8. 新记忆生成

当：

$$
s_{i^\star}(t)<\tau_{\mathrm{new}}(t)
$$

选择一个空白 slot：

$$
j^\star=
\arg\min_j b_j(t)
$$

初始化：

$$
\mu_{j^\star}(t)=E_\mu(x(t))
$$

$$
\pi_{j^\star}(t)=q_\pi(t)
$$

$$
\chi_{j^\star}(t)=\chi_0
$$

$$
C_{j^\star}^{(1)}(t)=x^{(1)}(t)
$$

$$
C_{j^\star}^{(2)}(t)=x^{(2)}(t)
$$

$$
\lambda_{j^\star}(t)=\lambda_0
$$

$$
\Sigma_{j^\star}(t)=\Sigma_0
$$

$$
n_{j^\star}(t)=1
$$

slot 激活度连续增长：

$$
\begin{aligned}
\frac{db_{j^\star}(t)}{dt}

&= \kappa_b
\left(
1-b_{j^\star}(t)
\right)
\end{aligned}
$$

这使得新记忆进入总体分布时不是硬跳变，而是通过低通方式逐渐参与动态正态更新。

---

# 9. 已有记忆写入：第一类 replace，第二类 filter+stitch

当：

$$
s_{i^\star}(t)\geq\tau_{\mathrm{new}}(t)
$$

当前输入写入已有记忆 $M_{i^\star}$。

记忆位置更新：

$$
\begin{aligned}
\frac{d\mu_{i^\star}(t)}{dt}

&= \eta_\mu(t)
\left(
E_\mu(x(t))-\mu_{i^\star}(t)
\right)
\end{aligned}
$$

优先级更新：

$$
\begin{aligned}
\frac{d\pi_{i^\star}(t)}{dt}

&= \eta_\pi(t)
\left(
q_\pi(t)-\pi_{i^\star}(t)
\right)
\end{aligned}
$$

清晰度 latent variable 由内容清晰度反推：

$$
\chi_i(t)=
\log
\frac{
q_i(t)
}{
1-q_i(t)+\epsilon
}
$$

---

## 9.1 第一类信息：自然信息的 replace

第一类信息包括：

$$
C_i^{(1)}(t)=
{
\text{image},
\text{audio},
\text{touch},
\text{raw sensory}
}
$$

第一类信息模糊后直接 replace。因为当前输入已经通过相似度检验，所以 replace 不会破坏原本记忆结构。

定义第一类信息清晰度：

$$
q_i^{(1)}(t)=
1-
e^{
-\frac{
\sum_\ell
\left|
c_{i,\ell}^{(1)}(t)
\right|^2
}{
E_i^{(1)}(0)+\epsilon
}
}
$$

定义 replace gate：

$$
g_i^{(1)}(t)=
\sigma
\left(
\frac{s_i(t)-\tau_{\mathrm{new}}(t)}{\epsilon_s}
\right)
\sigma
\left(
\frac{\tau_q^{(1)}-q_i^{(1)}(t)}{\epsilon_q}
\right)
$$

当相似度高且旧自然信息模糊时：

$$
s_i(t)\uparrow,\quad q_i^{(1)}(t)\downarrow
\Rightarrow
g_i^{(1)}(t)\uparrow
$$

第一类信息更新为：

$$
\begin{aligned}
\frac{dC_i^{(1)}(t)}{dt}

&= g_i^{(1)}(t)
\left(
x^{(1)}(t)-C_i^{(1)}(t)
\right)
\end{aligned}
$$

离散形式为：

$$
C_i^{(1)}(t+dt)=
\left(
1-g_i^{(1)}(t)
\right)
C_i^{(1)}(t)
+
g_i^{(1)}(t)
x^{(1)}(t)
$$

---

## 9.2 第二类信息：处理信息的 filter + stitch

第二类信息包括：

$$
C_i^{(2)}(t)=
{
\text{language},
\text{action},
\text{plan},
\text{semantic interpretation},
\text{behavior transition}
}
$$

第二类信息不是自然界直接输入，而是使用层处理后的非自然信息，因此不能简单 replace。它需要保留自身继承关系。

将第二类信息写成片段序列：

$$
C_i^{(2)}(t)=
\left[
y_{i,1}(t),
y_{i,2}(t),
\ldots,
y_{i,L_i(t)}(t)
\right]
$$

每个片段有自己的清晰度：

$$
q_{i,\ell}^{(2)}(t)
$$

定义过滤门：

$$
h_{i,\ell}(t)=
\sigma
\left(
\frac{
q_{i,\ell}^{(2)}(t)-\tau_q^{(2)}
}{
\epsilon_q
}
\right)
$$

高清晰片段保留：

$$
q_{i,\ell}^{(2)}(t)>\tau_q^{(2)}
\Rightarrow
h_{i,\ell}(t)\approx 1
$$

低清晰片段被过滤：

$$
q_{i,\ell}^{(2)}(t)<\tau_q^{(2)}
\Rightarrow
h_{i,\ell}(t)\approx 0
$$

过滤后的第二类记忆为：

$$
\widetilde C_i^{(2)}(t)=
\left[
h_{i,1}(t)y_{i,1}(t),
h_{i,2}(t)y_{i,2}(t),
\ldots,
h_{i,L_i}(t)y_{i,L_i}(t)
\right]
$$

然后拼接新输入片段：

$$
C_i^{(2)}(t+dt)=
\mathrm{Stitch}
\left(
\widetilde C_i^{(2)}(t),
x^{(2)}(t)
\right)
$$

其中：

$$
\begin{aligned}
x^{(2)}(t)

&= \left[
\mathrm{plan}(t)\rightarrow \mathrm{plan}(t+dt),
\mathrm{action}(t)\rightarrow \mathrm{action}(t+dt),
\mathrm{semantic}(t)
\right]
\end{aligned}
$$

因此第二类记忆形成连续继承链：

$$
C_i^{(2)}:
y_{i,1}\rightarrow y_{i,2}\rightarrow\cdots\rightarrow y_{i,L_i}
$$

这对应行为记忆、自我感知、计划变化在时间上的连续更新。

---

# 10. 内容衰减：由可理解性决定，而不是由任务价值决定

记忆内容分解为：

$$
C_i^{(r)}(t)=
\sum_\ell
c_{i,\ell}^{(r)}(t)
\phi_\ell^{(r)}
$$

其中 $r=1$ 表示第一类自然信息，$r=2$ 表示第二类处理信息。

每个成分先经历永恒衰减：

$$
\begin{aligned}
\frac{
dc_{i,\ell}^{(r)}(t)
}{dt}

&= -

\lambda_i(t)
\gamma_{i,\ell}^{(r)}(t)
c_{i,\ell}^{(r)}(t)
+
S_{i,\ell}^{(r)}(t)
\end{aligned}
$$

其中 $S_{i,\ell}^{(r)}(t)$ 是当前写入源项。

衰减调制因子定义为：

$$
\begin{aligned}
\gamma_{i,\ell}^{(r)}(t)

&= e^{
\frac{\beta_r\Omega_{\ell}^{(r)}}{\kappa_r\mathcal{A}_{i,\ell}^{(r)}(t)}
}
\end{aligned}
$$

$\Omega_{\ell}^{(r)}$ 表示该成分的高频性、波动性、细节性。

$\mathcal{A}_{i,\ell}^{(r)}(t)$ 表示该成分对当前记忆系统的可理解性或可同化性，而不是任务价值。

可同化性定义为该成分在已有记忆库中的局部相似支撑：

$$
\mathcal{A}_{i,\ell}^{(r)}(t)=
\mathcal{A}_{0,\ell}^{(r)}
+
\log
\left(
\epsilon+
\sum_j
b_j(t)
e^{
-\frac{
\left|
\frac{\psi_\ell^{(r)}(c_{i,\ell}^{(r)}(t))}{\mu_j(t)}
\right|^2
}{
2\sigma_A^2
}
}
\right)
$$

其中 $\mathcal{A}_{0,\ell}^{(r)}$ 表示基础可保留性。

例如，在早期系统中：

$$
\mathcal{A}_{0,\ell}^{(1)}
$$

对边缘、大色块、响声、粗略触觉、粗略动作较高，对复杂纹理、陌生符号、高频细节较低。

因此：

$$
\mathcal{A}_{i,\ell}^{(r)}(t)\uparrow
\Rightarrow
\gamma_{i,\ell}^{(r)}(t)\downarrow
\Rightarrow
\text{衰减变慢}
$$

$$
\mathcal{A}_{i,\ell}^{(r)}(t)\downarrow
\Rightarrow
\gamma_{i,\ell}^{(r)}(t)\uparrow
\Rightarrow
\text{衰减变快}
$$

这意味着记忆系统不是因为某些信息“有用”才保存它，而是因为某些信息在当前记忆结构中更容易被同化，所以自然保存得更久。

---

# 11. 遗忘因子动力学

记忆先永恒衰减，之后才由调用和写入降低遗忘因子。

调用/写入累计量为：

$$
\begin{aligned}
\frac{dn_i(t)}{dt}

&= P_i^{\mathrm{ret}}(t)
+
P_i^{\mathrm{write}}(t)
\end{aligned}
$$

其中：

$$
P_i^{\mathrm{write}}(t)=
\begin{cases}
1, & i=i^\star(t)\text{ or }i=j^\star(t)\
0, & \text{otherwise}
\end{cases}
$$

遗忘因子更新为：

$$
\begin{aligned}
\frac{d\lambda_i(t)}{dt}

&= -

\beta_\lambda
\frac{
P_i^{\mathrm{ret}}(t)+P_i^{\mathrm{write}}(t)
}{
1+n_i(t)
}
\left(
\lambda_i(t)-\lambda_{\min}
\right)
\end{aligned}
$$

该方程的近似解为：

$$
\lambda_i(t)=
\lambda_{\min}
+
\left(
\lambda_i(0)-\lambda_{\min}
\right)
e^{-\beta_\lambda\ln(1+N_i(t))}
$$

其中：

$$
N_i(t)=
\int_0^t
\left[
P_i^{\mathrm{ret}}(s)+P_i^{\mathrm{write}}(s)
\right]ds
$$

等价于：

$$
\lambda_i(t)=
\lambda_{\min}
+
\left(
\lambda_i(0)-\lambda_{\min}
\right)
(1+N_i(t))^{-\beta_\lambda}
$$

因此重复调用会让遗忘因子进入低斜率平台：

$$
N_i(t)\uparrow
\Rightarrow
\lambda_i(t)\downarrow
\Rightarrow
\frac{d\lambda_i(t)}{dt}\rightarrow 0
$$

但：

$$
\lambda_i(t)>\lambda_{\min}>0
$$

所以记忆永远衰减，只是衰减速度变慢。

---

# 12. 清晰度动力学

第一类信息清晰度：

$$
q_i^{(1)}(t)=
1-
e^{
-\frac{
\sum_\ell
\left|
c_{i,\ell}^{(1)}(t)
\right|^2
}{
E_i^{(1)}(0)+\epsilon
}
}
$$

第二类信息清晰度：

$$
q_i^{(2)}(t)=
1-
e^{
-\frac{
\sum_\ell
\left|
c_{i,\ell}^{(2)}(t)
\right|^2
}{
E_i^{(2)}(0)+\epsilon
}
}
$$

总体清晰度：

$$
q_i(t)=
\omega_1q_i^{(1)}(t)+\omega_2q_i^{(2)}(t)
$$

清晰度 latent variable：

$$
\chi_i(t)=
\log
\frac{
q_i(t)
}{
1-q_i(t)+\epsilon
}
$$

第一类信息中：

$$
q_i^{(1)}(t)\downarrow
\Rightarrow
\text{replace probability}\uparrow
$$

第二类信息中：

$$
q_{i,\ell}^{(2)}(t)\downarrow
\Rightarrow
\text{filter probability}\uparrow
$$

因此第一类信息模糊后主要被相似新输入替换，第二类信息模糊后主要被过滤并保留高清晰继承片段。

---

# 13. 记忆读取对使用层的输出

检索集合：

$$
\mathcal{K}(t)
$$

检索概率：

$$
P_i^{\mathrm{ret}}(t)
$$

返回给使用层的记忆为：

$$
R(t)=
\sum_{i\in\mathcal{K}(t)}
P_i^{\mathrm{ret}}(t)
\mathcal{D}
\left(
M_i(t)
\right)
$$

其中 $\mathcal{D}$ 是记忆解码器。

对于第二类行为/计划记忆，可以显式读取历史转移：

$$
\Delta_i^{(2)}(t)=
y_i(t+dt)-y_i(t)
$$

则 top-k 记忆形成的联合行为倾向为：

$$
\widehat{\Delta}^{(2)}(t)=
\sum_{i\in\mathcal{K}(t)}
P_i^{\mathrm{ret}}(t)
\Delta_i^{(2)}(t)
$$

由于权重来自局部高斯核，相似记忆中的共同部分会增强：

$$
\text{shared signal}\uparrow
$$

不相关部分会因为方向不一致而相互抵消：

$$
\text{unrelated noise}\downarrow
$$

因此该模型暂时不需要额外价值函数。行为指导来自时间流上的相似转移，而不是来自外部 value score。

---

# 14. 完整闭环动力学方程组

整个系统可以压缩为以下闭环：

$$
o(t)
\rightarrow
U(t)
\rightarrow
\left[
x^{(1)}(t),x^{(2)}(t),K(t)
\right]
\rightarrow
\mathcal{M}(t)
\rightarrow
R(t)
\rightarrow
U(t+dt)
$$

记忆库内部的核心方程为：

$$
x(t)=
\begin{bmatrix}
x^{(1)}(t)\\
x^{(2)}(t)
\end{bmatrix}
$$

$$
z_i(t)=
\begin{bmatrix}
\mu_i(t)\\
\pi_i(t)\\
\chi_i(t)
\end{bmatrix}
$$

$$
d_i^2(t)=
\left(
z_i(t)-c(t)
\right)^\top
\Gamma_t^{-1}
\left(
z_i(t)-c(t)
\right)
$$

$$
\mathcal{K}(t)=
\left\{
i:d_i^2(t)\leq r_K^2(t)
\right\}
$$

$$
P_i^{\mathrm{ret}}(t)=
\frac{
e^{-\frac{1}{2}d_i^2(t)}
}{
\sum_{j\in\mathcal{K}(t)}
e^{-\frac{1}{2}d_j^2(t)}
}
$$

$$
i^\star(t)=
\arg\max_{i\in\mathcal{K}(t)}
\mathrm{sim}
\left(
x(t),\mu_i(t)
\right)
$$

$$
s_{i^\star}(t)<\tau_{\mathrm{new}}(t)
\Rightarrow
\text{new memory}
$$

$$
s_{i^\star}(t)\geq\tau_{\mathrm{new}}(t)
\Rightarrow
\text{write to }M_{i^\star}(t)
$$

第一类信息更新：

$$
\begin{aligned}
\frac{dC_i^{(1)}(t)}{dt}

&= g_i^{(1)}(t)
\left(
x^{(1)}(t)-C_i^{(1)}(t)
\right)
\end{aligned}
$$

第二类信息更新：

$$
C_i^{(2)}(t+dt)=
\mathrm{Stitch}
\left(
\mathrm{Filter}
\left(
C_i^{(2)}(t)
\right),
x^{(2)}(t)
\right)
$$

内容衰减：

$$
\begin{aligned}
\frac{
dc_{i,\ell}^{(r)}(t)
}{dt}

&= -

\lambda_i(t)
\gamma_{i,\ell}^{(r)}(t)
c_{i,\ell}^{(r)}(t)
+
S_{i,\ell}^{(r)}(t)
\end{aligned}
$$

衰减调制：

$$
\gamma_{i,\ell}^{(r)}(t)=
e^{
\frac{\beta_r\Omega_{\ell}^{(r)}}{\kappa_r\mathcal{A}_{i,\ell}^{(r)}(t)}
}
$$

遗忘因子更新：

$$
\begin{aligned}
\frac{d\lambda_i(t)}{dt}

&= -

\beta_\lambda
\frac{
P_i^{\mathrm{ret}}(t)+P_i^{\mathrm{write}}(t)
}{
1+n_i(t)
}
\left(
\lambda_i(t)-\lambda_{\min}
\right)
\end{aligned}
$$

调用累计：

$$
\begin{aligned}
\frac{dn_i(t)}{dt}

&= P_i^{\mathrm{ret}}(t)+P_i^{\mathrm{write}}(t)
\end{aligned}
$$

总体中心更新：

$$
\begin{aligned}
\frac{d\bar z_t}{dt}

&= \alpha_z(t)
\left(
\hat z_t-\bar z_t
\right)
\end{aligned}
$$

总体协方差更新：

$$
\begin{aligned}
\frac{d\bar\Sigma_t}{dt}

&= \alpha_\Sigma(t)
\left(
\hat\Sigma_t-\bar\Sigma_t
\right)
-
\eta_\Sigma\bar\lambda_t
\left(
\bar\Sigma_t-\Sigma_0
\right)
\end{aligned}
$$

动态边界更新：

$$
\begin{aligned}
\frac{dR_t^2}{dt}

&= \kappa_R\nu(t)
+
\kappa_\Sigma
\mathrm{Tr}
\left(
\bar\Sigma_t^{-1}
\frac{d\bar\Sigma_t}{dt}
\right)
-
\eta_R\bar\lambda_t
\left(
R_t^2-R_0^2
\right)
\end{aligned}
$$

存活能量：

$$
\mathcal{E}_i(t)=
\left(
z_i(t)-\bar z_t
\right)^\top
\bar\Sigma_t^{-1}
\left(
z_i(t)-\bar z_t
\right)
$$

遗忘判断：

$$
\mathcal{E}_i(t)>R_t^2
\Rightarrow
M_i(t)\rightarrow \Omega_{\mathrm{free}}(t)
$$

存活判断：

$$
\mathcal{E}_i(t)\leq R_t^2
\Rightarrow
M_i(t)\in\mathcal{M}_{\mathrm{active}}(t)
$$

---

# 15. 离散时间实现顺序

为了仿真，可以把连续时间模型离散化。每个时间步执行：

$$
t\rightarrow t+\Delta t
$$

步骤如下。

**Step 1：外界输入与使用层处理**

$$
o_t\rightarrow
x_t^{(1)},x_t^{(2)},K_t
$$

**Step 2：所有记忆先自然衰减**

$$
\begin{aligned}
c_{i,\ell,t}^{(r),-}

&= c_{i,\ell,t}^{(r)}
e^{-\lambda_{i,t}\gamma_{i,\ell,t}^{(r)}\Delta t}
\end{aligned}
$$

**Step 3：局部可变 $K_t$ 检索**

$$
\mathcal{K}_t=
\left\{
i:d_{i,t}^2\leq r_{K,t}^2
\right\}
$$

$$
\begin{aligned}
P_{i,t}^{\mathrm{ret}}

&= \mathrm{softmax}_{i\in\mathcal{K}_t}
\left(
-\frac{1}{2}d_{i,t}^2
\right)
\end{aligned}
$$

**Step 4：判断 new 或写入旧记忆**

$$
i_t^\star=
\arg\max_{i\in\mathcal{K}_t}
\mathrm{sim}(x_t,\mu_{i,t})
$$

若：

$$
s_{i_t^\star,t}<\tau_{\mathrm{new},t}
$$

则激活空白 slot，生成新记忆。

若：

$$
s_{i_t^\star,t}\geq\tau_{\mathrm{new},t}
$$

则写入旧记忆。

**Step 5：第一类信息 replace**

$$
\begin{aligned}
C_{i,t+\Delta t}^{(1)}

&= (1-g_{i,t}^{(1)})C_{i,t}^{(1),-}
+
g_{i,t}^{(1)}x_t^{(1)}
\end{aligned}
$$

**Step 6：第二类信息 filter + stitch**

$$
\begin{aligned}
C_{i,t+\Delta t}^{(2)}

&= \mathrm{Stitch}
\left(
\mathrm{Filter}
\left(
C_{i,t}^{(2),-}
\right),
x_t^{(2)}
\right)
\end{aligned}
$$

**Step 7：更新遗忘因子**

$$
\begin{aligned}
\lambda_{i,t+\Delta t}

&= \lambda_{\min}
+
\left(
\lambda_{i,t}-\lambda_{\min}
\right)
e^{
-\beta_\lambda
\frac{
P_{i,t}^{\mathrm{ret}}+P_{i,t}^{\mathrm{write}}
}{
1+n_{i,t}
}
\Delta t
}
\end{aligned}
$$

**Step 8：更新累计调用量**

$$
\begin{aligned}
n_{i,t+\Delta t}

&= n_{i,t}
+
\left(
P_{i,t}^{\mathrm{ret}}
+
P_{i,t}^{\mathrm{write}}
\right)
\Delta t
\end{aligned}
$$

**Step 9：更新整体动态正态中心与协方差**

$$
\begin{aligned}
\bar z_{t+\Delta t}

&= \bar z_t
+
\alpha_z
\left(
\hat z_t-\bar z_t
\right)
\Delta t
\end{aligned}
$$

$$
\begin{aligned}
\bar\Sigma_{t+\Delta t}

&= \bar\Sigma_t
+
\left[
\alpha_\Sigma
\left(
\hat\Sigma_t-\bar\Sigma_t
\right)
-
\eta_\Sigma\bar\lambda_t
\left(
\bar\Sigma_t-\Sigma_0
\right)
\right]\Delta t
\end{aligned}
$$

**Step 10：更新动态边界**

$$
\begin{aligned}
R_{t+\Delta t}^2

&= R_t^2
+
\left[
\kappa_R\nu_t
+
\kappa_\Sigma
\mathrm{Tr}
\left(
\bar\Sigma_t^{-1}
\frac{\bar\Sigma_{t+\Delta t}-\bar\Sigma_t}{\Delta t}
\right)
-
\eta_R\bar\lambda_t
\left(
R_t^2-R_0^2
\right)
\right]
\Delta t
\end{aligned}
$$

**Step 11：遗忘与 slot 释放**

$$
\begin{aligned}
\mathcal{E}_{i,t+\Delta t}

&= \left(
z_{i,t+\Delta t}-\bar z_{t+\Delta t}
\right)^\top
\bar\Sigma_{t+\Delta t}^{-1}
\left(
z_{i,t+\Delta t}-\bar z_{t+\Delta t}
\right)
\end{aligned}
$$

若：

$$
\mathcal{E}_{i,t+\Delta t}>R_{t+\Delta t}^2
$$

则：

$$
M_i\rightarrow \Omega_{\mathrm{free}}
$$

---

# 16. 最小可验证假设

这个模型可以拆成以下几个可验证假设。

**假设 1：动态边界扩张**

高新异输入密度会导致：

$$
\nu(t)\uparrow
\Rightarrow
R_t^2\uparrow,\quad
|\bar\Sigma_t|\uparrow
$$

表现为短时间记忆容量扩张。

**假设 2：长期高输入形成新稳态**

如果高输入状态持续，并且记忆被反复调用：

$$
\lambda_i(t)\downarrow
\Rightarrow
\bar\lambda_t\downarrow
\Rightarrow
R_\infty^2\uparrow
$$

表现为长期记忆容量和记忆稳定性提升。

**假设 3：局部检索产生高斯调用概率**

局部 top-$K(t)$ 检索产生：

$$
P_i^{\mathrm{ret}}(t)
\propto
e^{-\frac{1}{2}d_i^2(t)}
$$

因此调用概率、调用优先级、调用清晰度都表现为动态高斯投影。

**假设 4：第一类信息模糊后 replace**

当自然信息清晰度降低但相似度足够高：

$$
q_i^{(1)}(t)\downarrow,\quad s_i(t)\uparrow
\Rightarrow
g_i^{(1)}(t)\uparrow
$$

表现为相似自然观测替代模糊旧观测。

**假设 5：第二类信息 filter + stitch 形成继承链**

第二类信息不直接 replace，而是：

$$
C_i^{(2)}(t+dt)=
\mathrm{Stitch}
\left(
\mathrm{Filter}
\left(
C_i^{(2)}(t)
\right),
x^{(2)}(t)
\right)
$$

表现为语言、动作、计划、自我感知的连续继承。

**假设 6：可理解性决定保留，而不是任务价值决定保留**

内容衰减由：

$$
\gamma_{i,\ell}^{(r)}(t)=
e^{
\frac{\beta_r\Omega_{\ell}^{(r)}}{\kappa_r\mathcal{A}_{i,\ell}^{(r)}(t)}
}
$$

决定，其中 $\mathcal{A}_{i,\ell}^{(r)}(t)$ 是记忆系统内部的可同化性，而不是外部任务价值。

**假设 7：重复调用导致遗忘因子平台化**

$$
\lambda_i(t)=
\lambda_{\min}
+
\left(
\lambda_i(0)-\lambda_{\min}
\right)
(1+N_i(t))^{-\beta_\lambda}
$$

表现为熟悉记忆不会永生，但衰减速度显著降低。

---

# 17. 最终压缩表达

整个模型可以压缩成一句数学表达：

$$
\begin{aligned}

\mathcal{M}(t)

&= \alpha_t
\left[
\mathcal{N}
\left(
z;\bar z_t,\bar\Sigma_t
\right)
\right]_{\mathcal{E}_t(z)\leq R_t^2}
+
(1-\alpha_t)
U\left(
\Omega_{\mathrm{free}}(t)
\right)

\end{aligned}
$$

其中：

$$
z=
\begin{bmatrix}
\mu\\
\pi\\
\chi
\end{bmatrix}
$$

并由以下闭环动力学控制：

$$
\begin{aligned}

\frac{d\bar z_t}{dt}

&= \alpha_z(t)
\left(
\hat z_t-\bar z_t
\right)

\end{aligned}
$$

$$
\begin{aligned}

\frac{d\bar\Sigma_t}{dt}

&= \alpha_\Sigma(t)
\left(
\hat\Sigma_t-\bar\Sigma_t
\right)
-
\eta_\Sigma\bar\lambda_t
\left(
\bar\Sigma_t-\Sigma_0
\right)

\end{aligned}
$$

$$
\begin{aligned}

\frac{dR_t^2}{dt}

&= \kappa_R\nu(t)
+
\kappa_\Sigma
\mathrm{Tr}
\left(
\bar\Sigma_t^{-1}
\frac{d\bar\Sigma_t}{dt}
\right)
-
\eta_R\bar\lambda_t
\left(
R_t^2-R_0^2
\right)

\end{aligned}
$$

$$
\begin{aligned}

\frac{d\lambda_i(t)}{dt}

&= -

\beta_\lambda
\frac{
P_i^{\mathrm{ret}}(t)+P_i^{\mathrm{write}}(t)
}{
1+n_i(t)
}
\left(
\lambda_i(t)-\lambda_{\min}
\right)

\end{aligned}
$$

$$
\begin{aligned}

\frac{
dc_{i,\ell}^{(r)}(t)
}{dt}

&= -

\lambda_i(t)
e^{
\frac{\beta_r\Omega_{\ell}^{(r)}}{\kappa_r\mathcal{A}_{i,\ell}^{(r)}(t)}
}
c_{i,\ell}^{(r)}(t)
+
S_{i,\ell}^{(r)}(t)

\end{aligned}
$$

$$

P_i^{\mathrm{ret}}(t)=
\frac{
e^{-\frac{1}{2}d_i^2(t)}
}{
\sum_{j\in\mathcal{K}(t)}
e^{-\frac{1}{2}d_j^2(t)}
}

$$

这组方程构成了当前版本的完整闭环：**连续外界输入进入使用层，使用层每时刻向记忆库传入两类信息和动态 $K(t)$，记忆库进行局部高斯检索、连续写入、第一类 replace、第二类 filter+stitch、指数衰减、遗忘因子平台化、动态边界更新，并通过弱高斯趋向保持整体分布稳定。**


# 补充：从初始化记忆库到成熟记忆库的发育先验与学习动力学

你说得对。前面的闭环模型已经描述了一个成熟 mem 系统如何运作，但还缺少一个非常关键的部分：

**记忆库不是一开始就能稳定存储复杂信息。它必须先能保留最基础、最容易同化的感官结构，然后在这些基础结构之上，通过连续输入、相似检索、第二类信息回传、跨模态呼应，逐渐获得存储复杂记忆的能力。**

因此完整模型需要加入一个**发育先验 developmental prior**。这个先验不是硬约束，不是规定系统“只能先学什么、后学什么”，而是一个软动力学机制：

$$
\text{更容易理解的信息} \Rightarrow \text{更低有效衰减} \Rightarrow \text{更容易长期保留}
$$

$$
\text{已有基础记忆越丰富} \Rightarrow \text{复杂信息越容易被同化} \Rightarrow \text{复杂记忆逐渐稳定}
$$

---

# 1. 记忆内容的层级分解

将每条记忆的内容从单层表示改成多层表示：

$$
\begin{aligned}
C_i^{(r)}(t)

&= \sum_{\ell=0}^{L}
\sum_{a\in\mathcal{B}_\ell^{(r)}}
c_{i,a}^{(r,\ell)}(t)
\phi_a^{(r,\ell)}
\end{aligned}
$$

其中：

$$
r=1
$$

表示第一类自然信息，例如 image、audio、touch、raw sensory。

$$
r=2
$$

表示第二类处理信息，例如 language、action、plan、semantic interpretation、behavior transition。

$$
\ell=0,1,\ldots,L
$$

表示信息复杂度层级。

其中：

$$
\ell=0
$$

是最基础层，例如边缘、大色块、响声、粗略触觉、粗略身体运动。

$$
\ell=1
$$

可以表示简单形状、局部物体结构、简单声音模式、粗略动作片段。

$$
\ell=2
$$

可以表示物体、场景、简单语言符号、简单计划片段。

$$
\ell\geq 3
$$

可以表示抽象语义、复杂故事、精细动作、长期计划、自我行为连续性等。

这里的重点是：**复杂度层级不是任务价值层级，而是记忆系统的理解难度层级。**

也就是说，系统不是因为某些信息“有用”才保留，而是因为某些信息在当前发育阶段更容易被同化，所以自然保留得更久。

---

# 2. 初始化先验：基础信息天然更容易保留

初始化时，记忆库具有一个基础可同化性先验：

$$
\mathcal{A}_{0,a}^{(r,\ell)}
$$

其中 $\mathcal{A}_{0,a}^{(r,\ell)}$ 表示第 $r$ 类信息、第 $\ell$ 层、第 $a$ 个成分的基础可保留性。

核心假设是：

$$
\mathcal{A}_{0,a}^{(r,0)}

>

\mathcal{A}_{0,a}^{(r,1)}

>

\cdots

>

\mathcal{A}_{0,a}^{(r,L)}
$$

可以写成一个连续衰减形式：

$$
\begin{aligned}
\mathcal{A}_{0,a}^{(r,\ell)}

&= \mathcal{A}_{\max}^{(r)}
e^{-\rho_r \ell}
+
\epsilon_{a}^{(r,\ell)}
\end{aligned}
$$

其中 $\rho_r>0$，$\epsilon_a^{(r,\ell)}$ 表示不同信息成分自身的基础差异。

这表示系统刚开始时，最容易稳定保存的是：

$$
\ell=0
$$

层的信息。

例如：

$$
\text{edge},\quad
\text{large color block},\quad
\text{loud sound},\quad
\text{rough touch},\quad
\text{coarse action}
$$

这些信息不是因为“任务有用”才被保留，而是因为它们对早期记忆系统来说更容易形成稳定表征。

---

# 3. 层级成熟度变量

定义每个层级的成熟度变量：

$$
g_\ell(t)\in[0,1]
$$

其中 $g_\ell(t)$ 表示记忆库在时间 $t$ 对第 $\ell$ 层信息的可同化能力。

初始化时：

$$
g_0(0)\approx 1
$$

$$
g_\ell(0)\approx 0,\quad \ell\geq 1
$$

也就是说，基础层一开始就有较高可保留性，而复杂层一开始几乎无法稳定存储。

为了保证成长过程连续，而不是跳变，令：

$$
g_\ell(t)=\sigma(h_\ell(t))
$$

$$
\sigma(h)=\frac{1}{1+e^{-h}}
$$

其中 $h_\ell(t)$ 是未归一化的层级成熟度。

对于基础层：

$$
\begin{aligned}
\frac{dh_0(t)}{dt}

&= \eta_0
\left(
1-g_0(t)
\right)
\end{aligned}
$$

对于高层：

$$
\begin{aligned}
\frac{dh_\ell(t)}{dt}

&= \eta_\ell
\left[
\mathcal{S}_{\ell-1}(t)
+
\frac{\mathcal{X}_{\ell}(t)}{h_\ell(t)}
\right],
\quad \ell\geq 1
\end{aligned}
$$

这里：

$$
\mathcal{S}_{\ell-1}(t)
$$

表示低一层稳定记忆对当前层的支撑。

$$
\mathcal{X}_{\ell}(t)
$$

表示跨模态第二类信息回传对当前层的支撑。

所以高层记忆成熟的条件不是外部任务奖励，而是：

$$
\text{低层稳定基础}+\text{跨模态理解回传}
$$

---

# 4. 层级稳定支撑量

定义第 $\ell$ 层的稳定记忆质量：

$$
\begin{aligned}
\mathcal{S}_{\ell}(t)

&= \frac{
\sum_i
b_i(t)
q_i(t)
\mathbf{1}_{\ell}
\left(M_i(t)\right)
e^{-\frac{1}{2}\mathcal{E}_i(t)}
}{
\sum_i
b_i(t)
\mathbf{1}_{\ell}
\left(M_i(t)\right)
+\epsilon
}
\end{aligned}
$$

其中：

$$
b_i(t)
$$

是 slot 激活度。

$$
q_i(t)
$$

是该记忆的清晰度。

$$
\mathcal{E}_i(t)
$$

是该记忆在动态高斯存活体内的能量距离。

$$
\mathbf{1}_{\ell}\left(M_i(t)\right)
$$

表示该记忆是否包含第 $\ell$ 层成分。

直观上：

$$
\mathcal{S}_{\ell}(t)\uparrow
$$

意味着第 $\ell$ 层已经有足够多稳定、清晰、位于分布中心附近的记忆。

于是下一层的成熟度会增加：

$$
\mathcal{S}_{\ell}(t)\uparrow
\Rightarrow
g_{\ell+1}(t)\uparrow
$$

这就是“先有基本记忆，再在基本理解上建立复杂 mem”的数学表达。

---

# 5. 跨模态第二类信息回传

第二类信息的作用不是提供任务价值，而是提供**解释性连接**。

例如，人最开始看到一个字时，它只是视觉符号；后来使用层学会了这个字的读音、含义、故事、动作关联，于是这个视觉符号不再只是图形，而是能被深层语义记忆支撑。

定义第一类和第二类信息之间的跨模态关联矩阵：

$$
W_{12}^{(\ell)}(t)
$$

它表示第 $\ell$ 层第一类自然信息和第二类处理信息之间的对应关系。

连续更新为：

$$
\begin{aligned}
\frac{dW_{12}^{(\ell)}(t)}{dt}

&= \eta_{12}
P_{\mathrm{co}}^{(\ell)}(t)
\psi^{(1,\ell)}(x^{(1)}(t))
\frac{\psi^{(2,\ell)}(x^{(2)}(t))^\top}{\rho_{12}\bar\lambda_t}
W_{12}^{(\ell)}(t)
\end{aligned}
$$

其中：

$$
\psi^{(1,\ell)}(x^{(1)}(t))
$$

是第一类信息在第 $\ell$ 层的表示。

$$
\psi^{(2,\ell)}(x^{(2)}(t))
$$

是第二类信息在第 $\ell$ 层的表示。

$$
P_{\mathrm{co}}^{(\ell)}(t)
$$

表示两类信息在当前时间点共同出现并被同一局部记忆簇检索到的概率。

可以定义为：

$$
\begin{aligned}
P_{\mathrm{co}}^{(\ell)}(t)

&= \sum_{i\in\mathcal{K}(t)}
P_i^{\mathrm{ret}}(t)
e^{
-\frac{
\left|
\frac{\psi^{(1,\ell)}(x^{(1)}(t))}{\psi_i^{(1,\ell)}}
\right|^2
}{
2\sigma_{1,\ell}^2
}
}
e^{
-\frac{
\left|
\frac{\psi^{(2,\ell)}(x^{(2)}(t))}{\psi_i^{(2,\ell)}}
\right|^2
}{
2\sigma_{2,\ell}^2
}
}
\end{aligned}
$$

跨模态支撑量定义为：

$$
\begin{aligned}
\mathcal{X}_{\ell}(t)

&= \left[
\psi^{(1,\ell)}(x^{(1)}(t))
\right]^\top
W_{12}^{(\ell)}(t)
\psi^{(2,\ell)}(x^{(2)}(t))
\end{aligned}
$$

如果视觉信息、语言信息、动作信息经常在相似上下文中共同出现，则：

$$
W_{12}^{(\ell)}(t)\uparrow
\Rightarrow
\mathcal{X}_{\ell}(t)\uparrow
\Rightarrow
g_{\ell}(t)\uparrow
$$

这表达了从“不认识”到“认识”的过程：

$$
\text{raw visual pattern}
\rightarrow
\text{repeated co-occurrence}
\rightarrow
\text{cross-modal association}
\rightarrow
\text{semantic memory}
\rightarrow
\text{stable high-level mem}
$$

---

# 6. 可同化性函数的完整形式

之前的模型里，内容衰减由：

$$
\begin{aligned}
\gamma_{i,a}^{(r,\ell)}(t)

&= e^{
\frac{\beta_r\Omega_a^{(r,\ell)}}{\kappa_r\mathcal{A}_{i,a}^{(r,\ell)}(t)}
}
\end{aligned}
$$

控制。

现在需要把发育先验写进 $\mathcal{A}_{i,a}^{(r,\ell)}(t)$。

完整可同化性定义为：

$$
\begin{aligned}
\mathcal{A}_{i,a}^{(r,\ell)}(t)

&= \mathcal{A}_{0,a}^{(r,\ell)}
+
\alpha_g\log\left(\epsilon+g_\ell(t)\right)
+
\alpha_L\mathcal{L}_{i,a}^{(r,\ell)}(t)
+
\alpha_B\mathcal{B}_{i,a}^{(r,\ell)}(t)
+
\alpha_X\mathcal{X}_{i,a}^{(r,\ell)}(t)
\end{aligned}
$$

其中：

$$
\mathcal{A}_{0,a}^{(r,\ell)}
$$

是基础可保留性。

$$
g_\ell(t)
$$

是第 $\ell$ 层的成熟度。

$$
\mathcal{L}_{i,a}^{(r,\ell)}(t)
$$

是同层局部相似记忆支撑。

$$
\mathcal{B}_{i,a}^{(r,\ell)}(t)
$$

是低层基础记忆支撑。

$$
\mathcal{X}_{i,a}^{(r,\ell)}(t)
$$

是跨模态第二类信息回传支撑。

这四个因素共同决定一个信息成分是否“容易被当前记忆系统理解”。

---

## 6.1 同层局部支撑

同层局部支撑定义为：

$$
\begin{aligned}
\mathcal{L}_{i,a}^{(r,\ell)}(t)

&= \log
\left(
\epsilon+
\sum_j
b_j(t)
e^{
-\frac{
\left|
\frac{\psi_a^{(r,\ell)}(x^{(r)}(t))}{\psi_{j}^{(r,\ell)}}
\right|^2
}{
2\sigma_{\ell}^2
}
}
\right)
\end{aligned}
$$

如果当前信息和已有同层记忆相似，则：

$$
\mathcal{L}_{i,a}^{(r,\ell)}(t)\uparrow
\Rightarrow
\mathcal{A}_{i,a}^{(r,\ell)}(t)\uparrow
\Rightarrow
\gamma_{i,a}^{(r,\ell)}(t)\downarrow
$$

也就是衰减变慢。

---

## 6.2 低层基础支撑

复杂记忆需要低层结构支撑。定义：

$$
\begin{aligned}
\mathcal{B}_{i,a}^{(r,\ell)}(t)

&= \sum_{m<\ell}
\omega_{\ell m}
\mathcal{S}_{m}(t)
e^{
-\frac{
d_{\mathrm{parent}}^2
\left(
\psi_a^{(r,\ell)},
\mathcal{P}_{m}
\right)
}{
2\sigma_B^2
}
}
\end{aligned}
$$

其中：

$$
\mathcal{P}_{m}
$$

表示第 $m$ 层已经稳定存在的基础记忆结构集合。

如果一个复杂信息可以被低层基础结构解释，则：

$$
\mathcal{B}_{i,a}^{(r,\ell)}(t)\uparrow
$$

例如，一个复杂物体的视觉记忆如果可以由边缘、色块、形状、局部结构支撑，它就更容易稳定。

如果完全无法被已有基础结构支撑，则：

$$
\mathcal{B}_{i,a}^{(r,\ell)}(t)\downarrow
$$

它就会快速衰减。

---

## 6.3 跨模态支撑

跨模态支撑定义为：

$$
\begin{aligned}
\mathcal{X}_{i,a}^{(r,\ell)}(t)

&= \left[
\psi_a^{(r,\ell)}(x^{(r)}(t))
\right]^\top
W_{r\bar r}^{(\ell)}(t)
\psi^{(\bar r,\ell)}(x^{(\bar r)}(t))
\end{aligned}
$$

其中 $\bar r\neq r$。

对于视觉—语言关系：

$$
r=1,\quad \bar r=2
$$

如果视觉符号和语言语义之间已经形成关联，则：

$$
\mathcal{X}_{i,a}^{(1,\ell)}(t)\uparrow
$$

视觉信息就不再只是视觉图形，而可以被语义系统支撑。

对于动作—语言关系：

$$
\mathcal{X}_{i,a}^{(2,\ell)}(t)\uparrow
$$

动作片段就可以被计划、意图、语言描述支撑。

---

# 7. 发育先验进入内容衰减方程

内容成分的连续时间动力学为：

$$
\begin{aligned}
\frac{
dc_{i,a}^{(r,\ell)}(t)
}{dt}

&= -

\lambda_i(t)
e^{
\frac{\beta_r\Omega_a^{(r,\ell)}}{\kappa_r\mathcal{A}_{i,a}^{(r,\ell)}(t)}
}
c_{i,a}^{(r,\ell)}(t)
+
S_{i,a}^{(r,\ell)}(t)
\end{aligned}
$$

其中：

$$
S_{i,a}^{(r,\ell)}(t)
$$

是当前时间点写入源项。

注意，这里不是说复杂信息不能写入。每个时间点仍然必须写入：

$$
S_{i,a}^{(r,\ell)}(t)\neq 0
$$

但如果当前系统还不能理解这个复杂成分，则：

$$
g_\ell(t)\downarrow,\quad
\mathcal{L}_{i,a}^{(r,\ell)}(t)\downarrow,\quad
\mathcal{B}_{i,a}^{(r,\ell)}(t)\downarrow,\quad
\mathcal{X}_{i,a}^{(r,\ell)}(t)\downarrow
$$

于是：

$$
\mathcal{A}_{i,a}^{(r,\ell)}(t)\downarrow
$$

$$
\gamma_{i,a}^{(r,\ell)}(t)\uparrow
$$

$$
c_{i,a}^{(r,\ell)}(t)\rightarrow 0
$$

也就是说，复杂信息被写入了，但无法稳定保留。

这正是软约束：

$$
\text{not forbidden, but unstable}
$$

而不是硬约束：

$$
\text{not allowed}
$$

---

# 8. 从初始化到成熟的学习动力学

现在可以把成长过程写成一个层级递推系统。

初始化状态：

$$
g_0(0)\approx 1
$$

$$
g_{\ell}(0)\approx 0,\quad \ell\geq 1
$$

$$
W_{12}^{(\ell)}(0)\approx 0
$$

$$
\mathcal{S}_{0}(0)>\mathcal{S}_{1}(0)>\cdots>\mathcal{S}_{L}(0)
$$

早期只有低层信息能稳定存活：

$$
\ell=0:
\quad
\mathcal{A}_{i,a}^{(r,0)}(t)\text{ high}
\Rightarrow
\gamma_{i,a}^{(r,0)}(t)\text{ low}
$$

$$
\ell>0:
\quad
\mathcal{A}_{i,a}^{(r,\ell)}(t)\text{ low}
\Rightarrow
\gamma_{i,a}^{(r,\ell)}(t)\text{ high}
$$

因此：

$$
c_{i,a}^{(r,0)}(t)
\text{ survives}
$$

$$
c_{i,a}^{(r,\ell)}(t)
\rightarrow 0,\quad \ell>0
$$

随着外界输入连续到来，低层记忆稳定质量增加：

$$
\mathcal{S}_0(t)\uparrow
$$

于是：

$$
\begin{aligned}
\frac{dh_1(t)}{dt}

&= \eta_1
\left[
\mathcal{S}_0(t)+\mathcal{X}_1(t)-h_1(t)
\right]
\end{aligned}
$$

$$
g_1(t)=\sigma(h_1(t))\uparrow
$$

当 $g_1(t)$ 上升后，第 1 层信息衰减减慢：

$$
g_1(t)\uparrow
\Rightarrow
\mathcal{A}^{(r,1)}(t)\uparrow
\Rightarrow
\gamma^{(r,1)}(t)\downarrow
$$

于是第 1 层记忆开始稳定：

$$
\mathcal{S}_1(t)\uparrow
$$

然后推动第 2 层成熟：

$$
\mathcal{S}_1(t)\uparrow
\Rightarrow
g_2(t)\uparrow
$$

如此递推：

$$
\mathcal{S}_{\ell-1}(t)\uparrow
\Rightarrow
g_\ell(t)\uparrow
\Rightarrow
\gamma^{(r,\ell)}(t)\downarrow
\Rightarrow
\mathcal{S}_{\ell}(t)\uparrow
\Rightarrow
g_{\ell+1}(t)\uparrow
$$

这就是从基本感官记忆到复杂语义/动作/自我记忆的成长动力学。

---

# 9. 成熟状态的数学定义

一个成熟记忆库不是所有记忆都不衰减，而是满足以下稳态条件。

层级成熟度稳定：

$$
\frac{dg_\ell(t)}{dt}\approx 0
$$

即：

$$
\begin{aligned}
g_\ell^\star

&= \sigma
\left(
\mathcal{S}_{\ell-1}^\star+
\mathcal{X}_{\ell}^\star
\right)
\end{aligned}
$$

跨模态关联稳定：

$$
\frac{dW_{12}^{(\ell)}(t)}{dt}\approx 0
$$

即：

$$
W_{12}^{(\ell)\star}
\approx
\frac{
\eta_{12}
P_{\mathrm{co}}^{(\ell)\star}
\psi^{(1,\ell)}
\psi^{(2,\ell)\top}
}{
\rho_{12}\bar\lambda^\star
}
$$

层级稳定质量稳定：

$$
\frac{d\mathcal{S}_{\ell}(t)}{dt}\approx 0
$$

动态高斯形状稳定：

$$
\frac{d\bar z_t}{dt}\approx 0
$$

$$
\frac{d\bar\Sigma_t}{dt}\approx 0
$$

动态边界稳定：

$$
\frac{dR_t^2}{dt}\approx 0
$$

但成熟状态不是静止状态，而是动态稳态：

$$
\mathcal{M}(t)\neq \mathcal{M}(t+\Delta t)
$$

但：

$$
p_{\mathcal{M},t}(z)
\approx
p_{\mathcal{M},t+\Delta t}(z)
$$

也就是说，单条记忆仍然在衰减、替换、拼接、遗忘，但整体结构维持稳定。

---

# 10. 发育软约束写成训练目标

如果将这个 mem 模块用于优化训练，可以把发育先验写成软约束项，而不是硬规则。

总目标可以写成：

$$
\begin{aligned}
\mathcal{L}_{\mathrm{total}}

&= \mathcal{L}_{\mathrm{mem}}
+
\lambda_G\mathcal{L}_{\mathrm{gauss}}
+
\lambda_C\mathcal{L}_{\mathrm{cont}}
+
\lambda_D\mathcal{L}_{\mathrm{dev}}
+
\lambda_S\mathcal{L}_{\mathrm{scaffold}}
+
\lambda_X\mathcal{L}_{\mathrm{cross}}
\end{aligned}
$$

其中 $\mathcal{L}_{\mathrm{mem}}$ 是基础记忆读写损失，可以根据具体任务定义，例如重构、检索一致性、未来状态预测等。其他项是结构软约束。

---

## 10.1 弱高斯趋向约束

$$
\begin{aligned}
\mathcal{L}_{\mathrm{gauss}}

&= D_{\mathrm{KL}}
\left(
\hat p_{\mathcal{M},t}(z)
;
\middle|
;
\mathcal{N}
\left(
\bar z_t,\bar\Sigma_t
\right)
\right)
\end{aligned}
$$

这里不是强制所有点严格高斯，而是让整体统计形状弱趋向动态高斯。

---

## 10.2 连续性约束

为了避免跳变：

$$
\begin{aligned}
\mathcal{L}_{\mathrm{cont}}

&= \left|
\bar z_{t+\Delta t}-\bar z_t
\right|^2
+
\left|
\bar\Sigma_{t+\Delta t}-\bar\Sigma_t
\right|_F^2
+
\left(
R_{t+\Delta t}^2-R_t^2
\right)^2
+
\sum_\ell
\left(
g_\ell(t+\Delta t)-g_\ell(t)
\right)^2
\end{aligned}
$$

这个项保证记忆分布、边界、成熟度都连续变化，不出现动态不连续。

---

## 10.3 发育顺序软约束

高层成熟度不应该长期超过低层成熟度太多。用 soft hinge 表示：

$$
\begin{aligned}
\mathcal{L}_{\mathrm{dev}}

&= \sum_{\ell=1}^{L}
\left[
g_\ell(t)-g_{\ell-1}(t)-\delta_g
\right]_+^2
\end{aligned}
$$

其中：

$$
[x]_+=\max(x,0)
$$

$\delta_g$ 允许高层有一定提前探索空间，所以这不是硬顺序，而是软约束。

这表达：

$$
g_\ell(t)\lesssim g_{\ell-1}(t)
$$

但不禁止高层提前尝试存储。

---

## 10.4 复杂记忆的低层支撑约束

复杂记忆如果缺少低层支撑，会更不稳定。对应软约束为：

$$
\begin{aligned}
\mathcal{L}_{\mathrm{scaffold}}

&= \sum_{i}
\sum_{\ell=1}^{L}
\left|
c_i^{(r,\ell)}(t)
\right|^2
e^{-\mathcal{B}_{i}^{(r,\ell)}(t)}
\end{aligned}
$$

如果某条复杂记忆强度很高，但低层支撑 $\mathcal{B}_{i}^{(r,\ell)}(t)$ 很低，则该项变大。

这不是禁止复杂记忆，而是鼓励复杂记忆建立在可同化的基础结构上。

---

## 10.5 跨模态一致性约束

第一类自然信息和第二类处理信息应该在反复共同出现后形成稳定对应：

$$
\begin{aligned}
\mathcal{L}_{\mathrm{cross}}

&= \sum_{\ell}
\left|
\frac{\psi^{(1,\ell)}(x^{(1)}(t))}{W_{21}^{(\ell)}(t)}
\psi^{(2,\ell)}(x^{(2)}(t))
\right|^2
P_{\mathrm{co}}^{(\ell)}(t)
\end{aligned}
$$

这个项表达：

$$
\text{视觉/听觉/触觉}
\leftrightarrow
\text{语言/动作/计划/语义}
$$

之间的逐渐耦合。

例如，看到一个字、听到它的读音、知道它的含义、在语境中使用它，这些信息反复共同出现后，视觉符号就获得了第二类语义支撑。

---

# 11. 发育版完整闭环方程

加入发育先验后，完整闭环可以写成：

$$
o(t)
\rightarrow
U(t)
\rightarrow
\left[
x^{(1)}(t),x^{(2)}(t),K(t)
\right]
\rightarrow
\mathcal{M}(t)
\rightarrow
R(t)
\rightarrow
U(t+\Delta t)
$$

记忆库内部包含以下动力学。

单条记忆状态：

$$
M_i(t)=
\left\{
z_i(t),
C_i^{(1)}(t),
C_i^{(2)}(t),
\lambda_i(t),
\Sigma_i(t),
n_i(t),
b_i(t)
\right\}
$$

联合状态：

$$
z_i(t)=
\begin{bmatrix}
\mu_i(t)\\
\pi_i(t)\\
\chi_i(t)
\end{bmatrix}
$$

动态高斯趋向：

$$
p_{\mathcal{M},t}(z)
\approx
\alpha_t
\left[
\mathcal{N}
\left(
z;\bar z_t,\bar\Sigma_t
\right)
\right]_{\mathcal{E}_t(z)\leq R_t^2}
+
(1-\alpha_t)
U\left(
\Omega_{\mathrm{free}}(t)
\right)
$$

存活能量：

$$
\mathcal{E}_i(t)=
\left(
z_i(t)-\bar z_t
\right)^\top
\bar\Sigma_t^{-1}
\left(
z_i(t)-\bar z_t
\right)
$$

存活条件：

$$
\mathcal{E}_i(t)\leq R_t^2
$$

遗忘条件：

$$
\mathcal{E}_i(t)>R_t^2
$$

局部检索：

$$
d_i^2(t)=
\left(
z_i(t)-c(t)
\right)^\top
\Gamma_t^{-1}
\left(
z_i(t)-c(t)
\right)
$$

$$
\mathcal{K}(t)=
\left\{
i:d_i^2(t)\leq r_K^2(t)
\right\}
$$

$$
P_i^{\mathrm{ret}}(t)=
\frac{
e^{-\frac{1}{2}d_i^2(t)}
}{
\sum_{j\in\mathcal{K}(t)}
e^{-\frac{1}{2}d_j^2(t)}
}
$$

层级内容：

$$
\begin{aligned}
C_i^{(r)}(t)

&= \sum_{\ell=0}^{L}
\sum_{a\in\mathcal{B}_\ell^{(r)}}
c_{i,a}^{(r,\ell)}(t)
\phi_a^{(r,\ell)}
\end{aligned}
$$

层级成熟度：

$$
g_\ell(t)=\sigma(h_\ell(t))
$$

$$
\begin{aligned}
\frac{dh_0(t)}{dt}

&= \eta_0
\left(
1-g_0(t)
\right)
\end{aligned}
$$

$$
\begin{aligned}
\frac{dh_\ell(t)}{dt}

&= \eta_\ell
\left[
\mathcal{S}_{\ell-1}(t)
+
\frac{\mathcal{X}_{\ell}(t)}{h_\ell(t)}
\right],
\quad \ell\geq 1
\end{aligned}
$$

层级稳定支撑：

$$
\begin{aligned}
\mathcal{S}_{\ell}(t)

&= \frac{
\sum_i
b_i(t)
q_i(t)
\mathbf{1}_{\ell}
\left(M_i(t)\right)
e^{-\frac{1}{2}\mathcal{E}_i(t)}
}{
\sum_i
b_i(t)
\mathbf{1}_{\ell}
\left(M_i(t)\right)
+\epsilon
}
\end{aligned}
$$

跨模态关联：

$$
\begin{aligned}
\frac{dW_{12}^{(\ell)}(t)}{dt}

&= \eta_{12}
P_{\mathrm{co}}^{(\ell)}(t)
\psi^{(1,\ell)}(x^{(1)}(t))
\frac{\psi^{(2,\ell)}(x^{(2)}(t))^\top}{\rho_{12}\bar\lambda_t}
W_{12}^{(\ell)}(t)
\end{aligned}
$$

跨模态支撑：

$$
\begin{aligned}
\mathcal{X}_{\ell}(t)

&= \left[
\psi^{(1,\ell)}(x^{(1)}(t))
\right]^\top
W_{12}^{(\ell)}(t)
\psi^{(2,\ell)}(x^{(2)}(t))
\end{aligned}
$$

完整可同化性：

$$
\begin{aligned}
\mathcal{A}_{i,a}^{(r,\ell)}(t)

&= \mathcal{A}_{0,a}^{(r,\ell)}
+
\alpha_g\log\left(\epsilon+g_\ell(t)\right)
+
\alpha_L\mathcal{L}_{i,a}^{(r,\ell)}(t)
+
\alpha_B\mathcal{B}_{i,a}^{(r,\ell)}(t)
+
\alpha_X\mathcal{X}_{i,a}^{(r,\ell)}(t)
\end{aligned}
$$

内容衰减：

$$
\begin{aligned}
\frac{
dc_{i,a}^{(r,\ell)}(t)
}{dt}

&= -

\lambda_i(t)
e^{
\frac{\beta_r\Omega_a^{(r,\ell)}}{\kappa_r\mathcal{A}_{i,a}^{(r,\ell)}(t)}
}
c_{i,a}^{(r,\ell)}(t)
+
S_{i,a}^{(r,\ell)}(t)
\end{aligned}
$$

遗忘因子动力学：

$$
\begin{aligned}
\frac{d\lambda_i(t)}{dt}

&= -

\beta_\lambda
\frac{
P_i^{\mathrm{ret}}(t)+P_i^{\mathrm{write}}(t)
}{
1+n_i(t)
}
\left(
\lambda_i(t)-\lambda_{\min}
\right)
\end{aligned}
$$

累计调用/写入：

$$
\begin{aligned}
\frac{dn_i(t)}{dt}

&= P_i^{\mathrm{ret}}(t)+P_i^{\mathrm{write}}(t)
\end{aligned}
$$

动态高斯中心：

$$
\begin{aligned}
\frac{d\bar z_t}{dt}

&= \alpha_z(t)
\left(
\hat z_t-\bar z_t
\right)
\end{aligned}
$$

动态协方差：

$$
\begin{aligned}
\frac{d\bar\Sigma_t}{dt}

&= \alpha_\Sigma(t)
\left(
\hat\Sigma_t-\bar\Sigma_t
\right)
-
\eta_\Sigma\bar\lambda_t
\left(
\bar\Sigma_t-\Sigma_0
\right)
\end{aligned}
$$

动态边界：

$$
\begin{aligned}
\frac{dR_t^2}{dt}

&= \kappa_R\nu(t)
+
\kappa_\Sigma
\mathrm{Tr}
\left(
\bar\Sigma_t^{-1}
\frac{d\bar\Sigma_t}{dt}
\right)
-
\eta_R\bar\lambda_t
\left(
R_t^2-R_0^2
\right)
\end{aligned}
$$

---

# 12. 最终压缩表达

加入发育先验后，整个理论可以压缩为：

$$
\begin{aligned}

\mathcal{M}(t)

&= \alpha_t
\left[
\mathcal{N}
\left(
z;\bar z_t,\bar\Sigma_t
\right)
\right]_{\mathcal{E}_t(z)\leq R_t^2}
+
(1-\alpha_t)
U\left(
\Omega_{\mathrm{free}}(t)
\right)

\end{aligned}
$$

其中：

$$
z=
\begin{bmatrix}
\mu\\
\pi\\
\chi
\end{bmatrix}
$$

但每条记忆的内容不是平面结构，而是层级结构：

$$
\begin{aligned}
C_i^{(r)}(t)

&= \sum_{\ell=0}^{L}
\sum_{a}
c_{i,a}^{(r,\ell)}(t)
\phi_a^{(r,\ell)}
\end{aligned}
$$

其稳定性由发育可同化性控制：

$$
\begin{aligned}

\mathcal{A}_{i,a}^{(r,\ell)}(t)

&= \mathcal{A}_{0,a}^{(r,\ell)}
+
\alpha_g\log\left(\epsilon+g_\ell(t)\right)
+
\alpha_L\mathcal{L}_{i,a}^{(r,\ell)}(t)
+
\alpha_B\mathcal{B}_{i,a}^{(r,\ell)}(t)
+
\alpha_X\mathcal{X}_{i,a}^{(r,\ell)}(t)

\end{aligned}
$$

而发育成熟度由低层稳定记忆和跨模态回传共同推动：

$$
\begin{aligned}

\frac{dh_\ell(t)}{dt}

&= \eta_\ell
\left[
\mathcal{S}_{\ell-1}(t)
+
\frac{\mathcal{X}_{\ell}(t)}{h_\ell(t)}
\right],
\quad \ell\geq 1

\end{aligned}
$$

最终内容衰减为：

$$
\begin{aligned}

\frac{
dc_{i,a}^{(r,\ell)}(t)
}{dt}

&= -

\lambda_i(t)
e^{
\frac{\beta_r\Omega_a^{(r,\ell)}}{\kappa_r\mathcal{A}_{i,a}^{(r,\ell)}(t)}
}
c_{i,a}^{(r,\ell)}(t)
+
S_{i,a}^{(r,\ell)}(t)

\end{aligned}
$$

这组方程表达了完整成长逻辑：

**早期系统只稳定保留基础感官结构；基础结构形成稳定低层记忆；低层记忆提高更高层信息的可同化性；第二类信息通过语言、动作、计划和语义回传建立跨模态支撑；复杂信息因此逐渐从“写入但快速遗忘”转变为“写入后可长期稳定”；最终形成一个动态高斯趋向、连续扩展、可成熟化的长期记忆库。**
