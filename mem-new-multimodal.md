# 用奥卡姆剃刀简化后的最小动态记忆模型

我认为现在最好的处理方式是：**不要把完整理论直接做成完整算法**。完整理论适合写 paper idea 和解释机制，但第一版验证系统必须更简单，否则变量太多，任何结果都很难判断到底是哪一个机制起作用。

所以我们可以把当前 idea 简化成一个 **Minimal Dynamic Gaussian Memory，简称 MDGM**。

它只保留六个核心机制：

**动态高斯趋向**：记忆库整体弱趋向一个动态正态形状。

**局部 top-$K$ 检索**：从当前查询中心向外检索，而不是全局暴力检索。

**每时刻都写入**：不存在只读不写，否则动态连续性断开。

**两类信息分开更新**：自然感官信息 replace，处理后信息 filter + stitch。

**遗忘因子对数平台化**：反复调用降低遗忘速度，但不会让记忆永生。

**发育先验**：先稳定基础信息，再逐渐稳定复杂信息。

---

# 1. 先砍掉哪些复杂部分

完整模型里面有很多变量是科学上合理的，但第一版算法不应该全部保留。

我们先砍掉这些内容：

| 原完整模型部分                        | 简化处理                                      |
| ------------------------------ | ----------------------------------------- |
| 完整协方差矩阵 $\bar\Sigma_t$         | 改成一个标量方差 $\sigma_t^2$                     |
| 三重联合变量 $\mu,\pi,\chi$ 的完整协方差 | 改成记忆位置 $\mu_i$、清晰度 $q_i$、遗忘因子 $\lambda_i$ |
| 动态边界 $R_t^2$ + 协方差共同控制         | 改成一个动态半径 $B_t$                            |
| 每个模态大量 basis 分解                | 改成低层/高层两个复杂度等级                            |
| 复杂跨模态矩阵 $W_{12}^{(\ell)}$      | 改成一个跨模态支撑标量 $a_i(t)$                      |
| 多层发育 $g_0,g_1,\ldots,g_L$      | 先改成两层：基础层 $g_0$，复杂层 $g_1$                 |
| value function                 | 暂时不加入                                     |
| 完整 KL 高斯约束                     | 改成均值—方差弱正则                                |

简化后，系统只有：

$$
M_i(t)=
\left\{
\mu_i(t),
C_i^{(1)}(t),
C_i^{(2)}(t),
q_i(t),
\lambda_i(t),
n_i(t)
\right\}
$$

也就是说，每条记忆只保留六个状态。

其中：

$$
\mu_i(t)
$$

是记忆位置。

$$
C_i^{(1)}(t)
$$

是第一类自然信息。

$$
C_i^{(2)}(t)
$$

是第二类处理信息。

$$
q_i(t)
$$

是清晰度。

$$
\lambda_i(t)
$$

是遗忘因子。

$$
n_i(t)
$$

是累计调用/写入次数。

这已经足够表达核心机制。

---

# 2. 最小记忆库形式

简化后，整个记忆库写成：

$$
\mathcal{M}(t)=
\{M_i(t)\}_{i=1}^{N_t}
$$

每条记忆：

$$
M_i(t)=
\left\{
\mu_i(t),
C_i^{(1)}(t),
C_i^{(2)}(t),
q_i(t),
\lambda_i(t),
n_i(t)
\right\}
$$

记忆库整体只维护三个全局变量：

$$
m_t,\quad \sigma_t^2,\quad B_t
$$

其中：

$$
m_t
$$

是当前记忆分布中心。

$$
\sigma_t^2
$$

是当前记忆分布尺度。

$$
B_t
$$

是当前动态遗忘边界。

原来的完整高斯形式：

$$
\mathcal{N}(\bar z_t,\bar\Sigma_t)
$$

简化为：

$$
\mathcal{N}(m_t,\sigma_t^2 I)
$$

也就是说，我们先假设记忆库是一个**各向同性动态高斯分布**，不考虑不同方向的复杂协方差。

这样会牺牲一部分精细表达能力，但换来极大的可控性。

---

# 3. 最小动态高斯边界

每条记忆到当前记忆分布中心的距离为：

$$
D_i(t)=
\frac{
|\mu_i(t)-m_t|^2
}{
\sigma_t^2+\epsilon
}
$$

记忆存活条件为：

$$
D_i(t)\leq B_t
$$

遗忘条件为：

$$
D_i(t)>B_t
$$

这里 $B_t$ 是动态边界，不是固定阈值。

因此遗忘条件从原来的复杂形式：

$$
\left(
z_i-\bar z_t
\right)^\top
\bar\Sigma_t^{-1}
\left(
z_i-\bar z_t
\right)>R_t^2
$$

简化为：

$$
\frac{
|\mu_i-m_t|^2
}{
\sigma_t^2+\epsilon
}

> B_t
$$

这保留了你的核心思想：**遗忘不是强度低或者位置偏移两个独立条件，而是动态高斯边界外的统一截断。**

---

# 4. 动态高斯弱趋向

记忆库中心更新为：

$$
m_{t+\Delta t}
=

(1-\eta_m)m_t
+
\eta_m
\bar\mu_t
$$

其中：

$$
\bar\mu_t=
\frac{1}{N_t}
\sum_{i=1}^{N_t}
\mu_i(t)
$$

记忆库方差更新为：

$$
\sigma_{t+\Delta t}^2
=

(1-\eta_\sigma)\sigma_t^2
+
\eta_\sigma
\frac{1}{N_t}
\sum_{i=1}^{N_t}
|\mu_i(t)-m_t|^2
$$

这两个式子已经足够表达“动态正态趋向”。

为了避免方差跳变，加一个平滑限制：

$$
|\sigma_{t+\Delta t}^2-\sigma_t^2|\leq \delta_\sigma
$$

也可以写成 clip：

$$
\sigma_{t+\Delta t}^2
=

\mathrm{clip}
\left(
\sigma_{t+\Delta t}^2,
\sigma_t^2-\delta_\sigma,
\sigma_t^2+\delta_\sigma
\right)
$$

这样就保证系统不会出现不连续的坏性质。

---

# 5. 动态边界更新

原来的动态边界更新比较复杂，现在简化成：

$$
B_{t+\Delta t}
=

B_t
+
\eta_B
\left[
\nu_t
-

\bar\lambda_t(B_t-B_0)
\right]
\Delta t
$$

其中：

$$
\nu_t
=

1-\max_i \mathrm{sim}(x_t,\mu_i(t))
$$

表示新异输入程度。

如果当前输入和已有记忆都不相似：

$$
\max_i \mathrm{sim}(x_t,\mu_i(t))\downarrow
\Rightarrow
\nu_t\uparrow
$$

那么边界扩张：

$$
B_{t+\Delta t}>B_t
$$

平均遗忘因子为：

$$
\bar\lambda_t=
\frac{1}{N_t}
\sum_i
\lambda_i(t)
$$

当大量记忆被反复调用后：

$$
\bar\lambda_t\downarrow
$$

边界回缩变慢，新的较大边界更容易形成稳态。

所以简化后仍然保留你说的旅游/高输入状态：

$$
\text{high novelty input}
\Rightarrow
\nu_t\uparrow
\Rightarrow
B_t\uparrow
\Rightarrow
\text{temporary capacity expansion}
$$

长期高输入并反复调用：

$$
\bar\lambda_t\downarrow
\Rightarrow
\text{boundary shrinkage slows}
\Rightarrow
\text{new stable capacity}
$$

---

# 6. 局部可变 $K$ 检索

使用层输入：

$$
x_t^{(1)},\quad x_t^{(2)},\quad K_t
$$

联合输入：

$$
x_t=
E
\left(
x_t^{(1)},x_t^{(2)}
\right)
$$

其中 $K_t$ 是使用层传来的动态检索数量。

对每条记忆计算局部检索距离：

$$
d_i(t)=
|x_t-\mu_i(t)|^2
$$

取最近的 $K_t$ 条记忆：

$$
\mathcal{K}_t=
\mathrm{TopK}_{i}
\left(
-d_i(t),
K_t
\right)
$$

检索概率：

$$
p_i(t)=
\frac{
e^{-\frac{d_i(t)}{2\sigma_t^2}}
}{
\sum_{j\in\mathcal{K}_t}
e^{-\frac{d_j(t)}{2\sigma_t^2}}
},
\quad i\in\mathcal{K}_t
$$

如果 $i\notin\mathcal{K}_t$，则：

$$
p_i(t)=0
$$

这个式子保留了你的核心观点：**检索是从当前局部中心向外扩张的高斯式局部检索，而不是全局检索。**

---

# 7. 每时刻都写入

每个时间点必须执行写入：

$$
\mathcal{W}_t\neq 0
$$

先找到最相似的记忆：

$$
i^\star=
\arg\max_{i\in\mathcal{K}_t}
\mathrm{sim}(x_t,\mu_i(t))
$$

定义最大相似度：

$$
s_t=
\max_{i\in\mathcal{K}_t}
\mathrm{sim}(x_t,\mu_i(t))
$$

如果：

$$
s_t<\tau_{\mathrm{new}}
$$

则新建记忆。

如果：

$$
s_t\geq\tau_{\mathrm{new}}
$$

则写入 $M_{i^\star}$。

这里不再设置复杂的 merge/new/uncertain 三分支，只保留：

$$
\text{not similar}\Rightarrow \text{new}
$$

$$
\text{similar}\Rightarrow \text{write}
$$

---

# 8. 新建记忆

如果：

$$
s_t<\tau_{\mathrm{new}}
$$

则创建：

$$
M_{\mathrm{new}}=
\left\{
\mu_{\mathrm{new}}=x_t,
C_{\mathrm{new}}^{(1)}=x_t^{(1)},
C_{\mathrm{new}}^{(2)}=x_t^{(2)},
q_{\mathrm{new}}=1,
\lambda_{\mathrm{new}}=\lambda_0,
n_{\mathrm{new}}=1
\right\}
$$

这就保留了“每个时刻都有信息写入”的原则。

新建记忆会进入整体分布，推动：

$$
m_t,\quad \sigma_t^2,\quad B_t
$$

的更新。

---

# 9. 写入旧记忆：第一类 replace，第二类 filter + stitch

如果：

$$
s_t\geq\tau_{\mathrm{new}}
$$

则更新 $M_{i^\star}$。

为了简化，我们只用一个写入率：

$$
\eta_w(t)=
s_t(1-q_{i^\star}(t))
$$

当相似度高、旧记忆模糊时，写入率高。

当旧记忆已经很清晰时，写入率低。

---

## 9.1 第一类自然信息 replace

第一类信息直接 replace：

$$
C_{i^\star}^{(1)}(t+\Delta t)
=

(1-\eta_w)
C_{i^\star}^{(1)}(t)
+
\eta_w
x_t^{(1)}
$$

这保留了你的核心设定：

**image、audio、touch 这类自然信息，如果旧版本已经模糊，并且新输入足够相似，则可以直接替换。**

---

## 9.2 第二类处理信息 filter + stitch

第二类信息不直接 replace，而是：

$$
C_{i^\star}^{(2)}(t+\Delta t)
=

\mathrm{Stitch}
\left(
\mathrm{Filter}
\left(
C_{i^\star}^{(2)}(t),q_{i^\star}(t)
\right),
x_t^{(2)}
\right)
$$

为了简化，Filter 可以写成：

$$
\mathrm{Filter}
\left(
C_i^{(2)},q_i
\right)
=

q_i C_i^{(2)}
$$

于是：

$$
C_{i^\star}^{(2)}(t+\Delta t)
=

\left[
q_{i^\star}(t)C_{i^\star}^{(2)}(t),
x_t^{(2)}
\right]
$$

这里的 $[\cdot,\cdot]$ 表示拼接。

所以第二类信息的核心机制是：

$$
\text{保留高清晰旧片段}
+
\text{拼接当前新片段}
$$

这样就保留了行为、语言、计划、自我感知的继承链。

---

# 10. 遗忘因子简化

完整模型里的遗忘因子动力学可以简化成：

$$
\lambda_i(t)
=

\lambda_{\min}
+
(\lambda_0-\lambda_{\min})
(1+n_i(t))^{-\beta}
$$

其中 $n_i(t)$ 是累计调用/写入次数。

更新：

$$
n_i(t+\Delta t)
=

n_i(t)
+
p_i(t)
+
\mathbf{1}_{i=i^\star}
$$

这个式子非常关键，因为它保留了你的“熟能生巧”机制。

当某条记忆被反复调用或写入：

$$
n_i(t)\uparrow
$$

则：

$$
\lambda_i(t)\downarrow
$$

但：

$$
\lambda_i(t)\geq\lambda_{\min}>0
$$

所以记忆不会永生，只是进入低衰减平台。

---

# 11. 内容衰减简化：只分基础层和复杂层

完整模型中有很多层：

$$
\ell=0,1,\ldots,L
$$

第一版算法只保留两层：

$$
\ell=0:\text{基础层}
$$

$$
\ell=1:\text{复杂层}
$$

基础层包括边缘、大色块、响声、粗略触觉、粗略动作。

复杂层包括物体、语言、动作细节、计划、语义。

每条记忆内容写成：

$$
C_i=
\left[
C_{i,0},
C_{i,1}
\right]
$$

其中 $C_{i,0}$ 是基础层内容，$C_{i,1}$ 是复杂层内容。

衰减为：

$$
C_{i,0}(t+\Delta t)
=

C_{i,0}(t)
e^{-\lambda_i(t)\Delta t}
$$

$$
C_{i,1}(t+\Delta t)
=

C_{i,1}(t)
e^{-\lambda_i(t)\gamma_1(t)\Delta t}
$$

其中复杂层额外乘上：

$$
\gamma_1(t)=e^{-\kappa g(t)}
$$

这里 $g(t)\in[0,1]$ 是系统复杂记忆成熟度。

当系统还不成熟：

$$
g(t)\approx 0
\Rightarrow
\gamma_1(t)\approx 1
$$

复杂信息正常快速衰减。

当系统成熟：

$$
g(t)\uparrow
\Rightarrow
\gamma_1(t)\downarrow
$$

复杂信息衰减变慢。

这就保留了发育先验。

---

# 12. 发育先验简化成一个成熟度变量

完整模型里有：

$$
g_0(t),g_1(t),\ldots,g_L(t)
$$

第一版只保留一个复杂记忆成熟度：

$$
g(t)\in[0,1]
$$

它表示：系统是否已经能在基础信息上稳定保存复杂信息。

定义基础记忆稳定度：

$$
S_0(t)
=

\frac{1}{N_t}
\sum_i
q_i(t)
e^{-D_i(t)}
$$

这个量越高，说明记忆库中基础记忆越稳定、越清晰、越靠近分布中心。

定义跨模态支撑：

$$
X(t)=
\mathrm{sim}
\left(
x_t^{(1)},x_t^{(2)}
\right)
$$

这里不再使用复杂的 $W_{12}$ 矩阵，而是直接用当前第一类信息和第二类信息的一致性作为跨模态支撑。

成熟度更新：

$$
g(t+\Delta t)
=

g(t)
+
\eta_g
\left[
S_0(t)+X(t)-g(t)
\right]\Delta t
$$

再限制：

$$
g(t)\in[0,1]
$$

即：

$$
g(t+\Delta t)
=

\mathrm{clip}
\left(
g(t+\Delta t),0,1
\right)
$$

这个式子已经表达：

$$
\text{基础记忆稳定}
+
\text{跨模态呼应增强}
\Rightarrow
\text{复杂记忆成熟度提高}
$$

早期：

$$
S_0(t)\text{ low},\quad X(t)\text{ low}
\Rightarrow
g(t)\text{ low}
$$

系统只能稳定保存基础信息。

成熟后：

$$
S_0(t)\uparrow,\quad X(t)\uparrow
\Rightarrow
g(t)\uparrow
$$

复杂信息开始稳定保存。

---

# 13. 清晰度简化

清晰度不再按复杂内容细分，而是直接由内容能量定义：

$$
q_i(t)
=

1-
e^{
-\frac{
|C_i^{(1)}(t)|^2+|C_i^{(2)}(t)|^2
}{
E_i(0)+\epsilon
}
}
$$

其中 $E_i(0)$ 是记忆刚建立时的内容能量。

这保留了核心：

$$
\text{内容衰减}
\Rightarrow
q_i(t)\downarrow
$$

$$
q_i(t)\downarrow
\Rightarrow
\text{更容易 replace/filter}
$$

---

# 14. 最小闭环方程组

现在整个方法可以压缩成下面这一组方程。

外界输入：

$$
o_t
\rightarrow
x_t^{(1)},x_t^{(2)},K_t
$$

联合编码：

$$
x_t=E(x_t^{(1)},x_t^{(2)})
$$

局部检索：

$$
d_i(t)=|x_t-\mu_i(t)|^2
$$

$$
\mathcal{K}_t=\mathrm{TopK}_i(-d_i(t),K_t)
$$

$$
p_i(t)=
\frac{
e^{-\frac{d_i(t)}{2\sigma_t^2}}
}{
\sum_{j\in\mathcal{K}_t}
e^{-\frac{d_j(t)}{2\sigma_t^2}}
}
$$

写入判断：

$$
i^\star=
\arg\max_{i\in\mathcal{K}_t}
\mathrm{sim}(x_t,\mu_i(t))
$$

$$
s_t=
\max_{i\in\mathcal{K}_t}
\mathrm{sim}(x_t,\mu_i(t))
$$

若：

$$
s_t<\tau_{\mathrm{new}}
$$

则：

$$
M_{\mathrm{new}}=
\left\{
x_t,
x_t^{(1)},
x_t^{(2)},
1,
\lambda_0,
1
\right\}
$$

若：

$$
s_t\geq\tau_{\mathrm{new}}
$$

则写入：

$$
\eta_w=s_t(1-q_{i^\star})
$$

$$
C_{i^\star}^{(1)}
\leftarrow
(1-\eta_w)C_{i^\star}^{(1)}
+
\eta_w x_t^{(1)}
$$

$$
C_{i^\star}^{(2)}
\leftarrow
\left[
q_{i^\star}C_{i^\star}^{(2)},
x_t^{(2)}
\right]
$$

位置更新：

$$
\mu_{i^\star}
\leftarrow
(1-\eta_w)\mu_{i^\star}
+
\eta_w x_t
$$

调用次数更新：

$$
n_i
\leftarrow
n_i+p_i+\mathbf{1}_{i=i^\star}
$$

遗忘因子：

$$
\lambda_i
=

\lambda_{\min}
+
(\lambda_0-\lambda_{\min})(1+n_i)^{-\beta}
$$

内容衰减：

$$
C_{i,0}
\leftarrow
C_{i,0}
e^{-\lambda_i\Delta t}
$$

$$
C_{i,1}
\leftarrow
C_{i,1}
e^{-\lambda_i e^{-\kappa g(t)}\Delta t}
$$

清晰度：

$$
q_i
=

1-
e^{
-\frac{
|C_i^{(1)}|^2+|C_i^{(2)}|^2
}{
E_i(0)+\epsilon
}
}
$$

动态中心：

$$
m_t
=

(1-\eta_m)m_{t-1}
+
\eta_m
\frac{1}{N_t}
\sum_i
\mu_i
$$

动态方差：

$$
\sigma_t^2
=

(1-\eta_\sigma)\sigma_{t-1}^2
+
\eta_\sigma
\frac{1}{N_t}
\sum_i
|\mu_i-m_t|^2
$$

动态边界：

$$
B_t
=

B_{t-1}
+
\eta_B
\left[
\nu_t-\bar\lambda_t(B_{t-1}-B_0)
\right]\Delta t
$$

其中：

$$
\nu_t=1-s_t
$$

遗忘判断：

$$
D_i(t)=
\frac{
|\mu_i-m_t|^2
}{
\sigma_t^2+\epsilon
}
$$

$$
D_i(t)>B_t
\Rightarrow
M_i\rightarrow \Omega_{\mathrm{free}}
$$

成熟度更新：

$$
S_0(t)
=

\frac{1}{N_t}
\sum_i
q_i(t)e^{-D_i(t)}
$$

$$
X(t)=
\mathrm{sim}
\left(
x_t^{(1)},x_t^{(2)}
\right)
$$

$$
g(t+\Delta t)
=

\mathrm{clip}
\left(
g(t)+
\eta_g
\left[
S_0(t)+X(t)-g(t)
\right]\Delta t,
0,1
\right)
$$

这就是最小闭环。

---

# 15. 最小算法流程

如果写成伪代码，第一版可以非常简单：

```text
For each time step t:

1. 使用层输入:
   receive x1_t, x2_t, K_t

2. 联合编码:
   x_t = E(x1_t, x2_t)

3. 所有记忆先衰减:
   C_low  *= exp(-lambda_i * dt)
   C_high *= exp(-lambda_i * exp(-kappa*g) * dt)

4. 局部 top-K 检索:
   compute d_i = ||x_t - mu_i||^2
   K_set = nearest K_t memories
   p_i = softmax(-d_i / (2*sigma_t^2))

5. 判断写入方式:
   if max similarity < tau_new:
       create new memory
   else:
       write to nearest memory

6. 第一类信息:
   replace natural content

7. 第二类信息:
   filter old processed content and stitch new processed content

8. 更新调用次数 n_i

9. 更新遗忘因子 lambda_i

10. 更新清晰度 q_i

11. 更新全局中心 m_t 和方差 sigma_t^2

12. 更新动态边界 B_t

13. 删除 D_i > B_t 的记忆，释放 slot

14. 更新成熟度 g_t
```

这个版本已经足够做第一轮仿真。

---

# 16. 这个简化版保留了什么，牺牲了什么

**保留的核心：**

它保留了动态高斯形状：

$$
m_t,\sigma_t^2,B_t
$$

保留了动态边界扩张：

$$
\nu_t\uparrow\Rightarrow B_t\uparrow
$$

保留了局部可变 $K$ 检索：

$$
\mathcal{K}_t=\mathrm{TopK}(-d_i,K_t)
$$

保留了每时刻写入：

$$
\mathcal{W}_t\neq 0
$$

保留了两类信息差异：

$$
C^{(1)}:\text{replace}
$$

$$
C^{(2)}:\text{filter+stitch}
$$

保留了遗忘因子平台化：

$$
\lambda_i
=

\lambda_{\min}
+
(\lambda_0-\lambda_{\min})(1+n_i)^{-\beta}
$$

保留了发育先验：

$$
S_0+X\uparrow
\Rightarrow
g(t)\uparrow
\Rightarrow
\text{complex memory decay slows}
$$

**牺牲的部分：**

它暂时不表达完整多维协方差。

它暂时不表达多层复杂记忆发育。

它暂时不表达跨模态矩阵。

它暂时不表达每个记忆成分的独立可同化性。

它暂时不表达局部记忆簇之间的复杂传播增益。

但是这些牺牲是值得的。因为第一版验证的目标不是做最完整的脑启发模型，而是确认最核心的动力学是否成立。

---

# 17. 第一阶段最推荐验证的三个现象

这个简化模型第一阶段最好只验证三个现象。

## 现象 1：高输入状态导致边界扩张

给模型一段普通输入，再给一段高新异输入，例如“旅游场景”：

$$
\nu_t\uparrow
$$

观察：

$$
B_t\uparrow,\quad \sigma_t^2\uparrow,\quad N_t\uparrow
$$

如果成立，说明动态边界机制有效。

---

## 现象 2：重复调用导致记忆稳定

对某类记忆反复输入：

$$
n_i\uparrow
$$

观察：

$$
\lambda_i\downarrow,\quad q_i\text{ decays slower}
$$

如果成立，说明熟能生巧机制有效。

---

## 现象 3：基础记忆稳定后复杂记忆才稳定

早期输入复杂信息：

$$
g(t)\approx 0
$$

复杂层快速衰减。

后期基础记忆稳定后：

$$
S_0(t)\uparrow,\quad X(t)\uparrow,\quad g(t)\uparrow
$$

复杂层衰减变慢。

如果成立，说明发育先验有效。

---

# 18. 最终建议：第一版算法就用这个最小模型

我建议你们第一版不要再做完整模型，而是直接用下面这个最小表达作为方法核心：

$$
M_i(t)=
\left\{
\mu_i(t),
C_i^{(1)}(t),
C_i^{(2)}(t),
q_i(t),
\lambda_i(t),
n_i(t)
\right\}
$$

$$
p_i(t)=
\frac{
e^{-\frac{|x_t-\mu_i(t)|^2}{2\sigma_t^2}}
}{
\sum_{j\in\mathcal{K}_t}
e^{-\frac{|x_t-\mu_j(t)|^2}{2\sigma_t^2}}
}
$$

$$
\lambda_i(t)
=
\lambda_{\min}
+
(\lambda_0-\lambda_{\min})(1+n_i(t))^{-\beta}
$$

$$
D_i(t)=
\frac{
|\mu_i(t)-m_t|^2
}{
\sigma_t^2+\epsilon
},
\quad
D_i(t)>B_t
\Rightarrow
\text{forget}
$$

$$
B_{t+\Delta t}
=
B_t+
\eta_B
\left[
\nu_t-\bar\lambda_t(B_t-B_0)
\right]\Delta t
$$

$$
g(t+\Delta t)
=
\mathrm{clip}
\left(
g(t)+
\eta_g
\left[
S_0(t)+X(t)-g(t)
\right]\Delta t,
0,1
\right)
$$

这六个式子就够了。
