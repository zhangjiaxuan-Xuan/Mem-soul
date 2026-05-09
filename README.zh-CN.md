# Mem-soul

Mem-soul 是一个关于动态长期记忆的 idea 存档：把记忆看成一个会被连续写入、局部检索、缓慢遗忘，并且随经验重新塑形的动态系统。

> 这不是严谨的学术发表，而是一个用于保存、讨论、启发和寻找潜在合作者的探索性存档。

## 核心直觉

很多记忆系统更像静态向量数据库：写入、top-k 检索、也许再删除旧内容。Mem-soul 想探索另一种图景：

**长期记忆不是静态数据库，而是连续时间中的动态场。**

外界输入和使用层会持续推动记忆库变化：

$$
o(t) \rightarrow U(t) \rightarrow
\left(x^{(1)}(t),x^{(2)}(t),K(t)\right)
\rightarrow \mathcal{M}(t)
$$

这里比较精妙的一点是，遗忘不再是简单的“分数低就删”。每条记忆是否存活，取决于它是否还位于一个动态高斯形状的记忆体内部：

$$
\mathcal{E}_i(t)=
\left(z_i(t)-\bar z_t\right)^\top
\bar\Sigma_t^{-1}
\left(z_i(t)-\bar z_t\right)
$$

$$
\mathcal{E}_i(t) > R_t^2
\Rightarrow
M_i(t) \rightarrow \Omega_{\mathrm{free}}(t)
$$

因此，遗忘不是“强度低”和“中心偏移”的拼凑规则，而是一个统一的动态边界。

## 这个想法有趣在哪里

- 记忆不存在纯 read-only：每个时间点都必须有某种形式的写入。
- 检索不是固定全局 top-k，而是由任务需求决定的局部动态 $K(t)$。
- 自然感官信息和处理后的语义/动作信息采用不同更新方式：自然信息模糊后 replace，处理信息则 filter-and-stitch，保留时间继承链。
- 重复调用会降低遗忘因子，但不会让记忆永生：

$$
\lambda_i(t)
=
\lambda_{\min}
+
\left(\lambda_i(0)-\lambda_{\min}\right)
(1+N_i(t))^{-\beta_\lambda}
$$

- value 文档进一步探索：价值感是否可以从记忆的稳定性、清晰度、可同化性、可检索性、时间连续性、新异性、冲突程度和衰减风险中自然形成，而不是外部 reward 直接注入。

## 主要文档

英文版本：

- `docs/en/mem-base-concept.md`：闭环动态高斯记忆概念。
- `docs/en/mem-base-simple.md`：最小可实现动态记忆模型。
- `docs/en/mem-base-value.md`：由记忆动力学形成的价值概念。
- `docs/en/mem-new-multimodal.md`：多模态最小记忆扩展。

中文版本：

- `docs/zh-CN/mem-base-concept.md`
- `docs/zh-CN/mem-base-simple.md`
- `docs/zh-CN/mem-base-value.md`
- `docs/zh-CN/mem-new-multimodal.md`

## License

本项目使用 MIT License。详见 `LICENSE`。
