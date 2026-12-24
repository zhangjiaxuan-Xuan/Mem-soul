# Mem-soul 2.0 E3：构造 B-MH（多头/Transformer 门控注意力）

2026 年 12 月 24 日 · M1 实验结果 · 5 seeds

## 1　目的

把构造 B（单头共享类型化门控注意力）扩展为多头/Transformer 版本 B-MH，比较：

- 多头是否优于单头 B；
- 共享头算子是否需要类型/源条件路由；
- 推理期局部学习在多头下是否仍然有效；
- 参数代价是否值得。

## 2　模型

固定概念嵌入 \(E\)。对类型 \(k\)、头 \(h\)，共享双线性算子 \(A_{k,h}\) 给出头得分：

\[
\ell^{h}_{i;j,k}=\langle A_{k,h}E_i,E_j\rangle .
\]

每个头有局部修正 \(\ell^{local,h}\) 与快痕迹 \(h^{h}\)。头路由权重：

- **source router**：\(\alpha_{i,k,h}=\operatorname{softmax}_h(E_i^\top U_{k,h})\)
- **type router**：\(\alpha_{k,h}=\operatorname{softmax}_h(r_{k,h})\)

组合门控：

\[
G_{i;j,k}=\sum_h \alpha_{k,h}\,
\sigma\!\left(\frac{\ell^{h}_{i;j,k}+\ell^{local,h}_{i;j,k}+h^{h}_{i;j,k}-\theta}{T}\right).
\]

`share_A` 时所有类型共享同一组头 \(A_h\)，由 router 选择头；`tie_types` 则同时绑住头权重。

## 3　结果（5 seeds）

| 模型 | in-rule acc | in-rule target_p | exception acc | exception target_p | 参数 |
|---|---:|---:|---:|---:|---:|
| B（单头，E2） | 1.00 | 0.306 | 0.00 | 0.019 | 416 |
| B-MH 每类型 4 头（无共享）静态 | 1.00 | 0.306 | 0.00 | 0.018 | 1664 |
| B-MH 共享 A + type router 4 头静态 | 0.85 | 0.301 | 0.00 | 0.021 | 1680 |
| B-MH 共享 A + source router 4 头静态 | 0.38 | 0.252 | 0.02 | 0.023 | — |
| B-MH 共享 A + type router + 局部学习 | 1.00 | 0.710 | 1.00 | 0.650 | 1680 |

补充：B-MH 局部学习后未激活源行改变量 0；exception 可被局部学习修正到 1.00。

## 4　发现

1. **每类型 4 头与单头 B 等价**：在单关系循环任务上，每类型多头没有带来 accuracy/target_p 提升，却增加约 4 倍参数。多头在“每个类型有多个关系/多个目标”的任务上可能才需要，当前任务不需要。
2. **共享头 + type router 接近但略差**：静态 in-rule 0.85，低于单头 B 的 1.00；但推理期局部学习后可达 1.00。它证明多头共享算子可以用类型路由工作，但没有证明多头更好。
3. **source router 不足**：只依赖源嵌入的 head 路由 in-rule 0.38，明显弱于 type router；类别/关系级路由比实例级路由更重要（至少在此任务上）。
4. **局部学习仍有效**：B-MH 共享 + type router 在局部学习后 in-rule/exception 都 1.00；局部性仍成立。
5. **结论：B 仍是最适合当前 Level-1 单关系任务的构造。** B-MH 已实现并验证，但单头 B 以更小参数达到相同或更好的结果；多头应留给更复杂的多关系/多目标/多跳任务。

## 5　对结构设计的修正

- 保持 B 作为 Level-1 最小构造；不把多头作为默认结构。
- 下游 M2（多跳/序列）仍以 B 为主；只有在需要同时表达多个关系/多个目标时再启用多头。
- 路由器优先使用 type/关系级条件（或至少同时含 type），而不是只用 source 条件。
- 参数公平性必须按头数归一：B-MH 4 头 1664 参数 vs B 416 参数。

## 6　文件

- 模型：`memsoul-2.0/src/tlan_multihead.py`
- 实验：`memsoul-2.0/experiments/exp03_bmh.py`
- 结果：`memsoul-2.0/experiments/results/exp03_BMH_*_seed*.json`
