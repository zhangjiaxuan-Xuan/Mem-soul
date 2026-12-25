# Mem-soul 2.0 共识设计逻辑与 v1（1+1）复核计划

2026 年 12 月 25 日 · 方向确认版

## 0　先确认共识

1. **1+1 阶段是必要的验证阶段，不是最终架构。**
   - 先验证“冻结 base Transformer + activation residual”的 1+1 是否有效；
   - 只有 1+1 被验证出真实收益，才值得进入“把 activation 融入 Transformer block”的融合阶段。
2. **activation-only 是另一个独立基线，不是最终单元。**
   - 早期 activation-only 没有 base Transformer；
   - 它直接使用 K 个输入-输出矩阵/专家矩阵和 gate 学习 \(\phi_t\to y_t\)；
   - 它用于确认“直接矩阵式激活计算本身能做到什么”，不能代表最终 integrated 设计。
3. **最终目标仍然是 integrated Activation Transformer。**
   - activation 必须是 block 内部的计算过程；
   - 不是外部 residual，不是冻结 base T 加插件；
   - 可以是多矩阵、多 head、多过程、多层；
   - 但整体应简洁、优雅、可堆叠；
   - 目前尚未实现。
4. **现阶段不恢复真实高维数据。**
   - DROID / ESC-50 / Touch and Go / RH20T 继续暂缓；
   - 先完成 v1 的统一重跑、再分析与决策；
   - 不新增神经元、不训练外部表征、不写论文；
   - 短/长记忆与三系统归 mem-info。

## 1　三种东西必须分开

| 名称 | 是否有 base Transformer | 计算方式 | 当前角色 |
|---|---|---|---|
| activation-only | 否 | \(K\) 个输入-输出矩阵 + gate/router | 直接矩阵基线 |
| 1+1（v1） | 是 | 冻结 base T + hidden gate + per-mode residual | 验证阶段 |
| integrated Activation Transformer | 是/一体 | activation 是 block 内的计算过程 | 尚未实现的目标 |

### 1.1 activation-only

早期 E42/E43/E45/E47/E48，以及 E51/E53/E56/E65 的 `local_only`：

\[
\hat y_t=\sum_k g_{t,k}W_k\phi_t
\]

没有 attention/FFN/base T hidden；是直接的 gated mixture of linear input-output maps。

### 1.2 v1（1+1）

E59–E83 的 T_local：

\[
\hat y_t=\hat y_t^{T}+\sum_k g_{t,k}R_k^{(t)}\phi_t
\]

这里 \(\hat y_t^T\) 来自 base Transformer；activation 是外接的 residual/gate。
它是诊断性混合基线，不是最终架构。

### 1.3 integrated Activation Transformer（目标）

target 形态：activation 是 block 内部状态、读写和路由过程，而不是模型输出上的外部修正。
这需要在 v1 复核后另开设计/实验，不应在当前阶段直接冒充完成。

## 2　我们已经发现的错误与修正

1. **不同 horizon / protocol 的绝对 MSE 被混在一起比较。**
   - E44/E48 的 horizon=40、静态；
   - E59/E70 的 horizon=120、30-episode stream；
   - 绝对 MSE 不能跨实验直接比较。
2. **“activation-only”与“T_local”混用。**
   - activation-only 没有 base T；
   - T_local 含完整 base T；
   - 0.00574 的 T_local 不能说明“无 base T 的 activation 更强”。
3. **T_local 的强结果被误当成最终单元。**
   - 它只是验证 base T + local residual 的条件性收益；
   - E82/E83 已显示 residual 不是无条件有益。
4. **EM / 真实标签 / filter teacher 的监督程度不同。**
   - E68 用真实 mode 标签（诊断）；
   - E69 用 filter teacher；
   - E70 用 self-supervised EM experts mixture MSE；
   - E71/E72 显示无 EM 的 joint 训练不稳定，EM warm-up 仍必要。
5. **TTT baseline 还太单一。**
   - 目前只测了 full-parameter Adam、少量 lr；
   - 没有 last-layer / selective / LoRA / weight decay / 不同 optimizer；
   - 不能宣称“超越 TTT 这一类方法”。
6. **residual 开关/验证选择还没有可靠方案。**
   - E82：更多闭环数据后 T_only final 更好；
   - E83：validation 选择 residual 失败；
   - 这是需要复核的重点之一。
7. **真实数据与真实时间约束仍未验证。**
   - 当前只在 2D/3D 合成任务；
   - 没有真实传感器/多模态缺失/真实机器人；
   - 没有 latency/FLOPs/显存/功耗匹配。

## 3　v1（1+1）真正需要回答的问题

不要再用不同协议的数字下结论。先回答：

1. 在统一协议下，**activation-only vs T-only vs T_local vs TTT** 的真实差距是多少？
2. T_local 的收益是否只是来自额外的 30 个 residual 参数/状态，还是来自 online local adaptation？
3. 这种收益在哪些条件下成立：
   - clean / drift / return；
   - noise / mask；
   - K=3 / K=4；
   - 线性 / 非线性；
   - open-loop / closed-loop；
4. residual 是否应开启？能否用 validation 正确选择？
5. TTT 的强变体是否追平或超过 T_local？
6. gate 的 self-supervised/true/filter/oracle 差异有多大？
7. 去掉 EM 后是否还能训练；EM warm-up 是否是必需？
8. 1+1 阶段到底是否足够强，值得我们投入 integrated block。

## 4　统一复核协议

### 4.1 Protocol P1（基础 hidden-context stream）

固定：

- hidden-context，3 modes；
- horizon=120；
- 训练：80 clean episodes；
- 测试：30-episode stream；
  - 10 clean；
  - 10 所有 mode 漂移；
  - 10 return clean；
- 5 seeds；
- 固定数据切分、相同 base T 初始化、相同 device（GPU）与线程配置；
- 所有结果注明 device、params、state、runtime。

### 4.2 模型集合

必须同时跑：

1. **T_only**：冻结 base Transformer；
2. **TTT-full**：全参数在线更新；
3. **TTT-last / TTT-selective / TTT-LoRA**（至少一种强变体）；
4. **activation-only**：无 base T，直接矩阵 + gate；
5. **T_local**：base T + hidden gate + per-mode residual；
6. **T_local_no_residual**：同一 gate，但残差关闭；
7. **T_shared**：base T + shared residual；
8. **T_oracle_gate**：诊断上界。

### 4.3 预算

至少记录：

- 总参数；
- residual/gate 参数；
- 持久状态；
- 训练 FLOPs（或近似）；
- 测试 FLOPs；
- wall time / latency；
- 显存；
- 是否使用 EM expert（训练/推理）。

### 4.4 指标

- clean / drift / return MSE；
- 各 mode MSE；
- 遗忘/恢复（return vs clean）；
- gate accuracy（matched）；
- 状态/参数/计算效率；
- 闭环：pre/post/final state cost、action energy。

### 4.5 选型规则

- eta / TTT lr / gate/EM 设置只由 validation 选；
- test 只评估一次；
- 不允许在不同实验之间挑不同 horizon 下最好看的数字；
- 报告均值 + SEM，不做单 seed 主张。

## 5　建议重跑实验（E84 之后）

### E84：统一 P1 基准复原

- 同一 P1 协议下重跑 T_only、T_local、TTT-full、activation-only；
- 5 seeds；
- 对比 E44/E48/E70/E65 等旧结果，明确哪些旧结论在新协议下成立、哪些不成立；
- 输出统一表格。

### E85：TTT 强变体

- full / last-layer / selective / LoRA（至少两种）；
- validation 选择 lr / 更新预算；
- 与 T_local 参数/状态/计算匹配；
- 回答“是否只是 TTT 太弱”。

### E86：residual 条件与开关

- 固定 base T；
- residual on/off、shared/local、eta validation；
- 单独评估 E82/E83 的 residual 退化区域；
- 用 validation 选择 residual 是否开启；
- 判断 residual 的真正适用条件。

### E87：EM / gate 归因

- true-label / filter / self-supervised / oracle gate；
- EM warm-up vs no-EM joint；
- 删除 EM 后的退化；
- 明确哪些部分必须保留。

### E88：鲁棒性/泛化

- noise/mask；
- K=4；
- 非线性；
- closed-loop/DAgger；
- 每个都遵循相同 P1/预算/validation 规则。

### E89：integrated 设计前的决策

只有在 v1 复核后：

- 如果 T_local 稳定优于 T_only 和强 TTT，且 residual 条件明确，进入 integrated Activation Transformer 设计；
- 如果 T_local 收益不稳健，则停止集成；
- 如果 T_local 只对 TTT 弱基线成立，则先加强 baseline，不进入最终设计；
- 不允许把 v1 直接当作最终架构。

## 6　什么算成功 / 什么算失败

### v1 成功的最低标准

- 同一 P1 协议、5 seeds；
- T_local 明显优于 T_only；
- T_local 优于/至少接近 tuned TTT strong baseline；
- residual 的收益不是单纯多 30 个参数；
- 有可解释的条件（drift/noise/closed-loop）；
- 有 validation 选型，不用 test 调参；
- 预算/状态/延迟记录完整。

### v1 失败的标准

- T_local 只在弱 TTT/弱协议下胜出；
- residual 收益消失或变负；
- 强 TTT 追平；
- gate/EM 依赖无法去除或解释；
- 收益只出现在单 seed/单 horizon。

## 7　明确不做的事情

- 不恢复真实高维数据，除非用户明确解除暂停；
- 不写论文；
- 不新增神经元；
- 不训练外部表征；
- 不把 v1 称作最终 integrated 单元；
- 不在 v1 复核前继续堆 closed-loop/DAgger/更多指标；
- 不用 test 选择 eta / lr residual 开关。

## 8　当前结论

共识是：

> **1+1 是验证阶段，activation-only 是直接矩阵基线，最终目标是 integrated Activation Transformer。**
>
> **目前还没有证明 activation-only 超越 Transformer，也没有证明 1+1 能永久保留收益；下一步必须先重跑、再分析、再决定是否进入融合设计。**

## 9　文件

- [当前单元 v1 诊断说明](memsoul-2.0-activation-unit-v1.md)
- [基础工作优先](memsoul-2.0-foundation-priority.md)
- [review v1.2](memsoul-2.0-foundation-review-v1.2.md)
- [全部实验索引](memsoul-2.0-experiment-index.md)
