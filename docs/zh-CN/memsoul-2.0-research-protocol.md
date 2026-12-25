# Mem-soul 2.0 实验设计与文献检索协议

2026 年 12 月 24 日 · 基础工作阶段

本协议遵循 `experimental-design`、`hypothesis-generation`、`statistical-power`、`statistical-analysis`、`paper-lookup` 等技能；每次实验前后都按本协议执行。

## 1　实验前：问题与设计

1. **冻结问题**：写成可证伪的 research question / hypothesis；区分 observation、hypothesis、prediction、alternative、negative control。
2. **明确单位与重复**：episode/sequence 是主要分析单位；随机种子是独立重复；不要把同一 episode 内多个 transition 当成独立样本（避免 pseudoreplication）。
3. **固定数据与切分**：所有 baseline 共用同一 train/val/test 切分；在 test 上不调参；需要预注册的预测和决策规则。
4. **设计**：
   - 因子实验（如 activation 集成级别 × 是否 fast trace/router）；
   - 按 seed/task block；同一 seed 下做 paired comparison；
   - 匹配参数、状态、FLOPs、训练步数、活跃路径数和延迟；
   - 先做 pilot，必要时做 simulation-based power / 敏感性分析；
   - 多个主要指标/比较时预定义多重比较策略。
5. **报告**：均值、方差、paired difference/CI；5 seeds 起步，方差大时增加 seeds；不能只报最好 seed。

## 2　Baseline 设计阶梯

任何新机制都至少对齐以下 baseline 阶梯；不能只和“no activation”或“旧版本”比较。

### B0　Trivial / negative controls

- persistence / mean / uniform prediction；
- shuffled context / randomized labels / context cue dropout；
- 随机初始化但不训练的激活模块。

### B1　Readout baselines

- ridge / linear readout（诊断特征是否足够）；
- MLP（诊断线性/容量限制）；
- 同一固定表征、同一 train/test。

### B2　Memory / adaptation baselines

- frozen（全局共享，无适应）；
- local-only（无 shared compute）；
- online local（逐 episode/逐任务局部更新）；
- shared fast-weight / TTT；
- fast-only / slow-only；
- oracle local（上界，不计入公平主比较）。

### B3　Context / routing baselines

- no-context；
- cue / known context；
- learned router（raw history）；
- supervised expert warmup / curriculum；
- EM / HMM-EM（无标签）；
- oracle context；
- permutation-aware metrics（label permutation invariant）。

### B4　Architecture baselines（与 Transformer 的责任分化）

- 标准 Tiny Transformer（作为强基线/对照）；
- Transformer + activation add-on（外挂）；
- co-designed hybrid（activation 替换 FFN 或 router，职责不重复）；
- activation-only（最小序列混合/残差）；
- state-space / TTT 对照；
- 见 [与 Transformer 的共同设计原则](memsoul-2.0-transformer-co-design.md)。

### B5　Budget / negative-control 对照

- 参数、状态、FLOPs、延迟、活跃路径比例匹配；
- 移除每个组件（activation 子部分、attention/FFN、router、fast trace、local memory）的因果消融；
- oracle context / oracle dynamics；
- 说明哪些 baseline 是上界，哪些是公平对照。

## 3　实验后：文献检索协议

每次实验出现趋势或问题后，先做 bounded literature lookup，再写新计划：

- 数据库：常用 arXiv、OpenAlex、Semantic Scholar；必要时 Crossref/PubMed；
- 记录：查询、日期、数据库、返回总数、纳入/排除、关键论文；
- 问四个问题：
  1. 这个现象是否已有报告？
  2. 已有工作是否已解决/如何解决？
  3. 我们使用的 baseline 是否已是标准？
  4. 下一步应采用什么结构/训练方法？
- 不允许用“模型自己推理”替代文献检查；没有搜到要写“在本次检索边界内未发现”，不能写“不存在”。
- 检索结果存入本协议/报告，下一步实验注明来源。

## 4　当前问题对应的文献检查（E42/E43）

针对 expert 对称性、EM 局部最优、context 对齐问题，已做的检索：

- **MoE 可辨识性**：mixtures-of-experts 的专家标签存在置换不变性；可辨识性需要排序/初始化等条件。见 Jiang & Tanner (1999), *Neural Networks* 12(9), 1253–1258, DOI 10.1016/S0893-6080(99)00066-0.
  - 结果：E42/E43 的 raw context accuracy 受标签置换影响；加入 permutation 匹配后 E42 0.929、E43 0.954。
- **EM 局部最优**：mixture of linear regressions 用 EM 会受局部最优影响；有 spectral/tensor method 的替代。见 Chaganty & Liang (2013), *Spectral Experts for Estimating Mixtures of Linear Regressions*, arXiv:1306.3729.
- **MoE load balancing**：load balancing 可能造成 pseudo-balance/knowledge overlap，而不是真正 specialization；需要更合理的路由。见 Hou et al. (2026), *From Pseudo-Balancing to True Specialization: Memory-Aware Routing for Mixture-of-Experts*, ACL Findings, DOI 10.18653/v1/2026.findings-acl.857.
- **Switched linear identification**：切换系统存在可辨识性/持续激励（persistence of excitation）条件，hidden mode 并非总能任意恢复。

据此，下一步不应把 E42/E43 的 raw context acc 解释为“EM 失败”；应使用 permutation-aware metric，并考虑 spectral/重启/结构可辨识性方法。

### E44 之后的当前证据

- standard Tiny Transformer 0.03289（CPU，5 seeds）已接近 oracle 0.03171；
- activation FFN 替换 FFN 无优势（0.03293）；add-on 只带来不显著的小幅改善且参数更多；
- activation-only E43 CPU 0.05452，低于标准 Transformer；
- 结论：必须先把 activation-only 做到接近/超过强 baseline，再讨论新计算单元。

### E45 后的当前证据

- 因果 HMM filter 教师（无真实标签）将 activation-only router 从 0.05452 改善到 0.03794，matched context acc 0.736→0.874；
- 仍略差于 standard Transformer 0.03289；下一步按 validation 选择 λ/epochs/restarts，并做硬/软 teacher 对照。

### E46 后的当前证据

- activation router H=16/32/160 的 router MSE 分别 0.03794/0.04299/0.06548；参数匹配 H=160（27,070 params）反而更差；
- 标准 Transformer 0.03289 仍是强基线；参数预算不是主要瓶颈。

### E47 后的当前证据

- GRU H=16 1,185 params：0.03689、matched 0.910；比 tanh 0.03794 略好；
- 仍高于 standard Transformer 0.03289；后续用 validation 做架构/teacher 的系统对照。

### E48 后的当前证据

- 小 GRU H=8（417 params）：0.03473、matched 0.956；H≥32 反而退化；
- standard Transformer 0.03289 仍略优；必须在 H=8 下做 teacher/validation 对照，不能继续堆容量。

### E49 后的当前证据

- direct filter gate 0.05062；learned GRU H=8 0.03473；标准 Transformer 0.03289；
- 下一步应做 router 架构或在线漂移任务，而不是继续调 teacher。

### E50 后的当前证据

- 2-layer GRU 0.03868 差于 1-layer 0.03473；简单 1-layer H=8 是最好的 activation-only；
- 下一步转向在线漂移/新 mode/局部适应任务，检验 activation 的在线局部学习优势。

### E51 后的当前证据

- 漂移任务：Transformer frozen 0.02955；activation frozen 0.02905；activation online 0.01145；
- 在线局部适应显示出真实优势，但必须补 TTT/在线微调强基线后才可下结论。

### E52 后的当前证据

- full TTT（lr=1e-4）0.02889/0.02997，略差于 frozen 0.02805/0.02955；
- activation online local 0.00462/0.01145 仍明显更好；下一轮对 TTT 做 validation/预算对照。

### E53 后的当前证据

- hidden context + drift：Transformer frozen 0.03156，activation frozen 0.03159，activation online 0.01850；
- 优势在 hidden context 下持续存在；下一步补 hidden-context TTT，并按 validation 调参。

### E54 后的当前证据

- hidden-context full TTT 0.03068/0.03111，activation online 0.01116/0.01850；
- 简单 TTT 不足以解释 activation 优势；仍需 validation/预算对照。

### E55 后的当前证据

- TTT lr=1e-5/1e-4：drift 0.03052/0.03111；activation online 0.01850；
- 学习率敏感但仍明显落后；下一步做完整 validation/其他 TTT 和噪声任务。

### E56 后的当前证据

- noise/mask 下 activation online 仍优于 frozen Transformer；mask 绝对 MSE 仍高；
- 下一步补 noise/mask TTT 与传感器失效/跨模态缺失，并做 validation。
### E57 后的当前证据

- noise/mask TTT 分别 0.03829/0.09062；activation online 0.01869/0.05247；
- TTT 在 mask 下反而变差；仍需完整 TTT 调参与传感器失效任务。

## 5　环境、设备与可复现

- 当前基础测试统一使用 CPU；真实数据阶段再做 CPU/GPU 基准，记录 wall time/吞吐/显存，谁快用谁；最终仍需 CUDA 兼容；
- 小模型逐时间 step 的 Python 循环用 GPU 容易出现 kernel launch 开销；若使用 GPU，需要先向量化/批量化；
- 每个实验报告记录 commit、seeds、数据切分、设备与主要指标。

## 6　当前阶段的执行顺序

1. 先完成激活核心的基础训练/优化/可辨识性；
2. 用上述 baseline ladder 做严格对照；
3. 真实高维数据继续暂停；
4. 基础工作结束后，再恢复 DROID/OXE、ESC-50、Touch and Go、RH20T。
