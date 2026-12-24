# Mem-soul 2.0 Level-1.5 放大验证计划

2026 年 12 月 24 日 · 下一阶段计划

> 目标域提醒：这些合成/离散任务是为了隔离激活系统机制；最终目标是实时世界模型与机器人（连续传感器/动作流、闭环、低延迟），不是 LLM/VLM 的 token 上下文。后续连续世界/机器人验证见 [目标域说明](memsoul-2.0-target-domain.md)。本文中的“序列长度 L”是机制探针的时间步，不是语言 token 上下文长度。

## 0　为什么放大、放大什么

Level-1（E1–E14）在合成任务上支持了构造 B：共享类型化算子 + 逐边局部修正 + timer 快痕迹。但当前任务规模很小（N=32, K=4, d=8，主要 top-4），并且只有一个单层双线性算子。

本计划的“稍微大一些”指两件事：

1. **把合成任务放大**：更大的 N、K、d、更多目标、更长多跳/序列；
2. **把 B 嵌入一个小型 Transformer/MoT-like 门控注意力块**：固定输入 token embedding，只训练 Level-1 的连接/门控参数。

仍保留的边界：

- 固定已有神经元/表征，不新增神经元、不做 Level-2 表征学习、不写论文；
- 无外部 store 作为主模型；外部查表只作 baseline；
- 短/长记忆分类与三系统对应仍归 mem-info；
- 如果放大后关键假设失败，记录失败并收窄，而不是靠加模块掩盖。

### 0.1 当前进度

- S1 已完成：合成单跳/多目标/容量放大到 N≤128,K≤16,d≤32,M≤8；见 [E15 报告](memsoul-2.0-experiment-15-scale-up.md)。共享泛化保持；N 增大降低置信度；d 需与数据量匹配；M≤8 基本可容纳。
- S2 已完成：多跳/序列长度放大到 N=128,K=16,d=32,L≤16；hard top-1 可组合到 L=16，soft 随长度稀释；见 [E16 报告](memsoul-2.0-experiment-16-multihop-scale.md)。
- S3 已完成：固定 embedding 小型 Transformer/MoT；dense test 0.894，稀疏 top-2 0.784，MoE 0.805；B 对照 1.000；见 [E17 报告](memsoul-2.0-experiment-17-tiny-transformer.md)。
- S4 已完成：10-seed 确认、放大 baseline（B-MH/A/Hebbian/TTT/Titans）与 Level-1.5 报告；见 [Level-1.5 最终报告](memsoul-2.0-level1.5-report.md)。

## 1　候选方向与选择

用 `brainstorming-research-ideas` 的候选发散/收敛：

| 方向 | 价值 | 风险 | 选择 |
|---|---|---|---|
| D1：放大合成关系/多目标/多跳/序列任务 | 直接检验尺度、容量、干扰、路径组合 | 较低 | **核心** |
| D2：小型 Transformer/MoT-like 门控注意力 | 检验 B 是否能进入真实注意力结构，能否替代/补充 dense attention | 中 | **核心** |
| D3：固定预训练特征上的小规模自然任务 | 提高外部效度 | 高（任务/依赖/时间） | stretch，不阻塞主计划 |

选择 D1 + D2，D3 作为可选扩展。理由：

- **张力**：当前 B 的逐边局部记忆与共享参数效率之间存在张力；放大后要看局部记忆是否仍是必要的，以及单头共享算子在何时饱和。
- **简化检验**：E3 已经显示单关系任务不需要多头；放大后先测试单头，只有当多关系/多目标/长序列真的需要时才启用 B-MH。
- **失败边界**：N、M、hops 增大时，单头共享容量与 soft 多跳扩散应先出现边界；这是最有信息量的放大实验。

## 2　实验设计

采用 `experimental-design` 的原则：先定义单位、重复和对照，再跑。

### 2.1 实验单位与重复

- **独立实验单位**：一个 `(task instance, seed)`，不是单个查询对；同一任务中的很多查询不作为独立重复。
- 主要配置 5 seeds；最终确认/关键结论用 10 seeds。
- 同一 seed 在不同配置间配对（blocked by seed），降低任务生成和初始化方差。
- 每个配置固定训练/测试划分 seed、模型初始化 seed；结果保存 seed、配置、命令和版本。

### 2.2 放大轴（先单因子，后小因子设计）

第一阶段单因子扫描，其余保持基线：

- \(N \in \{32,64,128\}\)（可选 256）；
- \(K \in \{4,8,16\}\)；
- \(d \in \{8,16,32\}\)；
- 每行目标数 \(M \in \{1,2,4,8\}\)；
- 多跳 \(hops \in \{1,2,3,4\}\)；
- 序列长度 \(L \in \{4,8,16\}\)。

第二阶段只在小规模关键因子上做 \(2^k\) 或 \(3^k\) 因子设计，不跑爆炸全网格：

- gate：top-1 / top-4 / dense；
- temperature：0.1 / 0.2；
- type：private / tie；
- local rule：delta / Hebbian；
- head：1 / 4（仅在需要时）。

### 2.3 Transformer/MoT-like 块

- 固定 token embedding（随机固定或预训练固定），不训练表征；
- 训练 attention/MLP 的连接参数（Level-1 连接学习）；
- 深度 1–2 层，2–4 头，小 d_model；
- 对比：
  1. activation-gated typed attention（B 的嵌入）；
  2. dense softmax attention；
  3. MoT/MoE-like 路由（type/head router）；
- 任务：合成 key-value recall、induction/复制、多跳关系、带 distractors 的序列；
- 参数/状态/计算预算对齐；不把新模块当作原语的额外证据，除非用消融隔离。

### 2.4 对照与指标

- 对照：A 表格、B、B-MH、B-R、dense、top-1、Hebbian、TTT/Titans-like、外部查表。
- 指标：
  - in-rule / exception accuracy、target_p；
  - all-top-M、容量/干扰；
  - multi-hop hard/soft accuracy、路径消融；
  - active fraction、未激活写入量（locality）；
  - 参数量、状态量、计算量；
  - 序列任务 accuracy/长度泛化。
- 成功/失败判据：
  - 支持：B 在放大任务上保持共享泛化 + 局部学习优势；Transformer 门控相对 dense 在匹配预算下不显著弱，且激活更稀疏/局部学习仍有效；
  - 收窄：若 B 只在某些 N/M/hops 成立，明确边界；
  - 失败：若放大后共享泛化或局部学习优势消失，记录并改构造或收窄假设。

## 3　里程碑

| 里程碑 | 内容 | 产出 |
|---|---|---|
| S1 | 放大合成单跳/多目标/容量：N/K/d/M（已完成） | 尺度曲线、容量/干扰报告 |
| S2 | 多跳/序列 L=4–16，hops=1–4（已完成） | 路径组合、长序列/干扰报告 |
| S3 | 小型 Transformer/MoT-like 门控注意力（已完成） | B-Transformer、dense、MoT 对照 |
| S4 | 关键配置 10-seed 确认与结构修正（已完成） | 定稿报告、数学规格更新 |
| S4b（可选） | 固定预训练特征的小自然任务 | 外部效度报告（不阻塞主计划） |

## 4　交付物

- 新代码与配置：放大任务生成、tiny Transformer/MoT、指标/审计；
- 新结果与报告：`memsoul-2.0-level1.5-*.md`；
- 更新数学规格/核心原语，记录新边界和失败；
- 所有结果在 `memsoul-2.0` 分支，按里程碑 commit。

## 5　风险与停止条件

- tiny Transformer 在合成任务上可能训练不稳：先做小规模可学习性验证，再放大；不通过就回到 fixed-embedding 的 B-MH/B-R，不靠增加深度掩盖。
- 固定 token embedding 可能限制自然任务；如果任务需要训练表征，记录为 Level-2 边界，不偷偷训练。
- 5 seeds 方差可能很大：关键结论用 10 seeds；不显著就如实写。
- 计算时间：优先 CPU 可控的合成任务；GPU 仅用于小 Transformer 的必要扫描。
- 如果 S1/S2/S3 连续失败，停止放大并记录收窄后的原语适用范围。

## 6　参考

实验设计方法参考 Scientific Agent Skills 的 `experimental-design` 与 `brainstorming-research-ideas` 指引（Kassis et al., 2026, arXiv:2609.00065）。
