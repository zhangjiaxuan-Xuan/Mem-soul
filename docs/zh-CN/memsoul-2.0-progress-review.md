# Mem-soul 2.0 基础阶段复盘与方向讨论（截至 E57）

2026 年 12 月 25 日 · 分支 `memsoul-2.0` · goal 已暂停

## 0　当前快照

- 最新代码提交：`003984e`（E57 之后；本复盘文件另提交）。
- 工作区干净；当前没有运行中的训练任务。
- 原 goal `goal-58a185d3-913a-4f65-b077-99f5513e4c6d` 已 **paused**（round 16/128）。
- 真实高维数据验证保持暂停。
- 环境：项目级 `.venv`；当前基础实验默认 CPU；GPU 可用。
- 实验报告 56 份（E1–E17、E19–E57）；原始结果 JSON 约 800 个，位于
  `memsoul-2.0/experiments/results/`。
- 全部报告索引：[memsoul-2.0-experiment-index.md](memsoul-2.0-experiment-index.md)。
- 之前安排的 CPU/GPU 时间估算与自动设备选择任务已于 2026-12-25 10:00 触发并完成（E58，见 [设备选择报告](memsoul-2.0-device-auto.md)）。

## 1　项目逻辑（我目前理解的版本）

### 1.1 核心命题

激活系统不是给 Transformer 外挂的存储器，而是计算本身：

- **shared compute**：共享算子提供可泛化的共同结构；
- **local memory**：逐边/逐单元/逐 mode 的局部状态与修正；
- **online learning**：测试时继续根据预测误差更新局部参数；
- **fast trace / router**：短时状态与路由，把“当前激活什么”作为计算路径。

目标形态是：尽量少的共享骨架 + 少量可训练的内部动力学/路由/局部状态，尽量不手工指定哪个单元负责什么；统一是**功能统一**，不要求单一 kernel。允许快/慢、局部/共享、多因子/多路径，由训练决定。

### 1.2 两个层次

- **离散 Level-1/1.5（构造 B）**：固定概念 embedding；共享类型化双线性算子 \(A_k\)；
  逐边局部修正 \(\ell^{local}\)；timer 快痕迹 \(h\)；门控/稀疏激活。
  结论：B 在合成类型化关系任务上能泛化、能局部学习、能多跳；局部粒度优于共享 fast-weight。
  局限：固定表征、合成任务。
- **连续/激活单元（当前）**：连续传感器流；共享线性算子/专家、
  HMM/EM 式隐 context、可学习 router、快速状态、局部在线更新。
  当前原语不是单一已定型的 kernel；仍在用实验找“必须保留什么”。

### 1.3 目标域

实时世界模型 / 真实机器人；连续 sensorimotor 流；非平稳、噪声、传感器缺失；
不是 LLM/VLM 的 token/image context。约束：

- 不新增神经元；
- 不训练外部表征；
- 不写论文；
- 短/长记忆与三系统归 mem-info；
- 真实数据（DROID/OXE、ESC-50、Touch and Go、RH20T）计划保留但暂缓。

## 2　我做的修改

### 2.1 代码与实验

- 增加了 E19–E57 的实验脚本，覆盖：
  - 统一/拆分对照、参数匹配、因果消融；
  - 连续世界、闭环、hidden context、router、state；
  - EM/HMM-EM、Transformer 共同设计阶梯；
  - 在线局部适应、TTT、噪声/缺失状态。
- 当前 activation-only 核心脚本：E45/E47/E53/E56 系列。
- 结果全部保存在 `experiments/results/`，每个实验 5 seeds（部分探索性结果只在 seed0，报告里注明）。

### 2.2 协议与环境

- 建立 B0–B5 基线梯度和 5-seed 协议（见
  [research protocol](memsoul-2.0-research-protocol.md)）。
- 修正/加入：
  - 置换匹配指标，避免把 expert 标签置换误判为路由失败；
  - CPU/GPU 设备分开记录；
  - 固定数据切分、固定 seeds；
  - 实验后查文献并记录，不凭模型推理下结论；
  - h 状态在 episode 边界重置；这是 E22/E23 的重要修正。
- 项目 `.venv`：torch 2.8.0+cu128；TensorFlow 2.20；CPU 默认。
- 数据保留：DROID、ESC-50 缓存仍在；Touch and Go、RH20T 未下载。
- 新增 10:00 的 CPU/GPU 时间估算与自动设备选择 schedule；已于 10:00 执行 E58。

### 2.3 重要修正与失败记录

- **E35/E36**：随机初始化 joint experts + router，仅靠预测 MSE/负载均衡/多样性损失失败；专家对称性和信用分配是真实问题。
- **E37**：supervised expert warmup + frozen experts + raw router 可行；但 joint fine-tuning 退化。
- **E42/E43**：EM/HMM-EM 能恢复 mode，但**只能到置换**；原始 context accuracy 会误报。加入匹配指标后，CPU 结果显著低于 GPU 历史结果；固定设备很重要。
- **E44**：标准 Transformer 在 hidden-context 上已是强基线；activation-only 落后；addon/coded 无稳健收益。
- **E46/E48/E50**：增大 router 参数/深度反而退化；简单 GRU H=8 最好，说明不是容量问题。
- **E49**：直接 HMM filter gate 不够好；learned router 能超过 teacher。
- **E51/E53/E56**：测试时漂移/噪声/缺失下，activation 的在线局部适应明显优于 frozen Transformer 和简单 TTT。
- **E52/E54/E55/E57**：简单 full TTT 没追上 activation online；但 TTT 仍未完整调参。

## 3　实验数据

### 3.1 Level-1/1.5（E1–E17，合成任务，固定表征）

完整报告见 [Level-1 最终报告](memsoul-2.0-final-report.md) 与
[Level-1.5 报告](memsoul-2.0-level1.5-report.md)。

要点：

| 设置 | 关键结果 |
|---|---|
| B（共享类型化算子 + 逐边局部修正 + timer） | E2 静态 in-rule 1.00；局部后 in-rule/exception 1.00 |
| A 表格 vs B | A 静态 0.03；B 1.00（E2） |
| B-MH 多头 | 每类型 4 头与单头等价但约 4× 参数；共享头 + type router 在放大后 0.116 |
| 多跳 | hard top-1 到 L=16 仍 1.00；soft top-4 在 L=16 降到 0.844/0.868 |
| Tiny Transformer | dense 0.865（10 seeds）；B 1.000 |
| Hebbian baseline | 归一化 Hebbian one-hop 0.777；局部后 1.00 |
| TTT/Titans-like | 带例外 final exception 0.889/0.009；B 局部 1.00 |
| 外部查表 | held-out 0.01，不能泛化 |

边界：固定 embedding、合成关系任务；B 的优势不能直接外推到真实 Transformer/自然任务。

### 3.2 当前基础阶段（E19–E57）

完整数字见每份报告和结果 JSON；这里给出决定方向的里程碑。

| 实验族 | 结果与决策 |
|---|---|
| E19–E21 | 联合能力/内部动力学；E21 异常任务可学，但开始暴露 expert/router 问题 |
| E22–E27 | 可训练 fast trace、统一 vs split、参数/状态匹配、因果干预；统一门控不是必须，split 可行且更耗参数；局部因果成立 |
| E28–E31 | 连续世界、fast trace + 在线局部适应、闭环；局部在线更新有效 |
| E32–E37 | hidden context：handcrafted filter → learned router；EM 专家；joint training 失败；warmup 可行 |
| E38–E41 | 真实数据尝试（暂停）：DROID visual linear/MLP 不如 persistence；ESC-50 下一帧/未来变化有改善 |
| E42–E43 | EM/HMM-EM：mode 可恢复，置换匹配指标；CPU/GPU 结果差异大 |
| E44 | standard Transformer 0.03289；addon 0.03239；coded 0.03293；activation-only（E43）0.05452；oracle 0.03171 |
| E45–E50 | filter teacher 改善 router；增大容量/深度变差；1-layer GRU H=8（417 params）为最好 activation-only |
| E51–E57 | 在线局部适应在漂移/噪声/缺失下大幅优于 frozen Transformer 和简单 TTT |

### 3.3 当前最关键的三个数字

**静态 hidden context（clean，5 seeds CPU）：**

| 模型 | MSE |
|---|---:|
| E44 standard Transformer | **0.03289** |
| E45 tanh router H=16（430 params） | 0.03794 |
| E48 GRU H=8（417 params） | **0.03473** |
| E44 oracle ridge | 0.03171 |

**hidden context + drift（5 seeds CPU）：**

| 模型 | clean | drift |
|---|---:|---:|
| Transformer frozen | 0.03289 | 0.03156 |
| activation frozen | 0.03473 | 0.03159 |
| activation online local | **0.01116** | **0.01850** |
| hidden-context TTT（E54, lr=1e-4） | 0.03068 | 0.03111 |

**noise / mask（5 seeds CPU）：**

| 模型 | noise | mask |
|---|---:|---:|
| Transformer frozen | 0.04054 | 0.08794 |
| Transformer TTT | 0.03829 | 0.09062 |
| activation online local | **0.01869** | **0.05247** |

## 4　目前最重要的判断

1. **静态序列预测上，activation-only 还没有赢 Transformer。**
   best activation-only 0.03473 vs standard Transformer 0.03289；oracle 0.03171。
   增容量、增深度、改变 teacher、加 filter 教师都没有稳健超过它。
   因此目前不能说 activation 是更好的静态计算单元。

2. **在线局部适应是当前最明确的 activation 优势。**
   在已知/隐藏 context、漂移、噪声、缺失状态下，测试时更新当前 mode 的局部权重
   显著优于 frozen Transformer；简单 TTT 也追不上。
   这把“差异”从“静态模型容量”转向“测试时局部可塑性/局部记忆”。

3. **expert 对称性/可辨识性已经被工程处理，但没有变成理论证明。**
   EM/HMM-EM 能恢复 mode 到置换；匹配指标表明大部分问题来自置换；CPU/GPU 结果的不同说明设备和随机性必须控制。

4. **仍然有大量手工设定。**
   HMM-EM、causal-filter teacher、ridge expert 初始化、\(\eta\)、K、stay 等仍是手工/半手工的；
   与“尽量让训练决定”还有距离。

5. **真实数据目前不应继续。**
   DROID 视觉 linear/MLP 明显不如 persistence；ESC-50 有改进但只是固定特征上的小任务；
   在基础单元尚未定型、在线适应尚未和强 TTT 公平对齐前恢复真实数据，会把直觉压到不可归因的结果上。

## 5　方向修改建议（需要你决定）

### 选项 A（推荐）：把核心主张改成“在线局部适应/状态”，而不是“静态预测更强”

- 主基准从“clean hidden-context 下一状态”改成“连续非平稳流”：
  漂移、噪声、缺失、传感器失效、闭环、在线局部更新。
- 目标：在相同参数/状态/计算预算下，activation online 稳定优于
  **tuned TTT / strong Transformer**；静态任务只要求接近。
- 这样更贴合真实机器人世界模型，也解释目前数据。

### 选项 B：与 Transformer 共同设计，而不是替代它

- 用 Transformer 的 attention 做全局时序混合，用 activation 做局部快速状态/在线更新；
  明确二者职责；测试 L0–L3 阶梯。
- 风险：E44 的 coded/addon 没有收益；如果职责不清，会变成普通混合模型。
- 适合作为“强基线 + 混合对照”，不宜再作为唯一方向。

### 选项 C：现在恢复真实数据

- 不建议。当前还没有一个在匹配预算下稳定胜出的单元，
  真实数据也还没有能公平区分“表征、容量、在线适应”的协议。

### 继续基础阶段前的三个决策点

1. **主指标**：是否以 online adaptation 为主，而不是 static next-state？
2. **结构**：activation-only 继续追求胜 Transformer，还是先做 co-design（attention + local online）？
3. **手工成分**：EM/HMM/filter teacher 是接受为初始化/诊断，还是要改成完全可训练的 end-to-end？

### 我建议的下一步（如果选 A）

1. 固定一个**简单激活单元**：
   - 1-layer GRU H=8 router（417 params）+ 少量 per-mode experts；
   - 保留/去除 EM、filter teacher、ridge 初始化逐项消融；
   - 明确状态更新式与参数预算。
2. 建一个**强基线包**：
   - standard Transformer；
   - tuned TTT（lr/scope/optimizer）；
   - shared online linear/online ridge；
   - oracle mode/context；
   - 统一 vs split。
3. 在 hidden-context + drift/noise/mask、闭环、传感器缺失上做 5-seed 对照；
   只看匹配参数/状态/计算预算的结果。
4. 只有满足：**静态接近 Transformer + 非平稳/在线稳定优于 tuned TTT**，
   才恢复真实数据（先小规模 DROID/ESC-50，重新设计评测）。
5. 验证 `eta`、teacher、router、`K` 的 validation 选择，避免 test 调参。

## 6　10:00 的 schedule（已执行）

- `schedule-b51c354a-7a54-4a96-96cf-4d595493895c` 已于 10:00 触发；
- 已完成 E58：CPU/GPU 时间估算、GPU 优化、自动选设备、实际时间校准；
- 结果：[E58 设备选择报告](memsoul-2.0-device-auto.md)；
- 当前 goal 仍 paused，真实数据仍暂缓。

## 7　主要文件入口

- [实验索引](memsoul-2.0-experiment-index.md)
- [基础工作优先](memsoul-2.0-foundation-priority.md)
- [激活核心验证](memsoul-2.0-activation-core-validation.md)
- [Transformer 共同设计](memsoul-2.0-transformer-co-design.md)
- [研究协议](memsoul-2.0-research-protocol.md)
- [真实数据计划](memsoul-2.0-real-modality-validation.md)
- [Level-1 最终报告](memsoul-2.0-final-report.md)
- [Level-1.5 报告](memsoul-2.0-level1.5-report.md)
- 原始结果目录：`memsoul-2.0/experiments/results/`
