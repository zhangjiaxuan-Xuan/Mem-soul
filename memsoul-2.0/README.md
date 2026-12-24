# Mem-soul 2.0

本目录是 Mem-soul 2.0 的独立入口，对应 Git 分支 `memsoul-2.0`。旧版 Mem-soul 文档仍保留在 `docs/zh-CN/`，不与本目录混用。

## 当前状态

- 阶段：M0 原语与数学规格已完成初版；开始实现构造 A 与 Level-1 实验。
- 论文：实验完成前不写论文。
- 核心命题：每个神经元有一个类型化局部激活算子（静息态 \(r\) + 快痕迹 \(h\) + 概率门控 \(G\)）；它同时承担计算、记忆、局部学习和路由。第一阶段只做 Level 1：固定神经元/表征，验证激活路径作为记忆、衰减/重置、未激活不写入和推理期局部学习。

## 文档

- [记忆是激活状态](../../docs/zh-CN/memory-as-activation-state.md)：本体假设与六点原意。
- [Mem-soul 2.0 核心原语](../../docs/zh-CN/memsoul-2.0-core-primitive.md)：类型化局部激活算子、静息态+快痕迹、三层学习。
- [Mem-soul 2.0 数学规格](../../docs/zh-CN/memsoul-2.0-math-spec.md)：构造 A、Level-1 实验契约、指标与对照。
- [Mem-soul 2.0 计算化（早期形式化）](../../docs/zh-CN/memsoul-2.0-activation-state.md)：\(a,p,W,G\)、短/长程、沙漏；其中短/长已移交 mem-info。
- [相关工作与创新点定位](../../docs/zh-CN/related-work-activation-state-memory.md)：文献图谱、定位、baseline 与实验矩阵。
- [研究 goal 与最小实验](../../docs/zh-CN/memsoul-2.0-research-goal.md)：第一阶段实验契约、判据和里程碑。
- [长期实验与结构设计计划](../../docs/zh-CN/memsoul-2.0-long-term-experiment-plan.md)：从 A/B 到多头/Transformer、多跳/序列、结构迭代的完整实验计划。

## 计划中的代码布局

```
memsoul-2.0/
├── README.md
├── experiments/      # 实验入口、配置与结果
└── src/              # 模型、更新规则与任务
```

下一步是 `src/tlan.py`、`src/tasks.py` 和 `experiments/exp01_tlan.py`；每次实验记录 seed、配置、命令和结果，保证可复现。

## 边界

- 不新增外部记忆库、检索器或专门记忆模块来替代核心命题。
- 不把“记忆在模型内部”“只更新活跃路径”“快慢记忆”等已有先例当作主要贡献；主张是类型化局部激活算子这一共同原语。
- 不把“激活状态”写成狭义持续放电；状态包含静息态与激活痕迹。
- 第一阶段不研究短/长记忆分类、三系统对应、深度沙漏或新增神经元/表征学习。
- 所有 2.0 数学和代码只在本分支提交，避免与旧版本混淆。
