# Mem-soul 2.0 E65：跨 episode 的持续学习与灾难性遗忘

2026 年 12 月 25 日 · 5 seeds · GPU · 快速路径

## 1　目的

E62/E63 的漂移发生在 episode 内；E64 也主要测单 episode 内的保留。本轮把状态跨 episode 持续保留：

- TTT 权重跨 episode 累计更新；
- activation residual 跨 episode 持续；
- 观察同一模型在 clean → drift → clean 的持续流中是否遗忘。

这更接近“连续流、实时世界模型”的设定。

## 2　设置

- hidden context，horizon=120；
- 训练：80 clean episodes；
- 测试流：30 episodes：
  - 10 clean；
  - 10 **所有 mode** 漂移（A1/B1）；
  - 10 clean return；
- episode 之间不重置 TTT 权重、activation residual 或 local core 参数；
- 5 seeds，GPU，4 threads/seed，并行；
- T_local/ T_shared eta=0.2（E64 validation 选择）；
- TTT lr ∈ {1e-4, 1e-3}。

## 3　结果（5 seeds 均值）

| 模型 | clean | clean mode0 | clean mode1 | clean mode2 | drift | drift mode0 | drift mode1 | drift mode2 | return | return mode0 | return mode1 | return mode2 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| T_only | 0.02577 | 0.02703 | 0.02409 | 0.02619 | 0.03526 | 0.04631 | 0.03301 | 0.02648 | 0.02541 | 0.02698 | 0.02402 | 0.02522 |
| T_shared | 0.02019 | 0.01916 | 0.02101 | 0.02041 | 0.02564 | 0.02688 | 0.02446 | 0.02558 | 0.01975 | 0.01807 | 0.02047 | 0.02071 |
| **T_local** | **0.01088** | **0.00902** | **0.01189** | **0.01173** | **0.01833** | **0.01611** | **0.01946** | **0.01942** | **0.01196** | **0.01074** | **0.01268** | **0.01245** |
| local_only | 0.02092 | 0.01211 | 0.02663 | 0.02400 | 0.02241 | 0.01526 | 0.03234 | 0.01962 | 0.02187 | 0.01388 | 0.02404 | 0.02768 |
| TTT lr=1e-4 | 0.01297 | 0.01252 | 0.01295 | 0.01342 | **0.01424** | 0.01483 | 0.01529 | 0.01260 | 0.01230 | 0.01181 | 0.01236 | 0.01273 |
| TTT lr=1e-3 | 0.04664 | 0.03735 | 0.05161 | 0.05096 | 0.01823 | 0.02033 | 0.01850 | 0.01586 | 0.02172 | 0.02045 | 0.02202 | 0.02268 |

## 4　发现

1. **T_local 在跨 episode 持续流中仍最好地保留 clean/return。**
   clean 0.01088、return 0.01196；明显优于 T_shared（0.02019/0.01975）和 T_only（0.02577/0.02541）。
2. **TTT lr=1e-4 也与 T_local 接近，且 drift 更好（0.01424 vs 0.01833）。**
   在这个任务上，低 lr TTT 没有明显遗忘；T_local 在 clean/return 更好。
3. **TTT lr=1e-3 出现明显的跨 episode 遗忘：**
   clean 0.04664（约为 T_only 的 1.8 倍），return 0.02172；高可塑性破坏稳定结构。
4. **T_local 的局部 residual 不因持续漂移而崩溃。** base T 冻结 + per-mode residual，稳定结构得以保留。
5. **local_only 仍比 T_local 差，尤其 clean mode1/2 与 drift mode1。**
   没有 Transformer base 的纯局部核心不足。
6. **结论：** “真值/稳定结构 + 动态局部记忆”的双重叠加得到更强支持；高 lr TTT 是“快适应但遗忘”的旧单元，T_local 通过冻结 base T 避免了这一点。
7. **边界：** 只有 30-episode 流、一个漂移顺序、eta=0.2、两个 TTT lr；仍需更多任务。

## 5　速度

E65 使用快速 GPU 路径；5 seeds 并行。base T 约 4.1 s（5 任务并发）、EM 0.42 s、router 0.14 s；TTT 跨 30 episodes 是主要成本，但仍在秒级。

## 6　下一步

- 更多 episode、更多漂移阶段、跨任务验证；
- 把 T_local 与 T_shared/TTT 做参数/状态预算匹配；
- 验证 eta 0.2–0.5；
- 将 fast pipeline 与 device_auto 接入默认入口；
- 真实数据仍暂缓。

## 7　文件

- 实验：`experiments/exp65_continual.py`
- 结果：`experiments/results/exp65_continual_seed*.json`
- 相关：[E62](memsoul-2.0-experiment-62-forgetting.md)、[E63](memsoul-2.0-experiment-63-ttt-lr.md)、[E64](memsoul-2.0-experiment-64-validation.md)
