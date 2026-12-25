# Mem-soul 2.0 E63：TTT 学习率与灾难性遗忘边界

2026 年 12 月 25 日 · 5 seeds · GPU · 快速路径

## 1　目的

E62 中 full TTT（lr=1e-4）在连续漂移下没有出现灾难性遗忘；但用户担心的是“适应很快但遗忘很快”的旧单元。本轮扫描 TTT 学习率，找快适应—遗忘的边界，并与冻结 base T + local residual 对比。

## 2　设置

- E62 的 sequential drift 任务：hidden context，horizon=120；
- 30–59 mode0、60–89 mode1 漂移，90–119 return clean；
- 5 seeds，GPU，4 threads/seed，并行；
- TTT：每测试 episode 复制 base T，每步在线更新全部参数；
- lr ∈ {1e-5, 1e-4, 5e-4, 1e-3}；
- 对照：T_only 和 E62 的 T_local（eta=0.1，base T 冻结）。

## 3　结果（5 seeds 均值）

| 方法 | clean0 | drift0_mode0 | drift1_mode1 | return | return_mode0 | return_mode1 | return_mode2 |
|---|---:|---:|---:|---:|---:|---:|---:|
| T_only（E62） | 0.02671 | 0.04315 | 0.03548 | 0.02514 | 0.02594 | 0.02330 | 0.02616 |
| TTT lr=1e-5 | 0.02636 | 0.04119 | 0.03520 | 0.02191 | 0.02196 | 0.02130 | 0.02246 |
| TTT lr=1e-4 | 0.02874 | 0.03703 | 0.03715 | 0.01873 | 0.01724 | 0.01943 | 0.01951 |
| **TTT lr=5e-4** | **0.06211** | **0.06782** | **0.06434** | **0.04645** | **0.03707** | **0.05113** | **0.05115** |
| **TTT lr=1e-3** | **0.10558** | **0.09371** | **0.08630** | **0.07126** | **0.05270** | **0.08407** | **0.07702** |
| **T_local（eta=0.1）** | **0.02356** | **0.03588** | **0.03644** | **0.01542** | **0.01494** | **0.01594** | **0.01539** |

## 4　发现

1. **TTT 存在清楚的 plasticity–stability 边界：**
   - lr=1e-5：几乎不改变，clean/return 接近 T_only；
   - lr=1e-4：有改善，未见灾难性遗忘；
   - **lr=5e-4 和 1e-3：清洁/return 显著变差（clean0 0.062/0.106），出现明显灾难性遗忘。**
   这支持“高可塑性会快速适应但也快速遗忘”的旧单元担忧。
2. **T_local 没有崩溃：** clean0 0.02356、return 0.01542；base T 冻结且 residual 只做局部修正。
   这说明“冻结的稳定结构 + 局部动态 residual”可以在高可塑性对照下保留稳定知识。
3. **真值 + 动态记忆的叠加得到更清楚的支持：**
   - base T clean test 0.03349、mode probe 0.9968；
   - T_local 保留 base T，同时改善 drift/return；
   - TTT 高 lr 破坏 base T 结构后产生遗忘。
4. **结论仍有限：**
   - TTT lr 是扫出来的，尚未 validation 选择；
   - eta=0.1 也还没有 validation；
   - TTT 的遗忘可能是当前 lr 太大，不代表所有旧单元；
   - 只有一个任务/一个 drift 顺序。

## 5　速度

E63 使用 E61 的快速路径 + GPU；5 seeds 并行，TTT 4 个 lr 的总时间远小于旧慢路径。
具体 stage 中 base/EM/router 约 1.4/0.4/0.1 s 每 seed；TTT 四个 lr 是主要成本，但 GPU 上仍为秒级。

## 6　下一步

- 用 validation 选择 TTT lr 和 eta；
- 更强/多阶段漂移，验证遗忘边界；
- 比较 T_local 与 T_shared 在多阶段下；
- 把 fast pipeline + device_auto 合并成默认入口；
- 真实数据仍暂缓。

## 7　文件

- 实验：`experiments/exp63_ttt_lr.py`
- 结果：`experiments/results/exp63_ttt_lr_seed*.json`
- 相关：[E62](memsoul-2.0-experiment-62-forgetting.md)、[E60](memsoul-2.0-experiment-60-attribution-ext.md)
