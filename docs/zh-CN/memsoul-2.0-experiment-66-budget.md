# Mem-soul 2.0 E66：参数/状态预算匹配的 shared residual 对照

2026 年 12 月 25 日 · 5 seeds · GPU · 快速路径

## 1　目的

E64/E65 中 T_local 优于 T_shared，但二者 residual 预算不同：

- T_shared：1 个 residual，2×5 = 10 params/state；
- T_local：3 个 mode residual，3×2×5 = 30 params/state。

需要排除“只是 T_local 多 20 个参数”的解释。

## 2　预算匹配设计

| 模型 | residual 结构 | 参数/状态 |
|---|---|---:|
| T_shared | 1 个 2×5 residual | 10 |
| **T_shared_quad** | 1 个 2×15 residual，输入为当前 φ 的 5 个线性项 + 10 个两两乘积项 | **30** |
| **T_local** | 3 个 mode residual，每个 2×5 | **30** |
| TTT（E65） | 无 residual，在线更新 base T 全部参数 | base 29,570 |

T_shared_quad 与 T_local 的参数/状态预算相等，且同样使用当前步信息，不需要额外历史状态。base T 对 horizon=120 为 29,570 params；T_local 总参数 29,600，和 TTT 基本匹配。

## 3　结果（5 seeds 均值）

| 模型 | clean | drift | return |
|---|---:|---:|---:|
| T_only | 0.02577 | 0.03526 | 0.02541 |
| T_shared（10 params） | 0.02019 | 0.02564 | 0.01975 |
| **T_shared_quad（30 params）** | 0.02281 | 0.02935 | 0.02208 |
| **T_local（30 params）** | **0.01088** | **0.01833** | **0.01196** |

## 4　发现

1. **T_local 不是靠“多 20 个参数”取胜。**
   把 shared residual 扩到同样的 30 个参数（quadratic features）后，性能仍远差于 T_local。
2. **T_shared_quad 反而比 10-param T_shared 更差。**
   这可能是非线性特征引入额外方差/过拟合；但至少没有因为容量增加而追上 T_local。
3. **T_local 的优势更可能来自 per-mode state/更新，而不是总参数预算。**
4. **base T 与 TTT 的参数预算也接近：** base 29,570、T_local 29,600；因此 T_local 相对 TTT 的优势不能简单归因于参数量。
5. **限制：** 只有一个正式任务；quadratic 特征只是一种容量匹配方式；不同匹配方式可能给出不同结果；还没有 uniform vs split/不同 residual 形式的系统对照。

## 5　下一步

- 换更多预算匹配形式（lag features、multi-head shared residual、随机 projection）；
- 多任务/多漂移阶段重复；
- 把 T_local 的 per-mode state 和 router 质量做进一步因果分解；
- 真实数据仍暂缓。

## 6　文件

- 实验：`experiments/exp66_budget_control.py`
- 结果：`experiments/results/exp66_budget_control_seed*.json`
- 相关：[E65](memsoul-2.0-experiment-65-continual.md)、[E64](memsoul-2.0-experiment-64-validation.md)、[E62](memsoul-2.0-experiment-62-forgetting.md)
