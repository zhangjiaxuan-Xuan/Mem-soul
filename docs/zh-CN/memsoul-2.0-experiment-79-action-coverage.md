# Mem-soul 2.0 E79：动作分布覆盖对闭环控制的影响

2026 年 12 月 25 日 · 5 seeds · GPU · 快速路径

## 1　目的

E77 的训练动作是 \(N(0,0.5)\)，但闭环候选动作按 \(N(0,1)\)（截断到 [-2,2]）采样。
本轮把训练动作的标准差增加到 1.0，测试动作分布覆盖是否改善闭环控制。

## 2　设置

- 与 E77 相同：hidden context，3 modes，horizon=40，t=20 drift；
- 训练 80 clean episodes，动作 \(\mathcal N(0,1.0)\)；
- 10 test episodes/seed；32 candidate actions；
- T_local / T_only；eta=0.2；
- 对照是 E77（action_std=0.5）和 oracle；
- 5 seeds，GPU。

## 3　结果（5 seeds 均值）

| 模型 | pre | post | final | action energy |
|---|---:|---:|---:|---:|
| E77 T_local (std=0.5) | 0.21735 | 0.15346 | 0.06189 | 1.68759 |
| **E79 T_local (std=1.0)** | 0.24302 | **0.09955** | **0.05279** | **1.32336** |
| E77 T_only (std=0.5) | 0.68184 | 0.53605 | 0.32413 | 2.55131 |
| E79 T_only (std=1.0) | 0.57756 | 0.55060 | 0.42923 | 1.88491 |
| oracle（E77） | 0.06532 | 0.01694 | 0.00720 | 0.10751 |

## 4　发现

1. **动作分布覆盖对 T_local 有帮助但不均匀。**
   post 0.153→0.0996、final 0.0619→0.0528、action energy 1.69→1.32；
   但 pre 0.217→0.243，略差。
2. **对 T_only 反而变差。**
   final 0.324→0.429；说明动作覆盖不是简单“更宽就好”，可能改变了控制可达性/候选动作分布。
3. **T_local 仍明显优于 T_only 和 TTT。**
   T_local final 0.0528；T_only 0.429；E78 的 TTT final 0.38–0.96。
4. **oracle 仍是明显上界。**
   final 0.0072 vs T_local 0.0528。
5. **这说明需要真正的 closed-loop data/DAGGER，而不是简单扩大动作方差。**
6. **限制：** 只有 std=1.0 一个条件；没有 DAGGER；候选动作分布仍固定；no TTT validation。

## 5　下一步

- 用 E77/E79 控制器收集闭环数据做 DAGGER；
- 比较 random action 与 closed-loop action 的训练效果；
- TTT/安全约束/跟踪任务；
- 真实数据仍暂缓。

## 6　文件

- 实验：`experiments/exp79_action_coverage.py`
- 结果：`experiments/results/exp79_action_coverage_seed*.json`
- 相关：[E77](memsoul-2.0-experiment-77-closed-loop.md)、[E78](memsoul-2.0-experiment-78-closed-ttt.md)、[E31](memsoul-2.0-experiment-31-closed-loop.md)
