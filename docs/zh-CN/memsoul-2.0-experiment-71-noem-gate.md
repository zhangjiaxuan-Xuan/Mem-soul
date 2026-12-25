# Mem-soul 2.0 E71：去掉 EM 后 joint gate/experts 训练

2026 年 12 月 25 日 · 5 seeds · GPU · 快速路径

## 1　目的

E70 的自监督 gate 仍依赖 EM experts 作为 teacher。为了进一步减少手工设定，本轮去掉 EM：

- gate 和 3 个 linear experts 从随机初始化开始；
- 仅用 clean 上的 mixture prediction MSE 联合训练；
- 不使用真实 mode 标签、EM 或 filter teacher；
- 测试 gate 是否稳定。

## 2　设置

- base T 冻结；gate 输入 base T hidden state；
- 3 个 experts \(W_k\) 随机初始化，与 gate 联合训练 500 epochs；
- loss = mixture prediction MSE；
- 用学到的 gate 选择 per-mode residual（eta=0.2）；
- 同一 run 内对比 EM expert + self-supervised gate；
- 5 seeds，GPU。

## 3　结果（5 seeds 均值）

| 模型 | clean | drift | return |
|---|---:|---:|---:|
| T_only | 0.02577 | 0.03526 | 0.02541 |
| **T_local_EMgate** | **0.00568** | **0.00683** | **0.00711** |
| T_local_jointgate | 0.01279 | 0.01415 | 0.01351 |

Gate stream accuracy（matched）：

- EM gate：**0.9970**；
- joint gate：**0.6306**；
- 各 seed joint gate：0.667, 0.391, 0.434, 0.667, 0.995。

## 4　发现

1. **直接联合训练 gate + experts 不稳定。**
   4/5 seeds 的 joint gate 只有 0.39–0.67；1 个 seed 达到 0.995。
2. **去掉 EM 后性能明显变差。**
   joint gate clean 0.01279、drift 0.01415、return 0.01351；
   EM gate 0.00568/0.00683/0.00711。
3. **这与 E35/E36 的 expert 对称性/信用分配问题一致。**
   只用 mixture MSE，gate 和 experts 容易退化/找不到稳定分化。
4. **EM 目前仍是稳定的初始化/分化机制。**
   但它会引入手工先验；下一步可以尝试：
   - 多次重启；
   - 谱/可辨识性初始化；
   - EM warmup + joint fine-tuning；
   - 约束 expert 更新或负载均衡（但 E36 的简单辅助损失失败过）。
5. **限制：** 只测一种 joint 训练配置/lr；可能有更稳定的训练方案；只有一个任务。

## 5　下一步

- 多重启或 EM warmup 后联合微调；
- 更系统的 expert 分化机制（谱/张量/可辨识性）；
- 继续保留 EM 作为强 baseline；
- 真实数据仍暂缓。

## 6　文件

- 实验：`experiments/exp71_noem_gate.py`
- 结果：`experiments/results/exp71_noem_gate_seed*.json`
- 相关：[E70](memsoul-2.0-experiment-70-selfsup-gate.md)、[E35](memsoul-2.0-experiment-35-joint-experts.md)、[E36](memsoul-2.0-experiment-36-joint-aux.md)
