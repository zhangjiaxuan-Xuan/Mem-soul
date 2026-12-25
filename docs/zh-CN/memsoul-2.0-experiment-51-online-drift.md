# Mem-soul 2.0 E51：在线局部适应在漂移下的优势

2026 年 12 月 25 日 · 基础工作优先 · 5 seeds · CPU

## 1　目的

前面的静态 hidden-context 任务中，standard Transformer 很强（0.03289），activation-only 最好到 0.03473。本轮验证 activation 的**在线局部学习**是否能在测试时 dynamics drift 下体现优势。

## 2　设置

- 连续切换线性动力学，3 modes，已知 context（cue 输入），horizon=40；
- 训练 80 clean episodes；测试 clean 和 **中段 drift**（t=20 后换成 \(A_1,B_1\)）各 40 episodes；
- 5 seeds，CPU；
- 模型：
  - standard Tiny Transformer（D=32、2 layers、4 heads、500 epochs），训练 clean，测试 frozen；
  - activation core：per-mode ridge experts，上下文已知；测试时比较 frozen 与 online local update：
    \[
    W_k\leftarrow W_k+\eta (y-\hat y)\phi^\top,
    \quad \eta=0.05
    \]
    只更新当前 mode 的 expert。

## 3　结果（5 seeds CPU）

| 模型 | clean MSE | drift MSE |
|---|---:|---:|
| standard Transformer（frozen） | 0.02805 | 0.02955 |
| activation frozen | 0.02771 | 0.02905 |
| **activation online local** | **0.00462** | **0.01145** |

## 4　发现

1. **静态预测时，activation frozen 与 Transformer 接近。** clean 0.02771 vs 0.02805；drift 0.02905 vs 0.02955。
2. **在线局部适应带来巨大改善。** clean 0.02771→0.00462；drift 0.02905→0.01145。
3. **在 drift 下，activation online 明显优于 frozen Transformer。** 0.01145 vs 0.02955；这说明“测试时继续更新当前 mode 的局部权重”是本任务中的一个真实优势。
4. **当前任务对 activation 有利。** 这是已知 context 的线性模式切换，activation 的结构正好匹配；但不能直接外推到 hidden context 或真实机器人。
5. **重要基线缺失：** Transformer 目前是 frozen 的；还没有做 TTT/在线微调基线。要证明优势，下一步必须加入 TTT（last-layer 或 all-parameter）并匹配预算。
6. **因果性：** online 更新只使用已观测的 \(y_t\)，预测 \(y_t\) 后才更新；没有使用未来信息。

## 5　下一步

- 加 TTT baseline；
- hidden context 下加 online local；
- 噪声/部分观测/传感器缺失；
- 漂移幅度、更新率 \(\eta\) 的 validation 选择；
- 真实数据继续暂缓。

## 6　文件

- 实验：`experiments/exp51_online_drift.py`
- 结果：`experiments/results/exp51_online_drift_seed*.json`
- 相关：[E44](memsoul-2.0-experiment-44-transformer-ladder.md)、[E48](memsoul-2.0-experiment-48-gru-hidden.md)
