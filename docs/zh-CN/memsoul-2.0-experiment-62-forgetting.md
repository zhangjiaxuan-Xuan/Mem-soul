# Mem-soul 2.0 E62：连续漂移下的保留/遗忘测试（快速 GPU）

2026 年 12 月 25 日 · 5 seeds · GPU

## 1　目的

E60/E61 已经说明：

- base Transformer 学到了 hidden mode（probe ~0.997）；
- 冻结 base T + online residual 可以保留 clean 结构并适应 drift；
- 但 E60 的 drift 较弱，full TTT 也没有出现灾难性遗忘；
- 需要更强的顺序漂移测试：旧单元是否“适应快但遗忘快”。

## 2　任务设计

hidden context，horizon=120，训练 clean，测试 phase：

- 0–29：clean；
- 30–59：**mode 0** 漂移到 \(A_1,B_1\)；mode 1/2 保持 clean；
- 60–89：**mode 1** 漂移到 \(A_1,B_1\)；mode 0 回到 clean；
- 90–119：全部 clean（return）。

模型：

| 模型 | 说明 |
|---|---|
| T_only | 冻结 base Transformer |
| T_shared | T + 单个 online residual |
| T_local | T + 每个 mode 一个 online residual（eta=0.1） |
| local_only | 无 T；EM experts + router + online |
| full TTT | 复制 base T，每步在线更新全部参数（lr=1e-4） |

使用 E61 的向量化方式，GPU，4 threads/seed，5 seeds 并行。

## 3　结果（5 seeds 均值）

| 模型 | clean0 | drift_mode0 | drift_mode0_mode0 | drift_mode1 | drift_mode1_mode1 | return | return_mode0 | return_mode1 | return_mode2 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| T_only | 0.02671 | 0.03033 | 0.04315 | 0.02849 | 0.03548 | 0.02514 | 0.02594 | 0.02330 | 0.02616 |
| T_shared | 0.02309 | 0.02369 | 0.03375 | 0.02486 | 0.03827 | 0.01827 | 0.01754 | 0.01865 | 0.01861 |
| T_local | 0.02356 | 0.02383 | 0.03588 | **0.02315** | 0.03644 | **0.01542** | **0.01494** | **0.01594** | **0.01539** |
| local_only | 0.03289 | 0.03278 | 0.03624 | 0.03703 | **0.06145** | 0.02947 | 0.01821 | 0.04042 | 0.02979 |
| full TTT | 0.02874 | 0.02704 | 0.03703 | 0.02537 | 0.03715 | 0.01873 | 0.01724 | 0.01943 | 0.01951 |

base T clean test 0.03349；mode probe 0.9968。

## 4　发现

1. **base T 真值仍在。** mode probe 0.9968；clean test 0.03349。
2. **T+residual 在 clean、两种 drift、return 上都优于 T_only。**
   T_local 的 return 总体 **0.01542**，T_shared 0.01827，full TTT 0.01873，T_only 0.02514。
3. **更强的顺序漂移下，full TTT 仍未出现灾难性遗忘。**
   TTT clean0 0.02874（比 T_only 稍差），return 0.01873；
   它没有像“适应快但遗忘快”假设那样崩溃。说明至少这个 lr/task 下，旧单元的担忧不成立。
4. **局部的 per-mode residual 在这个设置下更好：**
   eta=0.1 时 T_local return 优于 T_shared；但两者在 drift_mode0_mode0 上 shared 略好（0.03375 vs 0.03588）。
5. **没有 base T 的 local_only 明显受损：**
   mode1 drift 失败到 0.06145，return_mode1 0.04042；支持“T 学到稳定结构 + residual 学动态记忆”的双层叠加。
6. **仍然不能下最终结论：**
   - TTT 只测 lr=1e-4；需要更高 lr 或更多阶段；
   - eta 仍来自测试条件，不是 validation；
   - 只有一个 drift 幅度/任务；
   - 当前 TTT 没有出现遗忘，但更强 continual 设置可能不同。

## 5　速度

E62 5 seeds GPU 并行，每 seed 阶段约为：

- base T 4.19 s（5 个 GPU 任务并发；单 task 约 1.5 s）；
- EM 0.41 s，router 0.14 s，eval 0.02 s；
- full TTT 8.02 s；
- probe 0.07 s。

## 6　下一步

- TTT lr 扫描（1e-5 / 1e-4 / 5e-4 / 1e-3）找“快适应但遗忘”的边界；
- 用 validation 选择 eta；
- 多阶段/更强 drift；
- 进一步优化 TTT 速度（当前是主要剩余时间）；
- 真实数据仍暂缓。

## 7　文件

- 实验：`experiments/exp62_forgetting.py`
- 结果：`experiments/results/exp62_forgetting_seed*.json`
- 相关：[E59](memsoul-2.0-experiment-59-attribution.md)、[E60](memsoul-2.0-experiment-60-attribution-ext.md)、[E61](memsoul-2.0-experiment-61-fast.md)
