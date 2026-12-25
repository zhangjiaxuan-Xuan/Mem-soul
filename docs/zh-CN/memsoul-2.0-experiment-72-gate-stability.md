# Mem-soul 2.0 E72：gate 稳定性：EM warm-up vs 多重启

2026 年 12 月 25 日 · 5 seeds · GPU · 快速路径

## 1　目的

E71 显示去掉 EM 后 joint gate+experts 训练不稳定（gate accuracy 0.63）。
本轮测试两种稳定化方案：

1. EM warm-up 后，gate+experts 联合 MSE 微调；
2. 无 EM，多重启，按 clean mixture MSE 选最佳。

## 2　设置

- base T 冻结；gate 输入 base T hidden；
- EM warm-up：EM experts + self-supervised gate，随后 W/gate 联合微调 100 epochs；
- 多重启：5 次随机 joint gate/experts 训练，按 clean mixture MSE 选最佳；
- 无真实 mode 标签、无 filter teacher；
- E65 30-episode stream；eta=0.2；
- 5 seeds，GPU。

## 3　结果（5 seeds 均值）

| 模型 | clean | drift | return |
|---|---:|---:|---:|
| T_only | 0.02577 | 0.03526 | 0.02541 |
| T_local_EMgate | 0.00568 | 0.00683 | 0.00711 |
| **T_local_EMwarm_joint** | **0.00563** | **0.00668** | **0.00706** |
| T_local_joint_restart | 0.01200 | 0.01331 | 0.01253 |

Gate stream accuracy（matched）：

- EM gate：0.9970；
- EM warm-up + joint：0.9980；
- 多重启选最佳：0.6353；各 seed 为 0.477、0.387、0.644、0.674、0.994。

## 4　发现

1. **EM warm-up 后联合微调稳定且略有提升。**
   gate accuracy 0.9970→0.9980；residual clean/drift/return 都略好。
2. **多重启没有解决问题。**
   按 clean mixture MSE 选择的最佳 restart gate accuracy 只有 0.6353；
   说明 mixture MSE 低不等于 gate 分化正确，选择准则不可靠。
3. **EM 仍是目前最稳定的初始化/分化机制。**
   E71 的去掉 EM 失败、E72 的 restart 失败都支持这一点。
4. **可以保留 EM warm-up，再联合微调**，作为当前默认方案：
   - 不放弃可学习性；
   - 保留 EM 的稳定对称性破缺；
   - 最终 gate 仍由训练决定。
5. **限制：** 只有 EM warm-up 100 epochs；没有验证其他 warm-up 长度/lr；只有一个任务。

## 5　下一步

- 更系统的 EM warm-up 长度/学习率；
- 更强可辨识性初始化或谱方法，减少对 EM 的依赖；
- validation 选择 EMwarm 的超参数；
- 真实数据仍暂缓。

## 6　文件

- 实验：`experiments/exp72_gate_stability.py`
- 结果：`experiments/results/exp72_gate_stability_seed*.json`
- 相关：[E71](memsoul-2.0-experiment-71-noem-gate.md)、[E70](memsoul-2.0-experiment-70-selfsup-gate.md)、[E35](memsoul-2.0-experiment-35-joint-experts.md)
