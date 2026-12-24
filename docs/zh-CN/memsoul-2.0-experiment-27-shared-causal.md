# Mem-soul 2.0 E27：共享算子 A 的因果干预

2026 年 12 月 24 日 · 新 goal 第九轮 · 5 seeds

## 1　目的

补齐因果干预的共享算子一侧：对共享 \(A_{k1}\) 做 redirect / ablate / clamp，观察第一跳路由和两跳最终目标。

## 2　设置

- B 单头，N=32,K=4,d=8，top4,T=0.1，无 bias；one-hop 训练。
- 对每个 \((k1,k2)\) 各取 1 个 test 源，共 16 queries；base 第一跳 \(m_0\)，base 最终 \(m_0+shift_{k2}\)。
- 干预：
  - baseline；
  - redirect：\(A_{k1}\leftarrow A_{k1}+3 E_s E_e^T\)，\(e\) 为 base 第一跳 +5；
  - ablate：\(A_{k1}\leftarrow 0\)；
  - clamp high/low：\(A_{k1}\times 5\) / \(\times 0.2\)。
- 评估第一跳和两跳使用**共享算子的 raw argmax**，避免 gate 在 T=0.1 下饱和导致的 top-1 并列。
- 5 seeds。

## 3　结果（5 seeds）

| 干预 | first-hop correct | final hard acc |
|---|---:|---:|
| baseline | 1.000 | 1.000 |
| redirect A | 1.000 | 0.875 |
| ablate A | 0.025 | 0.013 |
| clamp A ×5 | 1.000 | 1.000 |
| clamp A ×0.2 | 1.000 | 1.000 |

## 4　发现

1. **共享 A 是第一跳计算的因果来源。** ablate \(A_{k1}\) 后，第一跳正确率从 1.000 掉到 0.025，两跳最终目标从 1.000 掉到 0.013。
2. **redirect A 可以改变第一跳。** rank-one 扰动后第一跳 1.000 选中 e；两跳最终目标 0.875（剩下 12.5% 是第二跳 A 在 e 源上的错误，不是 redirect 失败）。
3. **缩放 A 没改变行为**（×5/×0.2 都 1.000），说明当前训练解的符号/相对结构比整体尺度更重要；这与 gate 饱和一起说明“只放大分数”不等于改变路由。
4. **gate 饱和需要单独注意。** 在 T=0.1 下，top-1 gate 可能因饱和产生并列；raw argmax 的因果结果更干净。后续报告应同时给出 raw 和 gated 指标。

## 5　当前因果证据汇总

- **local 条目**：ablate/clamp low 使第一跳和最终同时下降；改变学习目标改变路由（E25）；
- **shared A**：ablate/redirect 改变第一跳；第二跳独立（E27）；
- **h**：fast-only 短延迟下可独立承载；有 local 时被掩盖（E23/E25）；
- 这说明计算、记忆、路由至少部分共享同一个激活状态/算子；不同自由度在时间/任务条件下显现。

## 6　下一步

- 对 gate 饱和做温度扫描，区分“分数变化”与“路由变化”；
- 参数严格匹配与多尺度/多任务；
- Router 不手工给特征、由训练自己学；
- 继续简化单元，删除无功能贡献的自由度。

## 7　文件

- 实验：`memsoul-2.0/experiments/exp27_shared_causal.py`
- 结果：`memsoul-2.0/experiments/results/exp27_shared_causal_seed*.json`
- 相关：E25 局部因果、E23 fast-only、E26 split 对照
