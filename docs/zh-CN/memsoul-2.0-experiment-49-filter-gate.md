# Mem-soul 2.0 E49：直接 HMM filter gate 与 teacher 诊断

2026 年 12 月 25 日 · 基础工作优先 · 5 seeds · CPU

## 1　目的

E45 用因果 HMM filter posterior 作为 router 的辅助 teacher，router 从 0.05452 改善到 0.03794。本轮检查：

- 如果直接把 filter gate \(f_t\) 当作 gate（不训练 router），效果如何？
- teacher 本身是不是瓶颈，还是 learned router 才是关键？

## 2　设置

- 与 E45/E48 相同：HMM-EM experts、隐藏 context、80/40 episodes、horizon=40；
- direct filter gate：在线使用因果 filter posterior 预测/更新，无 learned router；
- learned router：GRU H=8 为当前最好（E48 0.03473），tanh H=16 为 E45；
- 5 seeds CPU。

## 3　结果（5 seeds）

| 模型 | MSE | matched context acc |
|---|---:|---:|
| direct causal filter gate（HMM filter，无 router） | 0.05062 | 0.639 |
| E45 tanh router H=16 | 0.03794 | 0.874 |
| E48 GRU router H=8 | **0.03473** | **0.956** |
| E44 standard Transformer | **0.03289** | — |

seed0 的 full-posterior teacher 探索：router 0.03721（不优于 causal filter teacher 的 0.03592；仅探索）。

## 4　发现

1. **直接使用 filter gate 不够好。** MSE 0.05062、matched 0.639，明显差于 learned router；filter teacher 本身不是强 gate。
2. **learned router 能超过 teacher。** 训练 router 后 0.03794（H=16）/0.03473（H=8），比直接 filter gate 更好；说明 router 不是单纯模仿 teacher。
3. **teacher 质量不是唯一瓶颈。** full posterior teacher 的 seed0 探索也未改善；更关键的是 router 的架构/训练。
4. **standard Transformer 仍最好。** 0.03289；activation-only 最好 0.03473（GRU H=8）。
5. **边界：** direct filter gate 用同样的 EM experts；没有在线测试漂移；full posterior 只做 seed0 探索。

## 5　下一步

- 固定 GRU H=8 继续做 teacher 类型/validation 对照；
- 考虑更强 router 结构（attention router）或更适合 activation 的任务（在线漂移/新 mode），而不是继续调节 teacher；
- 真实高维数据继续暂缓。

## 6　文件

- 实验：`experiments/exp45_router_filter.py`（新增 direct filter gate、`--target full` 诊断）
- 结果：`experiments/results/exp49_filtergate_seed*.json`
- 相关：[E45](memsoul-2.0-experiment-45-router-filter.md)、[E48](memsoul-2.0-experiment-48-gru-hidden.md)
