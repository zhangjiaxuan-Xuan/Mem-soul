# Mem-soul 2.0 E50：两层 GRU router 对照

2026 年 12 月 25 日 · 基础工作优先 · 5 seeds · CPU

## 1　目的

E48 中 1-layer GRU H=8 是当前最好的 activation-only（0.03473）。本轮检查增加深度（2 层 GRU）是否能进一步改善 context 路由。

## 2　结果（5 seeds CPU）

| Router | 参数 | router MSE | matched context acc |
|---|---:|---:|---:|
| E48 1-layer GRU H=8 | 417 | **0.03473** | **0.956** |
| **E50 2-layer GRU H=8** | 849 | 0.03868 | 0.884 |
| E44 standard Transformer | 27,010 | 0.03289 | — |

## 3　发现

1. **增加深度没有改善，反而退化。** 0.03473→0.03868，matched 0.956→0.884。
2. **在这个隐藏 context 任务上，1-layer、小 hidden 的 GRU 是目前最好的 activation-only。** 结构简洁性比容量/深度更重要。
3. **standard Transformer 仍略优。** 0.03289 vs 0.03473；差距约 5.6%。
4. **边界：** 只测 2 层、H=8；没有 validation 选择；没有真实数据/在线漂移。

## 4　下一步

- 固定 1-layer GRU H=8，做 validation 选型与 teacher 对照；
- 更重要的是寻找 activation memory/online learning 具备优势的任务（漂移、新 mode、传感器失效），而不是继续堆 router；
- 真实高维数据继续暂缓。

## 5　文件

- 实验：`experiments/exp50_gru_layers.py`
- 结果：`experiments/results/exp50_gru_l2_seed*.json`
- 相关：[E48](memsoul-2.0-experiment-48-gru-hidden.md)、[E44](memsoul-2.0-experiment-44-transformer-ladder.md)
