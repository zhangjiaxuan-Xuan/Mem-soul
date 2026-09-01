# Mem-soul

Mem-soul 是一个关于动态长期记忆的 idea 存档。

这不是正式的学术发表，而是一个公开保存想法、笔记和直觉的地方。目的不是宣称已经证明了什么，而是把方向保存下来，让感兴趣的人快速读懂，也许能找到愿意一起实现其中某些部分的合作者。

## 用大白话说这个想法

很多记忆系统更像静态数据库：存进去，找相似项，需要时删掉旧内容。

Mem-soul 想探索另一种图景：

**记忆是一个活的系统。**

在这个图景里，记忆一直在变化。每一个时刻都会有东西写回记忆库。检索不是固定 top-k，而是跟当前任务有关的局部检索。遗忘也不只是“这个条目分数低所以删除”，而更像是一条记忆逐渐离开了当前整个记忆系统的形状。

有趣的地方在于：记忆、检索、写入、清晰度、衰减和价值感可能是连在一起的。一条记忆如果稳定、清晰、容易和其他记忆连接，并且被反复使用，它就应该衰减得更慢。但它也不应该永生，而是仍然随着整个系统缓慢变化。

## 为什么可能有意义

- 它把长期记忆看成连续过程，而不是普通向量数据库。
- 它区分自然感官记忆和经过处理的语义/动作记忆。
- 它认为反复使用可以让记忆更稳定，但不会让记忆冻结。
- 它探索“价值感”是否可以从记忆的稳定性、清晰度、连续性、新异性、冲突和衰减风险中自然形成。
- 它可能为构建更有长期记忆能力的智能体提供一个方向。

## 文档

英文版本：

- `docs/en/mem-base-concept.md`：完整动态记忆概念。
- `docs/en/mem-base-simple.md`：简化后的最小版本。
- `docs/en/mem-base-value.md`：从记忆中形成价值概念。
- `docs/en/mem-new-multimodal.md`：多模态记忆扩展。

中文版本：

- `docs/zh-CN/mem-base-concept.md`
- `docs/zh-CN/mem-base-simple.md`
- `docs/zh-CN/mem-base-value.md`
- `docs/zh-CN/mem-new-multimodal.md`
- `docs/zh-CN/query-adaptive-self-descriptive-memory-graph.md`：查询自适应的
  自描述记忆图（QASDMG）理论草案，研究检索轨迹如何反向塑造访问图，并将高价值的
  多跳联想编译为可追溯的访问捷径。

实践理论分支：

- `docs/en/mem-comet-practice/`：来自 Soul 实践和实验的新 Mem-Comet 理论，
  不改写原始的 `docs/en/mem-comet.md`。

## License

本项目使用 MIT License。详见 `LICENSE`。
