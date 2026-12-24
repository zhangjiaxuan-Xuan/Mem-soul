# Mem-soul 2.0 E41：ESC-50 真实音频下一帧/未来变化预测

2026 年 12 月 24 日 · 真实世界模态第二轮 · 5 seeds

## 1　目的

在真实音频数据上验证激活系统的在线局部适应，并与 DROID 视觉结果对照：

- 数据：ESC-50（2,000 个 5 秒环境声，50 类，5 个官方 fold；真实录音）；
- 固定表征：16 kHz、n_fft=1024、hop=256、64 mel bins 的 log-mel；
- 输入：当前 log-mel 帧（64 维）；
- 目标：
  1. next frame（下一帧 64 维）；
  2. horizon=5 的 future delta（\(m_{t+5}-m_t\)）；
- 比较：persistence、frozen ridge、per-clip online local adaptation；
- 5 seeds，80/20 clip 随机划分。

## 2　结果（5 seeds）

| 目标 | persistence | frozen ridge | online local |
|---|---:|---:|---:|
| next frame | 0.73466 | 0.71318 | **0.70711** |
| h5 delta | 4.07628 | 3.79120 | **3.58384** |

## 3　发现

1. **真实音频上，线性模型和 online local 都能超过 persistence。** next-frame 0.7347→0.7132→0.7071；h5 delta 4.0763→3.7912→3.5838。
2. **per-clip online local adaptation 在真实音频上有一致收益。** 相比 frozen 继续下降；虽然幅度不大，但方向稳定。
3. **与 DROID 视觉形成对照：** DROID next-vision 和 next-proprio 上，线性模型未能超过 persistence（或无视觉版本）；ESC-50 的下一帧/未来变化可被当前 log-mel 预测到一部分。说明难度与数据统计有关，不是所有真实模态都一样。
4. **这仍是简化设置：** 单帧输入、固定 log-mel、无 audio 编码器训练、无 hidden context/router/fast trace、无闭环；也不是“音频理解/分类”任务。
5. **边界：** 未加入 ESC-50 标签/类别作为 mode；未与强音频模型/TTT/MLP 全面对照；下一步需要更强基线和多模态。

## 4　下一步

- 在音频上加 fast trace、context/router、隐藏 context 和缺失/噪声；
- 把 DROID 视觉的失败与 ESC-50 的成功做机制比较：表征、时间尺度、自相关、维度；
- 补 Touch and Go 触觉与 RH20T 多模态；
- 保持固定外部表征，不训练编码器。

## 5　文件

- 数据准备：`experiments/prep_esc50.py`
- 实验：`experiments/exp41_audio_world.py`
- 结果：`experiments/results/exp41_audio_next_seed*.json`、
  `exp41_audio_h5delta_seed*.json`
- 数据缓存：`/home/x/Xcode/data/processed/esc50_mel`
