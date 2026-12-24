# Mem-soul 2.0 真实世界模态验证计划

2026 年 12 月 24 日 · 目标域验证补充

## 1　目的

后续高维验证优先使用**真实世界的连续模态数据**：

- 视觉（视频/连续图像流）；
- 音频（波形/声谱图）；
- 触觉（机器人触觉/力/接触时序）；
- 多模态（视觉 + 触觉 + 本体感知 + 动作）。

这不是要把它们变成 LLM/VLM 的 token 上下文，而是把它们当作**连续时间序列/传感器流**，验证激活系统在真实世界子集上的在线预测、适应、记忆和路由。

## 2　选定的真实世界数据

### 视觉 + 机器人多模态（本地已有）

`/home/x/Xcode/data/robot_rlds/` 已存在真实机器人 RLDS 数据：

- **OXE**：约 87G，10 个数据集；
  - austin_buds, austin_sailor, austin_sirius, berkeley_fanuc_manipulation,
    berkeley_gnm_cory_hall, berkeley_gnm_sac_son, cmu_stretch, jaco_play,
    utaustin_mutex, viola；
- **DROID**：droid_100，约 2.1G；[DROID 官方](https://droid-dataset.github.io/)。

这些数据包含真实机器人视角的连续观测、本体状态/动作，是社区常用的真实机器人视觉+动作数据。

### 音频（选定）

- **ESC-50**：2,000 个 4 秒环境声片段，50 类，5 个官方 fold；社区标准环境声基准，真实录音。
  - 官方：[ESC-50](https://github.com/karolpiczak/ESC-50)
  - 用途：连续波形/log-mel 的下一帧预测、事件/变化检测、噪声下在线适应；不做语音转文字。
  - 许可证：整体 CC BY-NC（研究/非商业），需遵守原始文件许可。

### 触觉 + 视觉（选定）

- **Touch and Go**：真实配对视觉-触觉数据，13.9k 次触觉交互、约 4k 个物体，GelSight 触觉传感器；社区常用的 visuo-tactile 数据。
  - 官方：[Touch and Go](https://touch-and-go.github.io/)
  - 用途：视觉+触觉的连续接触/材料/滑移预测、跨模态路由；
  - 许可证：research-only（不可商用）。

### 视觉 + 音频 + 触觉/力 + 动作（选定，多模态）

- **RH20T**：真实机器人操作，超过 110k 条接触丰富的轨迹；包含视觉、力/力矩、音频、部分触觉、动作和机器人状态。
  - 官方：[RH20T](https://rh20t.github.io/)
  - 规模很大；先下载/使用一个 cfg 子集，不一次性全量下载；
  - 许可证：dual CC BY-SA 4.0 / CC BY-NC 4.0 风格（以数据集页面为准），研究使用。

### 默认优先级

1. **P0 smoke**：DROID-100 视觉+本体+动作；ESC-50 音频；Touch and Go 小规模视觉-触觉。
2. **P1 scale**：OXE 跨 embodiment；RH20T 的视觉+音频+力/触觉+动作子集。
3. **P2 optional scale-up**：AudioSet/FSD50K 等更大音频集（在 P0/P1 稳定后再考虑）。

### 当前环境依赖

- Emu3p5 环境有 `torch`/`torchvision`/`soundfile`，但**缺 TensorFlow/TFDS**；
  本地 OXE/DROID 是 TFRecord/RLDS，加载需要安装 `tensorflow-cpu` + `tensorflow_datasets`，或使用带 TF/TFDS 的独立环境；
- 音频侧当前也缺 `librosa`；
- 触觉/多模态数据需要先下载并确认字段对齐。

## 2.1　本地已有数据的定位

本地 OXE/DROID 是真实机器人视觉+本体+动作数据；音频和触觉数据目前本地不存在，需要从上述公开源补齐。

## 3　固定外部表征

为避免把表征学习混入机制验证：

- 视觉：使用冻结的预训练视觉编码器，或原始图像/固定降采样特征；
- 音频：使用固定 log-mel/波形窗口特征，不训练音频编码器；
- 触觉：使用固定触觉/力/本体特征；
- 所有 baseline 使用同一套冻结特征；
- 当前阶段不新增神经元、不训练表征。

注意：使用冻结视觉编码器不等于使用 VLM/LLM 上下文；我们没有文本 token、图像 token 对话或 VQA 目标。

## 4　任务设计

### 4.1 视觉 / 机器人视觉

- 输入：连续相机帧（+ proprioception/action）；
- 目标：下一状态/下一帧/短时 latent 预测，或在闭环中用于动作选择；
- 适应：新任务、新相机、新光照、新 embodiment；
- 指标：预测误差、闭环控制成本、适应速度、活跃路径比例、延迟。

### 4.2 音频

- 输入：连续波形/log-mel 帧；
- 目标：下一帧/事件预测、异常/变化检测、在线适应；
- 不是语音转文字；不是文本上下文；
- 指标：预测误差、变化响应时间、噪声下的稳定性、计算/延迟。

### 4.3 触觉 + 多模态

- 输入：真实触觉/力/接触时序 + 机器人视觉 + 本体 + 动作；
- 目标：接触/滑移/力预测、跨模态路由、传感器丢失/失效时降级；
- 指标：预测/控制误差、跨模态切换、对缺失模态的鲁棒性、在线适应。

## 5　对照与证据

- 相同冻结特征下比较：
  - 激活系统（local + fast trace + router）；
  - 共享权重 / TTT / 离线 MLP；
  - oracle context / oracle dynamics；
  - 缺失模态/无 fast trace/无 local 消融。
- 仍然使用 5 seeds，记录均值与方差。
- 评价不止 accuracy：还包括预测/控制误差、适应速度、恢复时间、活跃路径比例、延迟、状态/计算预算和长期稳定性。

## 6　与 LLM/VLM 的边界

- 不把视觉帧切成 token 做长上下文；
- 不使用图像-文本 QA、caption、VLM benchmark 作为主要证据；
- 不把长 sequence context 当作 scaling 目标；
- 重点是与物理时间同步的连续预测和闭环控制。

## 7　当前状态

- **用户优先级调整：当前暂停继续扩大真实高维数据测试；先完成底层计算逻辑/训练/优化基础。** 数据与计划保留，见 [基础工作优先](memsoul-2.0-foundation-priority.md)。
- 旧 goal 已暂停；已创建新的真实模态验证 goal（`goal-58a185d3-913a-4f65-b077-99f5513e4c6d`，128 轮）；
- 已建立真实机器人数据缓存：DROID droid_100 的 64×64 视觉/腕视/本体/动作；并用冻结 ResNet18 提取特征；
- E38（next-proprio）与 E39（next-vision）已完成：online local 在视觉+本体上有效，但冻结 ResNet + 线性模型没有超过 persistence/无视觉版本；
- E40（DROID MLP）也失败：MLP 测试 MSE 0.1839 vs persistence 0.0134（过拟合）；
- E41（ESC-50 音频）完成：next-frame / h5-delta 上 frozen ridge 与 online local 均超过 persistence，online local 稳定改善；
- 本地 DROID/OXE 可用；OXE/DROID 的 TFDS 可由 `/home/x/Xcode/New-IL/.venv` 读取；音频/触觉数据尚需下载；
- P0 进度：
  1. 已通过 `/home/x/Xcode/New-IL/.venv` 加载 DROID droid_100，并完成视觉+本体+动作缓存与冻结 ResNet 特征；
  2. ESC-50 已下载并完成固定 log-mel；E41 已完成 next-frame/h5-delta；
  3. 下一步：Touch and Go 小规模子集、RH20T 子集，以及 DROID 视觉的时序/非线性改造；
- 现有 E28–E37 的 2D 线性世界只是机制探针，不是真实模态验证。
