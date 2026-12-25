# Mem-soul 2.0 项目环境与 CPU/GPU 约定

2026 年 12 月 24 日

## 1　项目级环境

项目使用独立虚拟环境，不依赖全局 conda/python：

- 环境目录：`/home/x/Xcode/Mem-soul-2.0/.venv`
- 管理工具：`uv`
- Python：3.12.12
- PyTorch：`2.8.0+cu128`
- CUDA：可用，设备 `NVIDIA GeForce RTX 5080`
- TensorFlow：`2.20.0`、TensorFlow Datasets：`4.9.10`
- 音频：`torchaudio 2.8.0`、`soundfile`、`librosa`
- 版本清单：[requirements.txt](../../requirements.txt)

`.venv/` 与 `.env` 已加入 `.gitignore`；不要提交环境目录或本地环境文件。

## 2　`.env` 的用途

`.env` 只存运行参数，不存任何密钥，当前内容：

```text
CUDA_VISIBLE_DEVICES=0
MEMSOUL_DEVICE=cpu
MEMSOUL_ENV=.venv
```

当前基础测试阶段 `MEMSOUL_DEVICE=cpu`；真实数据阶段可切换为 `cuda` 做速度基准。

`.env.example` 提交到仓库，`.env` 仅本地保留。

## 3　使用方式

```bash
cd /home/x/Xcode/Mem-soul-2.0
source .venv/bin/activate
python memsoul-2.0/experiments/exp42_em_experts.py --seed 0
```

或直接：

```bash
.venv/bin/python memsoul-2.0/experiments/exp42_em_experts.py --seed 0
```

如需读取 `.env`：

```bash
set -a; source .env; set +a
```

## 4　CPU/GPU 使用约定

- **当前基础测试阶段：默认 CPU**，避免小模型逐 step Python 循环的 kernel launch 开销；统一记录 `device=cpu`；
- **真实世界数据阶段：做 CPU/GPU 速度基准**，比较实际 wall time、吞吐和显存，谁快用谁；最终模型仍需 CUDA 兼容；
- 脚本应读取 `MEMSOUL_DEVICE`（默认 `cpu`；可设 `cuda`/`auto`），并打印/记录实际 device；
- 数据、模型、优化器、评估张量必须移到同一 device；
- 不应使用全局 conda 环境或 `Emu3p5`/`New-IL` 的解释器运行项目实验；
- 不在小模型上强行使用 GPU，也不因 GPU 慢而放弃 CUDA 兼容性；
- 跨设备比较结果时必须固定 device，避免把数值/随机性差异误读为算法差异。

验证：

```bash
.venv/bin/python -c "import torch; print(torch.__version__, torch.cuda.is_available(), torch.cuda.get_device_name(0))"
```

## 5　数据与环境的分离

- 大型数据放在 `/home/x/Xcode/data/`，不放进 `.venv` 或 git；
- DROID 缓存：`/home/x/Xcode/data/processed/droid_mini_64_resnet`；
- ESC-50 缓存：`/home/x/Xcode/data/processed/esc50_mel`；
- 项目代码与结果只保留轻量 json/report；
- 真实数据仍暂缓，等基础工作结束后再恢复。

## 6　自动设备选择（E58）

- 新增 `memsoul-2.0/src/device_auto.py` 与
  [E58 设备计时实验](memsoul-2.0-device-auto.md)；
- 在训练/验证前用固定形状 probe 估算 CPU、CUDA eager、CUDA compile、compile+AMP，
  按 `校准因子 × 预测时间` 选择；估计器包含 data prep、首 epoch、steady epoch 和 validation；
- E58 在 E44 standard Transformer 上实际选中 **CUDA compile reduce-overhead**：
  实际 0.573 s vs CPU 2.271 s；未校准 probe 则先选 CUDA eager；
- 校准因子保存在 `memsoul-2.0/experiments/results/device_calibration.json`，
  后续实验自动读取；单任务/单 seed 因子有波动，需多任务/多 seed 校准；
- 当前 `.env` 仍保留 `MEMSOUL_DEVICE=cpu`，旧实验 E1–E57 的结果也标注为 CPU；
  后续是否全面把默认切到“探测后选择”留待方向讨论。
