# Mem-soul 2.0 项目环境与 GPU 约定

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
MEMSOUL_DEVICE=cuda
MEMSOUL_ENV=.venv
```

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

## 4　GPU 运行约定

- 所有训练/验证/实验默认使用 CUDA；
- 脚本必须打印并记录 `device`（`cuda`/`cpu`）；
- 数据、模型、优化器、评估张量必须移到同一 device；
- 不应再使用全局 conda 环境或 `Emu3p5`/`New-IL` 的全局解释器运行项目实验；
- 若 CUDA 不可用，脚本应显式报错或记录 fallback，不要静默在 CPU 上长时间运行。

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
