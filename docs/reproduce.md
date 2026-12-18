# 复现指南

本仓库记录两条训练路线：**本机 Mac（MPS）ResNet-18** 与 **魔搭 ModelScope 免费 A10（CUDA）ViT-L 300M**。两条路线用的是同一份 upstream 代码 + 本仓库的少量改动 + 一份 YAML 配置。

## 0. 总览

```bash
# 1) 取 upstream
git clone https://github.com/facebookresearch/eb_jepa.git
cd eb_jepa

# 2) 合入本仓库的改动与配置
cp <this-repo>/overrides/examples/image_jepa/main.py    examples/image_jepa/main.py
cp <this-repo>/overrides/examples/image_jepa/dataset.py examples/image_jepa/dataset.py
cp <this-repo>/configs/*.yaml examples/image_jepa/cfgs/

# 3) 准备数据（§2）→ datasets/cifar10_local.npz
export EBJEPA_DSETS=<eb_jepa>/datasets

# 4) 选一条路线（§3 / §4）
```

## 1. 环境

| | 本机路线（ResNet-18） | 云端路线（ViT-L 300M） |
|---|---|---|
| 机器 | Apple M4 Mac mini（arm64） | 魔搭 ModelScope 免费 DSH-GPU 实例 |
| 显卡 | Apple MPS（无独立显存） | NVIDIA A10 24GB |
| 系统 / 镜像 | macOS | Ubuntu 22.04，镜像 `ubuntu22.04-cuda13.0.3-py312-torch2.13.0-1.40.1` |
| Python / PyTorch | 3.12.12 / torch 2.15.0，torchvision 0.29.2 | Python 3.12 / torch 2.13.0（镜像自带） |
| 安装 | `python -m venv .venv && source .venv/bin/activate && pip install -e .` | 镜像已带 torch；把 `eb_jepa` 放到 `/mnt/workspace/eb_jepa` 并 `pip install -e .` |

> upstream `pyproject.toml` 写的是 `torch==2.6.0`；我们实测用的是 torch 2.15.0（本机）与 2.13.0（云端），都能跑。
> 不需要 wandb（配置里 `log_wandb: false`）；若装依赖时被 `wandb[media]` 等大包卡住，只装 `torch torchvision fire omegaconf tqdm pandas pyarrow pillow` 也够跑 image_jepa。

### 相对 upstream 的改动（都在 `overrides/` 里）

**`examples/image_jepa/main.py`**

1. **新增 `vit_l` 分支**（upstream 只到 `vit_b`）：
   ```python
   features_dim = 1024
   model_kwargs = dict(image_size=32, patch_size=8, hidden_dim=1024,
                       num_layers=24, num_heads=16, mlp_dim=4096)
   backbone = VisionTransformer(**model_kwargs); backbone.heads = nn.Identity()
   ```
   实测编码器 **302,527,488** 参数（+ 投影器 1,052,160）。
2. **本地 npz 数据**：把 `torchvision.datasets.CIFAR10(root=..., download=True)` 换成 `LocalCIFAR10(Path(data_dir) / "cifar10_local.npz")`，数据目录取 `EBJEPA_DSETS` 环境变量（缺省 `datasets/`）。
3. **`pin_memory` 仅 CUDA 开**：`pin_mem = device.type == "cuda"`（MPS / CPU 不支持）。
4. 删掉了顶部的 `import wandb`（`log_wandb: false` 时不用；注意若真开 wandb，`if wandb_run: wandb.log(...)` 会 NameError，需要自己补 import）。

**`examples/image_jepa/dataset.py`**

- 新增 `LocalCIFAR10` 类：从 `cifar10_local.npz` 读 `train_data / train_labels / test_data / test_labels`，返回 PIL Image + label，接口同 torchvision 的 CIFAR10。（原来的增广、`ImageDataset` 未动。）

## 2. 数据准备：`cifar10_local.npz`

训练脚本只认 `$EBJEPA_DSETS/cifar10_local.npz`。npz 结构：

| key | shape / dtype | 说明 |
|---|---|---|
| `train_data` | (50000, 3072) uint8 | 3×32×32，CHW 展平（R\|G\|B 通道各自 32×32 行优先） |
| `train_labels` | (50000,) int64 | 0–9 |
| `test_data` | (10000, 3072) uint8 | 同 train_data |
| `test_labels` | (10000,) int64 | 0–9 |

**方法 A（我们用的，国内网络友好）**：下载 CIFAR-10 的 Hugging Face parquet（`train.parquet`、`test.parquet`，hf-mirror 即可）放到 `datasets/raw/`，然后：

```bash
python tools/convert_cifar_parquet.py
# -> datasets/cifar10_local.npz（约 170 MB）
```

**方法 B（能直连 torchvision 下载时）**：

```bash
python - <<'EOF'
import numpy as np
from torchvision.datasets import CIFAR10

tr = CIFAR10(root="./cifar10_raw", train=True, download=True)
te = CIFAR10(root="./cifar10_raw", train=False, download=True)

def pack(d):
    x = d.data.transpose(0, 3, 1, 2).reshape(len(d), -1).astype(np.uint8)  # HWC -> CHW -> flat
    y = np.array(d.targets, dtype=np.int64)
    return x, y

x, y = pack(tr); xt, yt = pack(te)
np.savez_compressed("datasets/cifar10_local.npz",
                    train_data=x, train_labels=y, test_data=xt, test_labels=yt)
EOF
```

然后：

```bash
export EBJEPA_DSETS=<绝对路径>/datasets
```

## 3. 路线 A：本机 Mac（MPS）· ResNet-18 · 300 轮

**配置**：`configs/mac_full.yaml`（复制到 `examples/image_jepa/cfgs/`）

| 项 | 值 |
|---|---|
| device / AMP | mps / `use_amp: false`（fp32） |
| batch / workers | 64 / 0（781 batch/轮，drop_last） |
| model | `resnet`（ResNet-18 改：conv1 3×3/s1/pad2、无 maxpool、fc 去掉 → 512 维） |
| projector | 512→512→512（3 层 Linear+BN+ReLU） |
| loss | VICReg：std 1.0 / cov 80.0 / lmbd 10.0 |
| optim | LARS，lr 0.075（batch64 线性缩放，默认是 256/0.3），wd 1e-4，warmup 10 轮 + cosine |
| epochs / save | 300 / 每 50 轮 + latest |
| seed | 42 |

**启动**：

```bash
export EBJEPA_DSETS=<eb_jepa>/datasets
caffeinate -i .venv/bin/python -m examples.image_jepa.main \
  --fname examples/image_jepa/cfgs/mac_full.yaml >> datasets/full_train.log 2>&1 &
```

- 预计 **4.5–5 分钟/轮**，300 轮 ≈ 22–25 小时（M4，MPS 上 bs64）。我们实测两段合计 24.9 小时。
- 实验目录自动生成为 `checkpoints/image_jepa/dev_<MM-DD_HH-MM>/resnet_vicreg_proj_bs64_ep300_ph512_po512_std1.0_cov80.0_seed42/`。
- 日志每轮一行：`📊 [Epoch N/300] loss=… | val_acc=… | lr=… | time=…s`，`grep val_acc datasets/full_train.log` 即可看曲线。

**中断后续训**：把 `configs/resume_full.yaml` 里 `meta.model_folder` 改成你的实验目录（绝对路径），然后：

```bash
caffeinate -i .venv/bin/python -m examples.image_jepa.main \
  --fname examples/image_jepa/cfgs/resume_full.yaml >> datasets/full_train.log 2>&1 &
```

- `load_model: true` + `load_checkpoint: latest.pth.tar` → 恢复 model / optimizer / scaler / linear_probe。
- `load_checkpoint()` 返回 **checkpoint.epoch + 1**，所以从下一轮继续（我们在 Epoch 125 后中断，续训后第一条日志是 Epoch 126，没有重跑）。
- 学习率调度是 epoch 的纯函数（`WarmupCosineScheduler.step(epoch)`），不需要恢复状态。
- `optim.epochs` 仍然是 300，所以续训会一直跑到 `Epoch 299` 并打印 `Training completed!`。

## 4. 路线 B：魔搭 ModelScope 免费 A10 24G · ViT-L 300M · 300 轮

**准备**：

- 云端目录：代码 `/mnt/workspace/eb_jepa`，数据 `/mnt/workspace/data/cifar10_local.npz`
- 把 `configs/modelscope_vitl.yaml` 与 `configs/modelscope_vitl_resume.yaml` 放到 `examples/image_jepa/cfgs/`

**配置**（`configs/modelscope_vitl.yaml`）

| 项 | 值 |
|---|---|
| device / AMP | cuda / `use_amp: true`，`dtype: bfloat16` |
| batch / workers | 128 / 4（390 batch/轮） |
| model | `vit_l`：hidden 1024、24 层、16 头、mlp 4096、patch 8（16 个 token）→ 302.5M 编码器 |
| projector | 1024→512→512（`proj_hidden_dim: 512, proj_output_dim: 512`） |
| loss | VICReg：std 1.0 / cov 80.0 / lmbd 10.0 |
| optim | LARS，lr 0.15（batch128 线性缩放），wd 1e-4，warmup 10 + cosine |
| epochs / save | 300 / 每 20 轮 + latest |
| seed | 42 |

**启动（首次）**：

```bash
cd /mnt/workspace/eb_jepa
export EBJEPA_DSETS=/mnt/workspace/data
nohup python -m examples.image_jepa.main \
  --fname examples/image_jepa/cfgs/modelscope_vitl.yaml >> /mnt/workspace/vitl300_train.log 2>&1 &
tail -f /mnt/workspace/vitl300_train.log
```

- **约 137 秒/轮** → 300 轮纯算力 ≈ 11.4 小时。
- 实验目录会自动生成在 `checkpoints/image_jepa/dev_<启动时间>/vit_l_vicreg_proj_bs128_ep300_ph512_po512_std1.0_cov80.0_seed42/`，每 20 轮一个 `epoch_N.pth.tar`（各 2.3 GB）+ 每轮覆盖 `latest.pth.tar`。

**免费实例会被自动关闭 → 续训**：单次运行上限约 4 小时（长时间无操作也会关）。重新打开 GPU 实例后：

```bash
cd /mnt/workspace/eb_jepa
export EBJEPA_DSETS=/mnt/workspace/data
pgrep -af image_jepa        # 先确认没有还在跑的旧进程
nohup python -m examples.image_jepa.main \
  --fname examples/image_jepa/cfgs/modelscope_vitl_resume.yaml >> /mnt/workspace/vitl300_train.log 2>&1 &
tail -c 1500 /mnt/workspace/vitl300_train.log | tr '\r' '\n' | tail -3
```

- `modelscope_vitl_resume.yaml` 与 `modelscope_vitl.yaml` 超参一致，仅多了：
  ```yaml
  meta:
    model_folder: /mnt/workspace/eb_jepa/checkpoints/image_jepa/dev_2026-12-17_10-18/vit_l_vicreg_proj_bs128_ep300_ph512_po512_std1.0_cov80.0_seed42
    load_model: true
    load_checkpoint: latest.pth.tar
  ```
  `model_folder` 换成你自己的实验目录即可。
- 我们这趟因 4 小时上限被关了多次，每次都用上面的命令续（12-17 10:18 首次启动 → 12-18 14:09 完成）。

## 5. 预期结果

| 模型 | 我们跑出的最终 val_acc | 备注 |
|---|---|---|
| ResNet-18 | 89.48%（best 89.60 @ Epoch 292） | 已重新加载 checkpoint 复评一致 |
| ViT-L 300M | 80.23%（best 80.23 @ Epoch 299） | 单轮抖动大，看 10 轮均值（Epoch 290–299 ≈ 80.0）；末尾仍在上升 |

单种子（seed 42），没有多种子方差；复现时数值会有 ±0.2 量级的正常波动（ViT-L 的单点波动更大）。

## 6. 常见问题

| 现象 | 原因 / 处理 |
|---|---|
| `FileNotFoundError: .../cifar10_local.npz` | 没设 `EBJEPA_DSETS`，或没做 §2 的转换 |
| MPS 上报 pin_memory 相关错误 / 很慢 | 确认用了 `overrides/main.py`（`pin_mem = device.type == "cuda"`）与 `use_amp: false` |
| Mac 跑着跑着断了 | 合盖/睡眠会中断；用 `caffeinate -i` 并接电源；断了就按 §3 续训 |
| 续训后第一条日志是 Epoch N+1 | 正常：`load_checkpoint()` 返回 `epoch + 1` |
| 魔搭实例起不来 | 免费资源紧张时会报「当前 GPU 资源使用人数较多，请稍后重试」，稍后再点「启动」 |
| 魔搭实例又被关了 | 正常（单次 4h 上限）；重开实例后跑 §4 的 resume 命令 |

## 7. 本仓库不含

- 权重文件与训练日志原文（体积大；见 Releases / 外部下载链接）
- upstream eb_jepa 的完整代码（请从 github.com/facebookresearch/eb_jepa 克隆）
