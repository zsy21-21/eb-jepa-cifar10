# eb-jepa · CIFAR-10 自监督训练记录：ResNet-18 vs ViT-L (300M)

在 [facebookresearch/eb_jepa](https://github.com/facebookresearch/eb_jepa) 的 `image_jepa` 示例上，用 **VICReg** 自监督目标从零训练 CIFAR-10 图像表示，并用线性探针（linear probe）评测。本仓库记录两套完整训练实验的配置、超参、日志结果与复现步骤：

- **ResNet-18**（11.17M 编码器）：在 Apple M4 Mac mini（MPS）上从零训练 300 轮 → 线性探针 **89.48%**
- **ViT-L / 约 300M**（302.53M 编码器）：在魔搭 ModelScope 免费 A10 24G 实例上从零训练 300 轮 → 线性探针 **80.23%**

> 本仓库是个人实验记录，不是 Meta 官方发布。训练代码基于 upstream eb_jepa（Apache-2.0），本仓库只放配置、文档与相对 upstream 的少量代码改动。

## 结果

| 模型 | 编码器 / 投影器参数 | 训练硬件 | batch | lr | 300 轮耗时 | 最终 val_acc | 最佳 val_acc |
|---|---|---|---|---|---|---|---|
| ResNet-18 + VICReg | 11.17M / 0.79M | Apple M4 Mac mini（MPS） | 64 | 0.075 | ≈ 24.9 小时（中途续训 1 次） | **89.48%**（Epoch 299） | 89.60%（Epoch 292） |
| ViT-L 300M + VICReg | 302.53M / 1.05M | 魔搭免费 DSH-GPU：A10 24GB | 128 | 0.15 | 纯算力 ≈ 11.4 小时（跨多次续训，12-17 10:18 → 12-18 14:09） | **80.23%**（Epoch 299） | 80.23%（Epoch 299） |

`val_acc`：冻结 encoder 输出的特征（ResNet 512 维 / ViT-L 1024 维），训练一个线性分类头，在 CIFAR-10 测试集（10,000 张）上的准确率。代码里沿用了 `val_acc` 的叫法，实际评测集是 CIFAR-10 的 **test split**（没有额外的验证集划分）。

训练过程里程碑（val_acc %）：

| Epoch | 0 | 49 | 99 | 149 | 199 | 249 | 299 |
|---|---|---|---|---|---|---|---|
| ResNet-18 | 37.89 | 70.83 | 77.23 | 83.04 | 86.15 | 88.56 | **89.48** |
| ViT-L 300M | 31.62 | 53.23 | 58.08 | 63.23 | 70.33 | 75.99 | **80.23** |

完整数据见 [docs/results.md](docs/results.md)。

### 两点观察

- 12M 的 ResNet-18 比 302M 的 ViT-L 高 9.25 个点。CIFAR-10 只有 32×32 分辨率，ViT 切 8×8 patch 后只有 16 个 token——小数据、低分辨率下，小卷积网络仍然是更划算的选择。
- ViT-L 到 300 轮时 val_acc 仍在缓慢上升（Epoch 295 → 299：80.02 → 80.10 → 80.15 → 80.14 → 80.23），没有出现饱和；300 轮大概率还没训到头，但我们没有继续跑。

## 这两个模型能用来做什么

**可以：**

- **CIFAR-10 10 类分类**：checkpoint 里自带线性探针头（`linear_probe_state_dict`），加载后可直接推理
- **特征提取**：冻结 encoder 输出 512 / 1024 维向量，做图片相似度检索、聚类、异常检测、embedding 可视化
- **迁移学习起点**：当其他 32×32 小数据集的预训练权重（线性探针 / 微调）
- **教学与对比实验**：同一套 VICReg 目标下 12M vs 300M 的参数效率对比；ViT 的 patch 级 attention 可视化
- **端侧 / 离线 demo 练习**：ResNet-18 很轻（12M 参数、权重 91MB），适合练 ONNX / CoreML 导出

**不适合：**

- **不是通用视觉模型**：只在 CIFAR-10（32×32 低分辨率）上自监督预训练，没见过 ImageNet 或高分辨率图；不能做 OCR、人脸识别、目标检测、视频理解，更不能生成图像
- **不适合当业务产品**：精度只对 CIFAR-10 有意义；也没有鲁棒性评测（CIFAR-10.1 / 腐蚀 / 对抗），不建议用在任何真实或安全相关的决策上

## 仓库结构

```
README.md                 本文件
MODEL_CARD.md             模型卡：训练细节、评测、用途边界、局限
docs/results.md           结果：里程碑、最佳点、耗时明细
docs/reproduce.md         复现指南：环境、数据准备、两条路线的命令、断点续训
configs/                  训练配置（OmegaConf YAML，直接可用）
  mac_full.yaml                  本机 MPS · ResNet-18 · 300 轮
  resume_full.yaml               本机 MPS · 从 latest.pth.tar 续训
  modelscope_vitl.yaml           云端 A10 · ViT-L 300M · 300 轮
  modelscope_vitl_resume.yaml    云端 A10 · 续训版
overrides/examples/image_jepa/
  main.py                 相对 upstream 改过：+ vit_l 分支、本地 npz 数据、MPS pin_memory 修复
  dataset.py              相对 upstream 改过：+ LocalCIFAR10（读本地 npz）
tools/convert_cifar_parquet.py   把 CIFAR-10 的 parquet 转成 cifar10_local.npz
LICENSE                   Apache-2.0（同 upstream eb_jepa）
```

## 快速开始

```bash
# 1) 取 upstream 代码
git clone https://github.com/facebookresearch/eb_jepa.git
cd eb_jepa

# 2) 合入本仓库的配置与改过的文件
cp <this-repo>/configs/*.yaml examples/image_jepa/cfgs/
cp <this-repo>/overrides/examples/image_jepa/main.py    examples/image_jepa/main.py
cp <this-repo>/overrides/examples/image_jepa/dataset.py examples/image_jepa/dataset.py

# 3) 准备数据（见 docs/reproduce.md：得到 datasets/cifar10_local.npz）
export EBJEPA_DSETS=<path-to-data-dir>

# 4) 选一条路线跑
python -m examples.image_jepa.main --fname examples/image_jepa/cfgs/mac_full.yaml         # 本机 MPS
python -m examples.image_jepa.main --fname examples/image_jepa/cfgs/modelscope_vitl.yaml  # 云端 CUDA
```

完整步骤（含中断续训、踩坑）见 [docs/reproduce.md](docs/reproduce.md)。

## 加载 checkpoint

存档文件是 PyTorch 字典，字段：

```python
import torch
ckpt = torch.load("latest.pth.tar", map_location="cpu", weights_only=False)
list(ckpt.keys())
# ['epoch', 'step', 'model_state_dict', 'optimizer_state_dict', 'scaler_state_dict',
#  'linear_probe_state_dict', 'linear_val_acc']
ckpt["epoch"], ckpt["linear_val_acc"]   # 299, 89.48（ResNet-18 版）
```

重建模型并复现评测（需要 upstream eb_jepa 的模型代码；本机实测 ≈ 89.48）：

```python
from torch.utils.data import DataLoader
from examples.image_jepa.main import ResNet18, ImageSSL
from examples.image_jepa.eval import LinearProbe, evaluate_linear_probe
from examples.image_jepa.dataset import LocalCIFAR10, get_val_transforms

model = ImageSSL(ResNet18(), features_dim=512, proj_hidden_dim=512, proj_output_dim=512)
model.load_state_dict(ckpt["model_state_dict"])
probe = LinearProbe(feature_dim=512, num_classes=10)
probe.load_state_dict(ckpt["linear_probe_state_dict"])

val = LocalCIFAR10("datasets/cifar10_local.npz", train=False, transform=get_val_transforms())
loader = DataLoader(val, batch_size=256, shuffle=False)
acc, loss = evaluate_linear_probe(model, probe, loader, torch.device("cpu"), use_amp=False)
print(acc)   # 89.48
```

ViT-L 版把 `ResNet18()` 换成下面的骨干、`features_dim=1024`：

```python
import torch.nn as nn
from torchvision.models import VisionTransformer
vit = VisionTransformer(image_size=32, patch_size=8, hidden_dim=1024,
                        num_layers=24, num_heads=16, mlp_dim=4096)
vit.heads = nn.Identity()
model = ImageSSL(vit, features_dim=1024, proj_hidden_dim=512, proj_output_dim=512)
```

## 权重文件

| 模型 | 文件 | 大小 | 说明 |
|---|---|---|---|
| ResNet-18 | `latest.pth.tar` | 91 MB | epoch=299，linear_val_acc=89.48，含 encoder + projector + optimizer + linear probe |
| ViT-L 300M | `latest.pth.tar` | 2.3 GB | epoch=299，linear_val_acc=80.23，同结构（含优化器状态，所以偏大） |

- ResNet-18 存档里还有 `epoch_50 / 100 / 150 / 200 / 250.pth.tar`
- ViT-L 存档每 20 轮一份：`epoch_20 … epoch_280`

**权重下载（魔搭 ModelScope 模型库）：** <https://modelscope.cn/models/zsy0515/eb-jepa-cifar10>

| 模型 | 仓库内路径 | 直链 |
|---|---|---|
| ResNet-18 | `weights/resnet18/latest.pth.tar` | <https://modelscope.cn/models/zsy0515/eb-jepa-cifar10/resolve/master/weights/resnet18/latest.pth.tar> |
| ViT-L 300M | `weights/vitl300m/latest.pth.tar` | <https://modelscope.cn/models/zsy0515/eb-jepa-cifar10/resolve/master/weights/vitl300m/latest.pth.tar> |

两份权重都只放了最终的 `latest.pth.tar`（epoch 299）。ResNet-18 的这份在工作区实测可加载复现 89.48%；ViT-L 300M 的是从云端训练目录原样取出的 2.43 GB 文件。

## 引用与致谢

- 训练代码与 `image_jepa` 示例：[facebookresearch/eb_jepa](https://github.com/facebookresearch/eb_jepa)（Meta AI / FAIR，Apache-2.0），论文 [arXiv:2602.03604](https://arxiv.org/abs/2602.03604)
- 自监督目标：VICReg（Bardes et al., 2022）
- 数据集：CIFAR-10（Krizhevsky, 2009）

## License

[Apache-2.0](LICENSE)（与 upstream eb_jepa 一致）。`overrides/` 下的 `main.py`、`dataset.py` 是 facebookresearch/eb_jepa 对应文件的修改版，原版权归 eb_jepa 作者所有（Apache-2.0）；其余文档与配置以同一许可发布。
