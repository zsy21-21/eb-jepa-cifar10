# 模型卡：CIFAR-10 VICReg 自监督模型（ResNet-18 / ViT-L 300M）

最后更新：2026-12-18

## 基本信息

| | ResNet-18 版 | ViT-L 300M 版 |
|---|---|---|
| 开发者 | 个人开发者（GitHub [@zsy21-21](https://github.com/zsy21-21)） | 同左 |
| 模型类型 | 自监督表示模型（ImageSSL = 骨干 + VICReg 投影器），附线性探针分类头 | 同左 |
| 骨干网络 | ResNet-18（conv1 改 3×3/s1/pad2，去掉 maxpool，fc=Identity），输出 512 维 | torchvision `VisionTransformer`：hidden 1024，24 层，16 头，MLP 4096，patch 8（4×4=16 token），输出 1024 维 |
| 参数量 | 编码器 11,168,832 + 投影器 790,016 ≈ 11.96M | 编码器 302,527,488 + 投影器 1,052,160 ≈ 303.58M |
| 自监督目标 | VICReg（std 1.0 / cov 80.0 / lmbd 10.0） | 同左 |
| 训练数据 | CIFAR-10 训练集 50,000 张 32×32 图像（自监督不使用标签） | 同左 |
| 训练框架 | [facebookresearch/eb_jepa](https://github.com/facebookresearch/eb_jepa) `image_jepa`（Apache-2.0）+ 本仓库 `overrides/` 的少量改动 | 同左 |
| 训练硬件 | Apple M4 Mac mini（PyTorch MPS，fp32） | 魔搭 ModelScope 免费 DSH-GPU 实例：NVIDIA A10 24GB，Ubuntu 22.04 / CUDA 13.0.3 / Python 3.12 / PyTorch 2.13.0 / bf16 AMP |
| 训练轮数 | 300 | 300 |
| 随机种子 | 42 | 42 |
| 许可证 | Apache-2.0 | Apache-2.0 |

## 使用了哪些数据

- **CIFAR-10**（Krizhevsky, 2009）：10 类自然小图（飞机、汽车、鸟、猫、鹿、狗、蛙、马、船、卡车），32×32 分辨率。
  - 训练：50,000 张；评测：官方 test split 10,000 张（代码里叫 `val_acc`，没有单独切验证集）。
  - 自监督损失不使用标签；标签只用于在线训练的线性探针（特征 `detach()` 后接 `nn.Linear`）。
  - 数据来源：Hugging Face 镜像的 CIFAR-10 parquet（`train.parquet` / `test.parquet`），经 `tools/convert_cifar_parquet.py` 转成本地 `cifar10_local.npz`。

## 训练配置

| | ResNet-18 版 | ViT-L 300M 版 |
|---|---|---|
| 配置文件 | `configs/mac_full.yaml` | `configs/modelscope_vitl.yaml` |
| 投影器 | 512→512→512 三层 MLP + BatchNorm + ReLU | 1024→512→512（`proj_hidden_dim=512, proj_output_dim=512`） |
| 优化器 | LARS（eta 0.02，momentum 0.9，clip_lr，bias/BN 不减权） | 同左 |
| 学习率 | 0.075（原默认 batch256/lr0.3，按 batch64 线性缩放） | 0.15（batch128 线性缩放） |
| 权重衰减 | 1e-4 | 1e-4 |
| 学习率调度 | Warmup 10 轮（起始 3e-5）+ 余弦退火到 0 | 同左 |
| batch size | 64（781 batch/轮，drop_last） | 128（390 batch/轮，drop_last） |
| 精度 | fp32（`use_amp: false`，MPS 不用 AMP） | bf16（`use_amp: true`，`dtype: bfloat16`） |
| 线性探针 | 512→10，LARS lr 0.1，与主模型联合训练，梯度不回传到特征 | 1024→10，同左 |
| 数据增广（双视图各自随机） | RandomResizedCrop(32, scale 0.2–1.0) → ColorJitter(0.4/0.4/0.2/0.1, p=0.8) → Grayscale(p=0.2) → Solarization(p=0.1) → HFlip(p=0.5) → ToTensor → Normalize | 同左 |
| 评测变换 | ToTensor → Normalize | 同左 |
| 权重保存 | 每 50 轮 + 每轮覆盖 `latest.pth.tar` | 每 20 轮 + `latest.pth.tar` |
| 耗时 | 约 4.5–5 分钟/轮，总计 ≈ 24.9 小时（中间中断续训 1 次） | 约 137 秒/轮，纯算力 ≈ 11.4 小时（跨多次续训） |

## 评测

**协议**：线性探针（linear probe）。冻结 encoder，用 `nn.Linear(features_dim, 10)` 在 CIFAR-10 test split（10,000 张）上测准确率；每一轮训练结束后评测一次。

**结果（单种子 seed 42，未跑多种子方差）**

| 模型 | 最终 val_acc（Epoch 299） | 最佳 val_acc | 备注 |
|---|---|---|---|
| ResNet-18 + VICReg | 89.48% | 89.60%（Epoch 292） | 已在本机用 CPU 重新加载 checkpoint 复评，得到 89.48，与日志一致 |
| ViT-L 300M + VICReg | 80.23% | 80.23%（Epoch 299） | 训练末尾仍在上升，未饱和 |

**里程碑 val_acc（%）**

| Epoch | 0 | 49 | 99 | 149 | 199 | 249 | 299 |
|---|---|---|---|---|---|---|---|
| ResNet-18 | 37.89 | 70.83 | 77.23 | 83.04 | 86.15 | 88.56 | 89.48 |
| ViT-L 300M | 31.62 | 53.23 | 58.08 | 63.23 | 70.33 | 75.99 | 80.23 |

**没有做的事**：kNN 评测、微调评测、CIFAR-10.1 等鲁棒性测试、跨数据集迁移、可视化分析、多种子重复。

## 预期用途（Intended Use）

- CIFAR-10 10 类分类的线性探针推理（checkpoint 自带 `linear_probe_state_dict`）
- 冻结 encoder 提取 512 / 1024 维图像特征，做检索、聚类、相似度、异常检测
- 作为 32×32 小数据集的预训练起点（线性探针 / 微调）
- 教学、复现、对比实验（同一 VICReg 目标下 12M vs 300M 的参数效率）
- ViT-L 的 patch 级特征 / attention 可视化

## 不适用范围（Out-of-scope）

- 任何通用视觉任务：高分辨率图像、ImageNet 级分类、目标检测 / 分割、OCR、人脸识别、视频
- 图像生成 / 多模态
- 任何真实业务或安全关键决策；模型只在 32×32 CIFAR-10 上验证过
- 不要把 val_acc 当作"对任意图片的准确率"

## 局限与已知问题

1. **领域极窄**：只在 CIFAR-10（32×32、10 类）上自监督预训练；换个数据集或分辨率基本不可用。
2. **单种子**：只跑了 seed 42，没有方差估计；训练曲线有 ±0.2 左右的正常波动（ResNet 最后 10 轮 89.39–89.60）。
3. **ViT-L 未训到饱和**：Epoch 249 → 299 仍从 75.99 涨到 80.23，最后几轮 80.02 / 80.10 / 80.15 / 80.14 / 80.23 仍在新高；300 轮是我们的算力上限，不是最优轮数。
4. **不是无中断连续训练**：
   - ResNet-18 在 Epoch 125 后中断，第二次从 `latest.pth.tar` 恢复后跑完（`load_checkpoint` 返回 epoch+1，所以接着是 Epoch 126）；模型、优化器、scaler、线性探针状态都恢复了。
   - ViT-L 在魔搭免费实例上因单次 4 小时上限被关掉多次，每次重开实例后从 `latest.pth.tar` 继续；同样恢复模型/优化器/scaler/线性探针。学习率调度器 `WarmupCosineScheduler` 是 epoch 的纯函数（`step(epoch)` 现算 lr），不需要额外状态，续训不影响它。
5. **超参未做系统搜索**：lr 只按线性缩放规则从 upstream 的默认值推的（batch256/lr0.3 → batch64/lr0.075、batch128/lr0.15），没有调过。
6. **存档偏大**：checkpoint 里存了 fp32 模型权重 + LARS 的 momentum buffer（各约一半），ViT-L 单份 2.3 GB；没有导出精简的纯权重 / safetensors / ONNX。
7. **`overrides/main.py` 的 wandb 分支**：upstream 的 `wandb` import 被删掉了，但保留的 `if wandb_run: wandb.log(...)` 在 `logging.log_wandb: true` 时会有 NameError；我们的配置里 `log_wandb: false`，不受影响。
8. 没有做任何鲁棒性、公平性、校准评测；也没有分析 CIFAR-10 本身带来的偏差。

## 伦理与合规

- 模型只认识 CIFAR-10 的 10 种低分辨率物体，不涉及个人数据、人脸或敏感属性。
- 训练数据为公开学术数据集 CIFAR-10，遵循其原始许可（研究/教学用途）。
- 请求方不应将本模型用于任何对个人有影响的自动化决策。

## 复现与其它文件

- 复现步骤：[docs/reproduce.md](docs/reproduce.md)
- 结果明细：[docs/results.md](docs/results.md)
- 训练配置：`configs/*.yaml`
- 代码改动说明：见 [docs/reproduce.md](docs/reproduce.md) 的「相对 upstream 的改动」一节
- 上游项目：facebookresearch/eb_jepa · arXiv:2602.03604 · Apache-2.0

## 引用

如果你要引用这套实验或对应的上游代码：

```bibtex
@misc{eb_jepa_cifar10_runs,
  author = {zsy21-21},
  title  = {eb-jepa CIFAR-10 self-supervised training records: ResNet-18 vs ViT-L 300M},
  year   = {2026},
  url    = {https://github.com/zsy21-21/eb-jepa-cifar10}
}
```

上游 EB-JEPA：Basile Terver et al., *EB-JEPA: Energy-Based Joint-Embedding Predictive Architectures*, arXiv:2602.03604（[https://github.com/facebookresearch/eb_jepa](https://github.com/facebookresearch/eb_jepa)）。
