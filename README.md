# PARD-CLIP

**Policy-Adaptive Residual Decomposition for Robust Zero-Shot Recognition**

在 Tiny-ImageNet 上微调 CLIP ViT-B/32，研究对抗训练如何影响未见类别的零样本识别。评估时分别攻击原始特征头和语义特征头，避免把一个头上的迁移攻击当成另一个头的白盒结果。

| 模块 | 作用 | 实现 |
| --- | --- | --- |
| RSD | 分解语义特征与扰动相关特征，约束重建与一致性 | [训练入口](train/FT.py) |
| MCNI | 根据对抗图像与文本的失配程度调整逐样本噪声 | [训练入口](train/FT.py) |
| PATC | 使用 PPO 在训练过程中调整控制参数 | [控制器](train/patc.py) |

噪声模块采用受 SSNI 启发的 MCNI，不含反向扩散净化。训练只使用 Tiny-ImageNet，迁移评估覆盖另外 15 个数据集。数据、模型权重与日志不随仓库分发。

## 快速开始

使用 Linux、Bash 和单张 CUDA 显卡。原实验环境为 Python 3.12、PyTorch 2.5.1、torchvision 0.20.1、CUDA 12.4。在仓库根目录执行，按[数据布局](DATA_LAYOUT.md)准备数据，路径请使用绝对路径。

```bash
python -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
export DATA_ROOT=/path/to/data
export OUTPUT_ROOT=/path/to/outputs
bash scripts/smoke_test.sh
bash scripts/train_pard_clip.sh 0
```

检查脚本只验证语法与源数据目录。训练首次运行会下载 CLIP ViT-B/32 权重。默认使用 GPU 0、种子 0、10 个 epoch、批量 128，训练攻击为 PGD-2，半径和步长均为 1/255。检查点保存在 `$OUTPUT_ROOT/pard_clip`。

## 评估

指定可信的训练检查点和匹配的 OpenCLIP ViT-B/32 基础权重。两个输出头分别运行 PGD-100，半径为 1/255、2/255 和 4/255。

```bash
export CHECKPOINT=/path/to/checkpoint.pth.tar
export CLIP_WEIGHTS=/path/to/open_clip_model.safetensors
bash scripts/evaluate_16_datasets.sh 0 raw
bash scripts/evaluate_16_datasets.sh 0 semantic
```

默认每个数据集抽取 10%，Tiny-ImageNet 和 SUN397 各最多 1,000 张。全量评估前设置 `export EVAL_FRACTION=1 TINY_MAX_SAMPLES=0 SUN_MAX_SAMPLES=0`。报告结果时请注明样本范围、攻击预算和输出头。

[训练脚本](scripts/train_pard_clip.sh)列出全部训练参数；[评估入口](evaluation/eval_TGA.py)负责加载检查点和独立攻击。第三方代码来源见[说明](THIRD_PARTY_NOTICE.md)。

