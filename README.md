<h1 align="center">Transformer From Scratch</h1>

<p align="center">
  使用 PyTorch 从零实现的机器翻译 Transformer 学习项目（默认配置为英译中）<br>
  <strong>Encoder–Decoder · ByteLevel BPE · Greedy Decoding</strong>
</p>

---

## 项目简介

项目支持通过 YAML 配置语言对和数据集，实现从数据读取、分词器训练、Transformer 训练，到测试集评估和交互式翻译的完整流程。当前默认配置使用 Hugging Face 的 `Helsinki-NLP/opus_openoffice` 英中平行语料，语言对为 `en_GB → zh_CN`。

| 模块 | 内容 |
| --- | --- |
| 模型 | Encoder–Decoder Transformer，包含多头自注意力、交叉注意力和前馈网络 |
| 分词 | 为配置中的源语言和目标语言分别训练 ByteLevel BPE tokenizer |
| 训练 | 可配置数据集划分、模型规模、训练轮数和断点续训 |
| 评估 | 在测试集上生成译文，并计算 CER 与 BLEU |
| 推理 | 使用贪心解码进行交互式翻译 |

## 模型结构

![Transformer 编码器—解码器结构图](docs/assets/transformer架构图.png)

模型由 `src/models/builder.py` 按配置组装；各网络组件与 Encoder、Decoder 层分别放在 `src/models/components/` 和 `src/models/layers/`。

## 快速开始

### 1. 创建环境并安装依赖

需要 Python 3.10 或更高版本。建议在虚拟环境中运行项目：

```bash
python -m venv .venv
```

Windows PowerShell：

```powershell
.venv\Scripts\Activate.ps1
```

Linux 或 macOS：

```bash
source .venv/bin/activate
```

安装依赖：

```bash
python -m pip install --upgrade pip
python -m pip install -r requirement.txt
```

依赖列表见 [requirement.txt](requirement.txt)。需要 GPU 时，可先安装与本机 CUDA 环境匹配的 PyTorch，再执行上述命令。以下命令均从项目根目录执行。

### 2. 启动训练

首次运行推荐使用小模型配置：

```bash
python -m src.main --mode train --config configs/small.yaml
```

`configs/small.yaml` 默认设置 `resume_from: "latest"`。如果当前没有检查点，首次训练前请将它改成 `null`；之后需要断点续训时，再设为 `"latest"`。

训练默认配置：

```bash
python -m src.main --mode train --config configs/default.yaml
```

| 配置 | Encoder / Decoder 层数 | `d_model` | Batch size | Epochs |
| --- | ---: | ---: | ---: | ---: |
| `small.yaml` | 2 / 2 | 256 | 2 | 2 |
| `default.yaml` | 6 / 6 | 512 | 8 | 20 |

第一次运行时，若本地没有数据集缓存，程序会从 Hugging Face 加载数据并保存到 `data_root/<数据集作者>/<数据集>/<配置名>/raw/<split>/`。当前配置对应 `data/corpora/Helsinki-NLP/opus_openoffice/en_GB-zh_CN/`。tokenizer 根据当前数据集、语言对和 `min_frequency` 保存在同一目录下的 `tokenizers/min_frequency_<值>/`，避免不同语料或 BPE 频次共用词表。训练按配置划分训练集、验证集和测试集；每轮结束后会在验证集上自回归生成译文并计算 CER、BLEU，训练结束时再加载验证损失最低的检查点评估测试集。验证集生成使用贪心解码，会增加每轮训练耗时。

#### 查看训练曲线

以 `small.yaml` 为例，训练后在项目根目录运行：

```bash
tensorboard --logdir outputs/small001/logs
```

启动后打开终端显示的 TensorBoard 地址（默认通常为 `http://localhost:6006`），进入 **Scalars** 页面查看：

| 曲线 | 含义 |
| --- | --- |
| `train/batch_loss` | 每个训练 batch 的损失 |
| `train/epoch_loss` | 每轮训练损失 |
| `validation/loss` | 每轮验证损失 |
| `validation/CER` | 每轮验证集字符错误率，越低越好 |
| `validation/BLEU` | 每轮验证集 BLEU，越高越好 |

使用 `default.yaml` 时，将日志目录换成 `outputs/default001/logs`。日志目录由配置项 `train.run_dir` 决定。

#### 导出 PNG 图片

如需将 TensorBoard 曲线保存为静态图片，运行：

```bash
python -m scripts.plot_metrics --run-dir outputs/small001
```

默认图片保存到 `outputs/small001/results/training_metrics.png`。也可以用 `--output` 指定其他路径：

图片包含 epoch 级训练/验证损失和验证集 CER/BLEU；更细的 `train/batch_loss` 可在 TensorBoard 的 Scalars 页面查看。旧版训练日志如果没有记录验证集 CER/BLEU，对应面板会显示 `No data`，需要用当前版本重新训练后才能绘制这些曲线。

```bash
python -m scripts.plot_metrics --run-dir outputs/small001 --output figures/small_metrics.png
```

### 3. 启动交互式翻译

训练完成并生成 `best_model.pt` 后运行：

```bash
python -m src.main --mode cli --config configs/small.yaml
```

程序默认从配置中的 `train.run_dir/checkpoints/best_model.pt` 加载检查点。也可以通过参数指定：

```bash
python -m src.main --mode cli --config configs/small.yaml --checkpoint outputs/small001/checkpoints/best_model.pt
```

输入 `/exit` 或 `/quit` 结束交互。

## 训练产物

产物保存在配置项 `train.run_dir` 指定的目录中。默认小模型运行目录为 `outputs/small001/`：

| 目录 | 内容 |
| --- | --- |
| `checkpoints/` | 每轮检查点和验证损失最低的 `best_model.pt` |
| `logs/` | TensorBoard 训练损失、验证损失和验证集 CER/BLEU |
| `results/` | 测试集预测、`test_metrics.json`，以及按需导出的 `training_metrics.png` |

## 项目结构

```text
transformer/
├── configs/             # 数据、模型和训练配置
├── data/
│   └── corpora/
│       └── <owner>/<dataset>/<config>/
│           ├── raw/              # 下载并缓存的数据集
│           ├── processed/        # 处理后数据目录
│           └── tokenizers/
│               └── min_frequency_<n>/
├── docs/                 # 项目说明与架构图
├── outputs/              # 检查点、日志和评估结果
├── scripts/              # 辅助脚本
│   ├── dataset_lengths.py
│   └── plot_metrics.py
└── src/
    ├── config.py         # 配置定义与加载
    ├── main.py           # 训练和翻译入口
    ├── data/             # 数据加载、划分和样本构造
    ├── tokenization/     # tokenizer 构建
    ├── models/           # Transformer、网络组件和层
    ├── training/         # 训练、验证和检查点管理
    ├── evaluation/       # 验证/测试评估与翻译指标
    │   ├── metrics.py
    │   ├── validation_metrics.py
    │   └── evaluate.py
    └── inference/        # 贪心解码与翻译接口
```

统计分词后样本长度：

```bash
python -m scripts.dataset_lengths --config configs/small.yaml
```

## 文档

- [Transformer 数学与实现说明](docs/transformer.md)
