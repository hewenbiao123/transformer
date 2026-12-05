"""统计分词后的长度；从项目根目录运行 python -m scripts.dataset_lengths --config configs/small.yaml。"""

import argparse
from dataclasses import dataclass
from pathlib import Path

from datasets import Dataset as HFDataset
from tokenizers import Tokenizer, decoders, models, pre_tokenizers, trainers
from tqdm import tqdm

from src.config import DataConfig, ModelConfig, TokenizerConfig, load_config
from src.data.builder import get_dataset_raw
from src.tokenization.builder import get_sentences, get_tokenizer_path


@dataclass
class LengthStats:
    sampleCount: int = 0
    maxSourceTokens: int = 0
    maxTargetTokens: int = 0
    sourceOverflowCount: int = 0
    targetOverflowCount: int = 0
    pairOverflowCount: int = 0


def getTrainingSubset(dataset: HFDataset, config: DataConfig) -> HFDataset:
    """与训练入口使用相同的样本数、seed 和两次划分顺序。"""
    trainSize: int = int(config.train_ratio * len(dataset))
    validationSize: int = int(config.validation_ratio * len(dataset))
    testSize: int = len(dataset) - trainSize - validationSize
    if min(trainSize, validationSize, testSize) <= 0:
        raise ValueError("数据集划分后，训练、验证、测试子集都需要至少一个样本。")

    remaining: HFDataset = dataset.train_test_split(
        test_size=testSize, seed=config.seed
    )["train"]
    return remaining.train_test_split(train_size=trainSize, seed=config.seed)["train"]


def loadOrTrainTokenizer(
    trainingDataset: HFDataset,
    config: TokenizerConfig,
    dataConfig: DataConfig,
    language: str,
) -> Tokenizer:
    tokenizerPath: Path = get_tokenizer_path(config, dataConfig, language)
    tokenizer: Tokenizer
    if tokenizerPath.is_file():
        print(f"加载 {language} 分词器：{tokenizerPath}")
        tokenizer = Tokenizer.from_file(str(tokenizerPath))
    else:
        if tokenizerPath.exists():
            raise IsADirectoryError(f"分词器路径应为 JSON 文件，却是目录：{tokenizerPath}")
        print(f"未找到 {language} 分词器，使用训练子集在内存中训练 BPE，不保存文件。")
        # 与 src/tokenization/builder.py 的 BPE 设置一致，避免使用验证和测试文本训练。
        tokenizer = Tokenizer(models.BPE(unk_token="[UNK]"))
        tokenizer.pre_tokenizer = pre_tokenizers.ByteLevel(add_prefix_space=False)
        tokenizer.decoder = decoders.ByteLevel()
        trainer: trainers.BpeTrainer = trainers.BpeTrainer(
            min_frequency=config.min_frequency,
            special_tokens=["[SOS]", "[EOS]", "[UNK]", "[PAD]"],
            initial_alphabet=pre_tokenizers.ByteLevel.alphabet(),
        )
        tokenizer.train_from_iterator(get_sentences(trainingDataset, language), trainer)

    # 统计原始编码长度，避免分词器文件中的 padding 或截断设置掩盖超长样本。
    tokenizer.no_padding()
    tokenizer.no_truncation()
    return tokenizer


def collectLengthStats(
    dataset: HFDataset,
    sourceTokenizer: Tokenizer,
    targetTokenizer: Tokenizer,
    dataConfig: DataConfig,
    modelConfig: ModelConfig,
) -> LengthStats:
    stats: LengthStats = LengthStats()
    for row in tqdm(dataset, total=len(dataset), desc="统计 token 长度"):
        sourceText: str = row["translation"][dataConfig.source_language]
        targetText: str = row["translation"][dataConfig.target_language]
        sourceLength: int = len(sourceTokenizer.encode(sourceText).ids)
        targetLength: int = len(targetTokenizer.encode(targetText).ids)

        # 与 BilingualDataset 一致：编码器额外添加 SOS、EOS，解码器额外添加 SOS。
        sourceOverflow: bool = sourceLength + 2 > modelConfig.encoder_seq_len
        targetOverflow: bool = targetLength + 1 > modelConfig.decoder_seq_len
        stats.sampleCount += 1
        stats.maxSourceTokens = max(stats.maxSourceTokens, sourceLength)
        stats.maxTargetTokens = max(stats.maxTargetTokens, targetLength)
        stats.sourceOverflowCount += int(sourceOverflow)
        stats.targetOverflowCount += int(targetOverflow)
        stats.pairOverflowCount += int(sourceOverflow or targetOverflow)
    return stats


def printLengthStats(stats: LengthStats, modelConfig: ModelConfig) -> None:
    print(f"\n扫描范围：原始 train split 的全部 {stats.sampleCount} 对样本（划分前）")
    print(f"源语言最大 token 数：{stats.maxSourceTokens}")
    print(f"目标语言最大 token 数：{stats.maxTargetTokens}")
    print(f"容纳全部样本所需的 encoder_seq_len：至少 {stats.maxSourceTokens + 2}")
    print(f"容纳全部样本所需的 decoder_seq_len：至少 {stats.maxTargetTokens + 1}")
    print(f"\n当前 encoder_seq_len：{modelConfig.encoder_seq_len}")
    print(f"当前 decoder_seq_len：{modelConfig.decoder_seq_len}")
    print(f"源语言超长样本数：{stats.sourceOverflowCount}")
    print(f"目标语言超长样本数：{stats.targetOverflowCount}")
    print(
        f"任意一侧超长的样本对数：{stats.pairOverflowCount}/{stats.sampleCount} "
        f"（{stats.pairOverflowCount / stats.sampleCount:.2%}）"
    )


def main() -> None:
    parser: argparse.ArgumentParser = argparse.ArgumentParser(
        description="统计数据集分词后的最大长度与当前配置下的超长样本数。"
    )
    parser.add_argument("--config", type=Path, required=True, help="YAML 配置文件路径")
    args: argparse.Namespace = parser.parse_args()
    tokenizerConfig, dataConfig, modelConfig, _trainConfig = load_config(args.config)

    print(f"加载数据集：{dataConfig.dataset_path} / {dataConfig.dataset_name}")
    dataset = get_dataset_raw(dataConfig, "train")
    if not isinstance(dataset, HFDataset):
        raise TypeError("此脚本需要可按下标访问的 Hugging Face Dataset。")
    if len(dataset) == 0:
        raise ValueError("数据集为空，无法统计最大长度。")

    trainingDataset: HFDataset = getTrainingSubset(dataset, dataConfig)
    sourceTokenizer: Tokenizer = loadOrTrainTokenizer(
        trainingDataset, tokenizerConfig, dataConfig, dataConfig.source_language
    )
    targetTokenizer: Tokenizer = loadOrTrainTokenizer(
        trainingDataset, tokenizerConfig, dataConfig, dataConfig.target_language
    )
    stats: LengthStats = collectLengthStats(
        dataset, sourceTokenizer, targetTokenizer, dataConfig, modelConfig
    )
    printLengthStats(stats, modelConfig)


if __name__ == "__main__":
    main()
