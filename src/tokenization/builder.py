"""
训练或加载 BPE 分词器
"""


from pathlib import Path
from datasets import Dataset as HFDataset
from tokenizers import Tokenizer, models, pre_tokenizers, decoders, trainers
from src.config import DataConfig, TokenizerConfig

def get_sentences(dataset_raw: HFDataset, language: str):
    for idx in range(len(dataset_raw)):
        yield dataset_raw[idx]["translation"][language]
        

def get_tokenizer_path(
        config: TokenizerConfig,
        data_config: DataConfig,
        language: str,
        ) -> Path:
     """按数据集、语言对和 BPE 频次构造 tokenizer 路径。"""
     return (
         data_config.dataset_dir
         / "tokenizers"
         / f"min_frequency_{config.min_frequency}"
         / f"tokenizer_{language}.json"
     )


def build_tokenizer(
        dataset_raw: HFDataset,
        config: TokenizerConfig,
        data_config: DataConfig,
        language: str,
        ) -> Tokenizer:
     """加载当前数据集的 tokenizer；文件不存在时从训练集构建。"""
     tokenizer_path = get_tokenizer_path(config, data_config, language)
     if not Path.exists(tokenizer_path):
        tokenizer = Tokenizer(models.BPE(unk_token="[UNK]"))
        tokenizer.pre_tokenizer = pre_tokenizers.ByteLevel(add_prefix_space=False)
        tokenizer.decoder = decoders.ByteLevel()
        trainer = trainers.BpeTrainer(
               min_frequency=config.min_frequency, 
               special_tokens=["[SOS]", "[EOS]", "[UNK]", "[PAD]"],
               initial_alphabet=pre_tokenizers.ByteLevel.alphabet()
        )
        tokenizer.train_from_iterator(get_sentences(dataset_raw, language), trainer)
        tokenizer_path.parent.mkdir(parents=True, exist_ok=True)
        tokenizer.save(str(tokenizer_path))
     else:
        tokenizer = Tokenizer.from_file(str(tokenizer_path))
     return tokenizer
       

    
