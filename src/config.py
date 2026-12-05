"""

"""

from dataclasses import dataclass, field
from pathlib import Path
import yaml


@dataclass
class TokenizerConfig:
    min_frequency: int

@dataclass
class DataConfig:
    dataset_path: str
    dataset_name: str
    data_root: str
    source_language: str
    target_language: str
    train_ratio: float
    validation_ratio: float
    test_ratio: float
    seed: int

    @property
    def dataset_dir(self) -> Path:
        """当前数据集配置对应的本地目录。"""
        return Path(self.data_root) / self.dataset_path / self.dataset_name

@dataclass
class ModelConfig:    
    encoder_seq_len: int
    num_encoder_layers: int
    decoder_seq_len: int
    num_decoder_layers: int
    d_model: int
    d_ff: int
    h: int
    dropout: float

@dataclass
class TrainConfig:
    batch_size: int
    epochs: int
    learning_rate: float
    run_dir: str
    # lastest 表示从当前dir最新 pt 恢复，None 表示不恢复，还有相对路径
    resume_from: str | None    
    
    
def load_config(config_path: Path) -> tuple[TokenizerConfig, DataConfig, ModelConfig, TrainConfig]:
    with config_path.open("r", encoding="utf-8") as file:
        raw_config = yaml.safe_load(file)
    tokenizer_config = TokenizerConfig(**raw_config["tokenizer"])
    data_config = DataConfig(**raw_config["dataset"])
    model_config = ModelConfig(**raw_config["model"])
    train_config = TrainConfig(**raw_config["train"])
    return tokenizer_config, data_config, model_config, train_config
