from torch.utils.data import DataLoader
from tokenizers import Tokenizer
from datasets import load_from_disk,load_dataset
from src.config import DataConfig
from src.data.bilingual_dataset import BilingualDataset
from datasets import Dataset as HFDataset


def get_dataset_raw(config: DataConfig, split: str) -> HFDataset:
    save_path = config.dataset_dir / "raw" / split
    if save_path.exists():
        print(f"Loading dataset from local desk: {save_path}")
        dataset_raw = load_from_disk(str(save_path))
        if not isinstance(dataset_raw, HFDataset):
            raise TypeError("Expected a map-style Dataset, but got an iterable dataset.")
    else:
        dataset_raw = load_dataset(
            path=config.dataset_path,
            name=config.dataset_name,
            split=split,
        )
        save_path.parent.mkdir(parents=True, exist_ok=True)
        if not isinstance(dataset_raw, HFDataset):
            raise TypeError("Expected a map-style Dataset, but got an iterable dataset.")
        dataset_raw.save_to_disk(str(save_path))
        print(f"Datset saved to: {save_path}")
    return dataset_raw


def split_dataset_raw(
        dataset_raw: HFDataset, 
        train_ration: float, 
        validation_ration: float, 
        test_ratio: float,
        seed: int
        ) -> tuple[HFDataset, HFDataset, HFDataset]:
    """ 将数据集划分为训练集、验证集、测试集 (HFDataset)"""

    train_dataset_size = int(train_ration * len(dataset_raw))
    validation_dataet_size = int(validation_ration * len(dataset_raw))
    test_dataset_size = len(dataset_raw) - train_dataset_size - validation_dataet_size
    print(
            f"Train dataset size: {train_dataset_size}\n"
            f"Validation dataset size: {validation_dataet_size}\n"
            f"Test dataset size: {test_dataset_size}\n"
        )
    
    # 先划分测试集合，再从剩余部分划分训练集和验证集
    split_raw = dataset_raw.train_test_split(test_size=test_dataset_size, seed=seed)
    test_dataset_raw = split_raw["test"]

    split_raw = split_raw["train"].train_test_split(train_size=train_dataset_size, seed=seed)
    train_dataset_raw = split_raw["train"]
    validation_dataset_raw = split_raw["test"]

    return train_dataset_raw, validation_dataset_raw, test_dataset_raw
    

def build_dataloader(
        config: DataConfig, 
        train_dataset_raw: HFDataset,
        validation_dataset_raw: HFDataset,
        test_dataset_raw: HFDataset,
        source_tokenizer: Tokenizer,
        target_tokenizer: Tokenizer,
        encoder_seq_len: int, 
        decoder_seq_len: int,
        batch_size: int
        ) -> tuple[DataLoader, DataLoader, DataLoader]:
    """ 
    数据集类型变化：HFDataset --> TorchDataset(BilingualDataset) --> DataLoader

    返回 (train_dataloader, validation_dataloader, test_dataloader)
    """


    # TorchDataset
    train_dataset = BilingualDataset(train_dataset_raw, source_tokenizer, target_tokenizer, config.source_language, config.target_language, encoder_seq_len, decoder_seq_len)
    validation_dataset = BilingualDataset(validation_dataset_raw, source_tokenizer, target_tokenizer, config.source_language, config.target_language, encoder_seq_len, decoder_seq_len)
    test_dataset = BilingualDataset(test_dataset_raw, source_tokenizer, target_tokenizer, config.source_language, config.target_language, encoder_seq_len, decoder_seq_len)
    
    # DataLoader
    train_dataloader = DataLoader(dataset=train_dataset, batch_size=batch_size, shuffle=True)
    validation_dataloader = DataLoader(dataset=validation_dataset, batch_size=1, shuffle=True)
    test_dataloader = DataLoader(dataset=test_dataset, batch_size=1, shuffle=False)

    return train_dataloader, validation_dataloader, test_dataloader

