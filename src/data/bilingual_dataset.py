import torch 
from torch.utils.data import Dataset as TorchDataset
from tokenizers import Tokenizer
from datasets import Dataset as HFDataset

class BilingualDataset(TorchDataset):
    """ 构建可迭代的数据集：
        [encoder_input, decoder_input, label, encoder_mask, decoder_mask, source_text, target_text]
    """
    def __init__(
            self, 
            dataset: HFDataset,
            source_tokenizer: Tokenizer,
            target_tokenizer: Tokenizer,
            source_language: str,
            target_language: str,
            encoder_seq_len: int,
            decoder_seq_len: int
            ) -> None:
        super().__init__()
        self.dataset = dataset
        self.source_tokenizer = source_tokenizer
        self.target_tokenizer = target_tokenizer
        self.source_language = source_language
        self.target_language = target_language
        self.encoder_seq_len = encoder_seq_len
        self.decoder_seq_len = decoder_seq_len

        self.source_sos_token_id = torch.tensor([source_tokenizer.token_to_id("[SOS]")], dtype=torch.int64)
        self.source_eos_token_id = torch.tensor([source_tokenizer.token_to_id("[EOS]")], dtype=torch.int64)
        self.source_pad_token_id = torch.tensor([source_tokenizer.token_to_id("[PAD]")], dtype=torch.int64)

        self.target_sos_token_id = torch.tensor([target_tokenizer.token_to_id("[SOS]")], dtype=torch.int64)
        self.target_eos_token_id = torch.tensor([target_tokenizer.token_to_id("[EOS]")], dtype=torch.int64)
        self.target_pad_token_id = torch.tensor([target_tokenizer.token_to_id("[PAD]")], dtype=torch.int64)

    def __len__(self) -> int:
        return len(self.dataset)

    def __getitem__(self, idx: int) -> dict[str, torch.Tensor | str]:
        source_target_pairs = self.dataset[idx]
        source_text = source_target_pairs["translation"][self.source_language]
        target_text = source_target_pairs["translation"][self.target_language]

        source_input_token_ids = torch.tensor(self.source_tokenizer.encode(source_text).ids, dtype=torch.int64)
        target_input_token_ids = torch.tensor(self.target_tokenizer.encode(target_text).ids, dtype=torch.int64)

        num_encoder_padding_tokens = self.encoder_seq_len - len(source_input_token_ids) - 2 # <SOS> <EOS>
        num_decoder_padding_tokens = self.decoder_seq_len - len(target_input_token_ids) - 1 # <SOS>

        if num_encoder_padding_tokens < 0 or num_decoder_padding_tokens < 0:
            raise ValueError("Sentence is too long.")

        # Create encoder_input: [<SOS> ... <EOS> <PAD> ... <PAD>]
        encoder_input = torch.cat([
            self.source_sos_token_id,
            source_input_token_ids,
            self.source_eos_token_id,
            self.source_pad_token_id.repeat(num_encoder_padding_tokens)
            ])
        
        # Create decoder_input: [<SOS> ... <PAD> ... <PAD>]
        decoder_input = torch.cat([
            self.target_sos_token_id,
            target_input_token_ids,
            self.target_pad_token_id.repeat(num_decoder_padding_tokens)
            ])

        # Create label: [... <EOS> <PAD> ... <PAD>]
        label = torch.cat([
            target_input_token_ids,
            self.target_eos_token_id,
            self.target_pad_token_id.repeat(num_decoder_padding_tokens)
        ])

        # Create encoder_mask: <PAD> 通常只需要屏蔽对应的列，不需要屏蔽对应的行。
        # attention 中通过 batch + boardcasting: (1, 1, Seq_len) --> (Batch, 1, 1, Seq_len) --> (Batch, h, Seq_len, Seq_len)
        encoder_mask = (encoder_input != self.source_pad_token_id).unsqueeze(0).unsqueeze(0).int() 

        # Create decoder_mask
        causal_mask = torch.tril(torch.ones(self.decoder_seq_len, self.decoder_seq_len)).unsqueeze(0).int()
        # attention 中通过 batch + boardcasting: (1, Seq_len, Seq_len) --> (Batch, 1, Seq_len, Seq_len) --> (Batch, h, Seq_len, Seq_len)
        decoder_mask = ((decoder_input != self.target_pad_token_id).int() &  causal_mask) # (Seq_len, ) & (1, Seq_len, Seq_len)

        return {
            "encoder_input": encoder_input, # (Seq_len, )
            "decoder_input": decoder_input, # (Seq_len, )
            "label":         label,         # (Seq_len, )
            "encoder_mask": encoder_mask,   # (1, 1, Seq_len)
            "decoder_mask": decoder_mask,   # (1, Seq_len, Seq_len)
            "source_text":  source_text,
            "target_text": target_text
        }

        
