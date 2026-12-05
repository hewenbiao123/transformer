import torch
from pathlib import Path
from src.config import TokenizerConfig, DataConfig, ModelConfig, TrainConfig
from tokenizers import Tokenizer
from src.models.transformer import Transformer
from src.models.builder import build_transformer
from src.training.checkpoint import load_model_checkpoint
from src.inference.greedy_decode import greedy_decode
from src.tokenization.builder import get_tokenizer_path

@ torch.no_grad()
def translate(
        sentence: str,
        model: Transformer,
        source_tokenizer: Tokenizer,
        target_tokenizer: Tokenizer,
        encoder_seq_len: int,
        decoder_seq_len: int,
        device: torch.device
        ) -> str:
    """将源语言翻译为目标语言。"""

    source_sos_token_id = source_tokenizer.token_to_id("[SOS]")
    source_pad_token_id = source_tokenizer.token_to_id("[PAD]")
    source_eos_token_id = source_tokenizer.token_to_id("[EOS]")

    if source_sos_token_id is None:
        raise ValueError("The source tokenizer is missing a special token [SOS].")
    if source_pad_token_id is None:
        raise ValueError("The source tokenizer is missing a special token [PAD].")
    if source_eos_token_id is None:
        raise ValueError("The source tokenizer is missing a special token [EOS].")

    source_sos_token_id = torch.tensor([source_sos_token_id], dtype=torch.int64)
    source_pad_token_id = torch.tensor([source_pad_token_id], dtype=torch.int64)
    source_eos_token_id = torch.tensor([source_eos_token_id], dtype=torch.int64)


    source_input_token_ids = torch.tensor(source_tokenizer.encode(sentence).ids, dtype=torch.int64)
    num_encoder_padding_tokens = encoder_seq_len - len(source_input_token_ids) - 2
    if num_encoder_padding_tokens < 0:
        raise ValueError("Sentence is too long.")

    # 需要手动构造 Batch 维度
    encoder_input = torch.cat([
        source_sos_token_id,
        source_input_token_ids,
        source_eos_token_id,
        source_pad_token_id.repeat(num_encoder_padding_tokens)
    ]).unsqueeze(0).to(device)     # (1, Seq_len)

    encoder_mask = (encoder_input != source_pad_token_id.item()).int().unsqueeze(0).unsqueeze(0).to(device)   # (1, 1, 1, Seq_len)

    output_token_ids = greedy_decode(model, encoder_input, encoder_mask, target_tokenizer, decoder_seq_len, device)
    return target_tokenizer.decode(output_token_ids.cpu().tolist(), skip_special_tokens=True)

def run_cli(
        tokenizer_config: TokenizerConfig,
        data_config: DataConfig,
        model_config: ModelConfig,
        train_config: TrainConfig,
        checkpoint_path: Path | None
        ) -> None:
    """ 
    加载 tokenizer 和 model，在终端循环处理翻译请求 
    ### 交互规则
    - 输入 '/exit' 或 'quit' 退出
    - 空白输入直接跳过
    - 输入过长时显示提示，并继续接收下一条输入
    """

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    source_tokenizer_path = get_tokenizer_path(
        tokenizer_config,
        data_config,
        data_config.source_language,
    )
    target_tokenizer_path = get_tokenizer_path(
        tokenizer_config,
        data_config,
        data_config.target_language,
    )
    source_tokenizer = Tokenizer.from_file(str(source_tokenizer_path))
    target_tokenizer = Tokenizer.from_file(str(target_tokenizer_path))
    model = build_transformer(model_config, source_tokenizer.get_vocab_size(), target_tokenizer.get_vocab_size()).to(device)

    if checkpoint_path is None:
        checkpoint_path = Path(train_config.run_dir) / "checkpoints" / "best_model.pt"
    load_model_checkpoint(checkpoint_path, model)
    model.eval()

    print(f"Using device: {device}")
    print(f"Loaded checkpoint: {checkpoint_path}")
    print(f"Translation direction: {data_config.source_language} -> {data_config.target_language}")
    print(f"Enter /exit or /quit to exit.")

    while True:
        try:
            sentence = input("You: ").strip()
        except (EOFError, KeyboardInterrupt):
            print()
            break

        if sentence.lower() in {"/exit", "/quit"}:
            break

        if not sentence:
            continue

        try:
            prediction = translate(sentence, model, source_tokenizer, target_tokenizer, model_config.encoder_seq_len, model_config.decoder_seq_len, device)
        except ValueError as error:
            print(f"Input Error: {error}\n")
            continue

        print(f"Model: {prediction}\n")






    
