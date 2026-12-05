"""在验证集上自回归生成译文并计算 CER、BLEU。"""

import torch
from tokenizers import Tokenizer
from torch.utils.data import DataLoader
from tqdm import tqdm

from src.evaluation.metrics import compute_bleu, compute_cer
from src.inference.greedy_decode import greedy_decode
from src.models.transformer import Transformer


@torch.no_grad()
def evaluate_validation(
        validation_dataloader: DataLoader,
        model: Transformer,
        target_tokenizer: Tokenizer,
        decoder_seq_len: int,
        device: torch.device,
        ) -> dict[str, float]:
    """遍历验证集生成译文，返回 CER 和 BLEU。"""

    model.eval()
    predictions: list[str] = []
    references: list[str] = []

    batch_iterator = tqdm(
        validation_dataloader,
        desc="Validation generation",
        unit="sample",
    )
    for batch in batch_iterator:
        encoder_input = batch["encoder_input"].to(device)
        encoder_mask = batch["encoder_mask"].to(device)

        output_token_ids = greedy_decode(
            model=model,
            encoder_input=encoder_input,
            encoder_mask=encoder_mask,
            target_tokenizer=target_tokenizer,
            decoder_seq_len=decoder_seq_len,
            device=device,
        )

        prediction = target_tokenizer.decode(
            output_token_ids.cpu().tolist(),
            skip_special_tokens=True,
        )
        predictions.append(prediction)
        references.append(batch["target_text"][0])

    return {
        "CER": compute_cer(predictions, references),
        "BLEU": compute_bleu(predictions, references),
    }
