# Torch API
import torch
import torch.nn as nn
from torch.utils.data import DataLoader

from tqdm import tqdm
from src.models.transformer import Transformer



def validate(
        model: Transformer,
        validation_dataloader: DataLoader,
        loss_function: nn.CrossEntropyLoss,
        target_pad_token_id: int,
        device: torch.device
        ) -> float:
    
    total_loss = 0.0
    total_tokens = 0

    model.eval()

    with torch.no_grad():
        batch_iterator = tqdm(validation_dataloader, desc="Validation", unit="batch")
        for batch in batch_iterator:
            encoder_input = batch["encoder_input"].to(device)
            decoder_input = batch["decoder_input"].to(device)
            encoder_mask = batch["encoder_mask"].to(device)
            decoder_mask = batch["decoder_mask"].to(device)
            label = batch["label"].to(device)

            encoder_output = model.encode(encoder_input, encoder_mask)
            decoder_output = model.decode(decoder_input, encoder_output, encoder_mask, decoder_mask)
            logits = model.project(decoder_output)

            batch_loss = loss_function(logits.view(-1, logits.size(-1)), label.view(-1))

            valid_tokens = (label != target_pad_token_id).sum().item()
            total_loss += batch_loss.item() * valid_tokens
            total_tokens += valid_tokens

            if total_tokens > 0:
                # 显示截至当前 batch 的 token 加权平均损失，随进度条按频率刷新。
                batch_iterator.set_postfix({"validation_loss": f"{total_loss / total_tokens:.4f}"}, refresh=False)

    return total_loss / total_tokens


