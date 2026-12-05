import torch
import torch.nn as nn
from tokenizers import Tokenizer
from src.models.transformer import Transformer

@ torch.no_grad()
def greedy_decode(
        model: Transformer,
        encoder_input: torch.Tensor,
        encoder_mask: torch.Tensor,
        target_tokenizer: Tokenizer,
        decoder_seq_len: int,
        device: torch.device
        ) -> torch.Tensor:
    """ 自回归生成下一个 token """

    model.eval()
    target_sos_token_id = target_tokenizer.token_to_id("[SOS]")
    target_eos_token_id = target_tokenizer.token_to_id("[EOS]")

    encoder_output = model.encode(encoder_input, encoder_mask)
    decoder_input = torch.full(
        (1, 1),
        fill_value=target_sos_token_id,
        dtype=torch.long,
        device=device,
    )

    while True:
        # <SOS> 不作为生成 token
        if decoder_input.size(1) == decoder_seq_len + 1:
            break

        decoder_mask = torch.ones(
            (1, 1, decoder_input.size(1), decoder_input.size(1)),
            dtype=torch.long,
            device=device
        ).tril()

        decoder_output = model.decode(decoder_input, encoder_output, encoder_mask, decoder_mask) # (1. Size, d_model)
        projection = model.project(decoder_output[:, -1, :])                    # (1, Vocab_size)
        _, next_token_id = torch.max(projection, dim=-1, keepdim=True)          # (1, 1)

        decoder_input = torch.cat(
            [decoder_input, next_token_id], 
            dim=-1
        )

        if next_token_id.item() == target_eos_token_id:
            break

    return decoder_input.squeeze(0) # (Size, )

