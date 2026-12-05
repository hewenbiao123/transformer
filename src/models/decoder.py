"""
Decoder Part
"""

import torch
import torch.nn as nn
from src.models.components.normalization import LayerNormalization

class Decoder(nn.Module):

    def __init__(self, d_model: int, decoder_layers: nn.ModuleList) -> None:
        super().__init__()
        self.decoder_layers = decoder_layers
        self.norm = LayerNormalization(d_model)

    def forward(
            self, 
            X: torch.Tensor, 
            encoder_output: torch.Tensor,
            encoder_mask: torch.Tensor, 
            decoder_mask: torch.Tensor
            ) -> torch.Tensor:
        for decoder_layer in self.decoder_layers:
            X = decoder_layer(X, encoder_output, encoder_mask, decoder_mask)
        return self.norm(X)
