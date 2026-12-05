"""
Encoder Part
"""

import torch
import torch.nn as nn
from src.models.components.normalization import LayerNormalization

class Encoder(nn.Module):

    def __init__(self, d_model:int, encoder_layers: nn.ModuleList) -> None:
        super().__init__()
        self.encoder_layers = encoder_layers
        self.norm = LayerNormalization(d_model)

    def forward(self, X: torch.Tensor, encoder_mask: torch.Tensor) -> torch.Tensor:
        for encoder_layer in self.encoder_layers:
            X = encoder_layer(X, encoder_mask)
        return self.norm(X)
