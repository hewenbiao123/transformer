"""
Sublayer Connection Module: Residual + LayerNorm
"""
import torch
import torch.nn as nn
from src.models.components.normalization import LayerNormalization
from typing import Callable

class SublayerConnection(nn.Module):

    def __init__(self, d_model: int, dropout:float) -> None:
        super().__init__()
        self.dropout = nn.Dropout(dropout)
        self.norm = LayerNormalization(d_model)

    def forward(self, X: torch.Tensor, sublayer: Callable[[torch.Tensor], torch.Tensor]) -> torch.Tensor:
        """
        采用 pre-LN：Y = X + Dropout(Sublayer(LayerNorm(X)))
        """
        return X + self.dropout(sublayer(self.norm(X)))

    