"""
Encoder Layer:
1. Input：                  X (Batch, Seq_Len, d_model)
2. Muitl-head Attention：   A (Batch, Seq_Len, d_model)
3. Feed Forward：           Y (Batch, Seq_Len, d_model)
"""

import torch
import torch.nn as nn
from src.models.components.attention import MultiHeadAttentionBlock
from src.models.components.feed_forward import FeedForwardBlock
from src.models.components.sublayer_connection import SublayerConnection

class EncoderLayer(nn.Module):

    def __init__(
            self, 
            attention_block: MultiHeadAttentionBlock,
            feed_forwad_block: FeedForwardBlock,
            d_model: int, 
            dropout: float
            ) -> None:
        super().__init__()
        self.attention_block = attention_block
        self.feed_forward_block = feed_forwad_block
        self.sublayer_connections = nn.ModuleList([SublayerConnection(d_model, dropout) for _ in range(2)])

    def forward(self, X: torch.Tensor, encoder_mask: torch.Tensor) -> torch.Tensor:
        A = self.sublayer_connections[0](X, lambda X_norm: self.attention_block(X_norm, X_norm, X_norm, encoder_mask))
        Y = self.sublayer_connections[1](A, self.feed_forward_block)
        return Y
