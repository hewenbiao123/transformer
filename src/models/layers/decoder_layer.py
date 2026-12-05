"""
Decoder Layer:
1. Input:                       X  (Batch, Seq_Len, d_model)
2. Mask Multi-Head Attention:   A1 (Batch, Seq_Len, d_model)
3. Cross Multi-Head Attention:  A2 (Batch, Seq_Len, d_model)
4. Feed Foward:                 Y  (Batch, Seq_Len, d_model)
"""

import torch 
import torch.nn as nn
from src.models.components.attention import MultiHeadAttentionBlock
from src.models.components.feed_forward import FeedForwardBlock
from src.models.components.sublayer_connection import SublayerConnection

class DecoderLayer(nn.Module):

    def __init__(
            self,
            mask_attention_block: MultiHeadAttentionBlock,
            corss_attention_block: MultiHeadAttentionBlock,
            feed_forward_block: FeedForwardBlock,
            d_model: int,
            dropout: float
            ) -> None:
        super().__init__()
        self.mask_attention_block = mask_attention_block
        self.cross_attention_block = corss_attention_block
        self.feed_forward_block = feed_forward_block
        self.sublayer_connections = nn.ModuleList([SublayerConnection(d_model, dropout) for _ in range(3)])

    def forward(
            self, 
            X: torch.Tensor, 
            encoder_output: torch.Tensor,
            encoder_mask: torch.Tensor,
            decoder_mask: torch.Tensor
            ) -> torch.Tensor:
        A1 = self.sublayer_connections[0](X, lambda X_norm: self.mask_attention_block(X_norm, X_norm, X_norm, decoder_mask))
        # 使用 encoder mask，不关注 encoder 中 <PAD> 的 token
        A2 = self.sublayer_connections[1](A1, lambda X_norm: self.cross_attention_block(X_norm, encoder_output, encoder_output, encoder_mask))
        Y = self.sublayer_connections[2](A2, self.feed_forward_block)
        return Y