"""
Multi-Head Attention Module
"""

import torch
import torch.nn as nn
import math


class MultiHeadAttentionBlock(nn.Module):
    """
    通用多头注意力机制模块：
    1. Multi-head Attention
    2. Masked Multi-head Attention
    3. Cross Multi-head Attention
    """
    def __init__(self, d_model: int, h: int, dropout: float) -> None:
        super().__init__()
        assert d_model % h == 0, "d_model is not divisible by h"

        self.d_k = d_model // h
        self.h = h
        self.W_Q = nn.Linear(d_model, d_model, bias=False)
        self.W_K = nn.Linear(d_model, d_model, bias=False)
        self.W_V = nn.Linear(d_model, d_model, bias=False)
        self.W_O = nn.Linear(d_model, d_model, bias=False)
        self.dropout = nn.Dropout(dropout)

    @staticmethod
    def attention(Q: torch.Tensor, K: torch.Tensor, V: torch.Tensor, mask: torch.Tensor, dropout: nn.Dropout) -> tuple[torch.Tensor, torch.Tensor]:
        """
            mask 形状：
            encoder_mask: (Batch, 1, 1, Seq_len)
            decoder_mask: (Batch, 1, Seq_len, Seq_len)
        """
        d_k = Q.shape[-1]
        # 在 mask 情况下要忽略填充位置 <PAD> 的信息，mask 还要再做进一步处理
        attention_scores = torch.matmul(Q, K.transpose(-1, -2)) / math.sqrt(d_k)
        attention_scores.masked_fill_(mask==0, -1e9) 
        attention_scores = attention_scores.softmax(dim=-1)
        attention_scores = dropout(attention_scores)

        return torch.matmul(attention_scores, V), attention_scores

    def forward(self, X_Q: torch.Tensor, X_K: torch.Tensor, X_V: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
        """
        Multi-head Attention 步骤：
            1. 计算 Q、K、V
            2. Q、K、V 分为多头注意力的 Q_i、K_i、V_i
            3. 每个头计算注意力 A_i
            4. 合并 A_i 为 A，前向传播
        """
        # (Batch, Seq_Len, d_model) --> (Batch, Seq_Len, d_model)
        Q = self.W_Q(X_Q) 
        K = self.W_K(X_K)
        V = self.W_V(X_V)

        # (Batch, Seq_Len, d_model) --> (Batch, Seq_Len, h, d_k)
        Q = Q.view(Q.shape[0], Q.shape[1], self.h, self.d_k)
        K = K.view(K.shape[0], K.shape[1], self.h, self.d_k)
        V = V.view(V.shape[0], V.shape[1], self.h, self.d_k)

        # 为了批量处理注意力头，即方便矩阵乘法，切换维度
        # (Batch, Seq_Len, h, d_k) --> (Batch, h, Seq_Len, d_k)
        Q = Q.transpose(1, 2)
        K = K.transpose(1, 2)
        V = V.transpose(1, 2)

        A, attention_scores = MultiHeadAttentionBlock.attention(Q, K, V, mask, self.dropout)

        # (Batch, h, Seq_Len, d_k) -> (Batch, Seq_Len, h, d_k) --> (Batch, Seq_Len, d_model)
        A = A.transpose(1, 2)
        A = A.contiguous().view(A.shape[0], A.shape[1], -1)

        return self.W_O(A)
        
        
        
    