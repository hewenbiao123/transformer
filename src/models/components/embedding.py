"""
Encoder/Decoder Token Embedding Module
"""

import torch
import torch.nn as nn
import math

# Token Embedding 本质相当于学习一个权重矩阵 W，即：Embedding(x) = One-Hot(x) * W，其中 x 为 token_id
class InputEmbedding(nn.Module):
    
    def __init__(self, d_model: int, vocab_size: int) -> None:
        super().__init__()
        self.sqrt_d_model = math.sqrt(d_model)
        self.embedding = nn.Embedding(num_embeddings=vocab_size, embedding_dim=d_model)

    # forward 输入为一个序列的tokenIDs，输出为 embedding 后的特征矩阵
    def forward(self, token_ids: torch.Tensor) -> torch.Tensor:
        return self.embedding(token_ids) * self.sqrt_d_model

    