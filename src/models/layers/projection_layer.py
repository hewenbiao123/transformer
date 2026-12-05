"""
Projection Layer:
1. Input:  X (Batch, Seq_Len, d_moddel)
2. Linear: Y (Batch, Seq_Len, Decoder_Vocab_Size)
"""
import torch
import torch.nn as nn

class ProjectionLayer(nn.Module):

    def __init__(self, d_model: int, vocab_size: int) -> None:
        super().__init__()
        self.linear = nn.Linear(d_model, vocab_size)

    def forward(self, X: torch.Tensor) -> torch.Tensor:
        # (Batch, Seq_Len, d_model) --> (Batch, Seq_Len, Vocab_Size)
        return self.linear(X)
    