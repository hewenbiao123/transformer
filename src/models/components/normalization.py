"""
Layer Normalization Module
"""


import torch
import torch.nn as nn

class LayerNormalization(nn.Module):

    def __init__(self, d_model: int, eps: float = 1e-5) -> None:
        super().__init__()
        self.eps = eps
        # 作为可学习参数，需要传入 nn.Parameter
        self.gamma = nn.Parameter(torch.ones(d_model))
        self.beta = nn.Parameter(torch.zeros(d_model))

    def forward(self, X: torch.Tensor) ->torch.Tensor:
        mean = X.mean(dim=-1, keepdim=True)               # 平均值
        var = X.var(dim=-1, keepdim=True, unbiased=False) # 总体方差
        X_hat = (X - mean) / torch.sqrt(var + self.eps)
        return self.gamma * X_hat + self.beta

