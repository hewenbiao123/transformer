"""
Positional Encoding Module
"""

import torch 
import torch.nn as nn
import math

# 为特征矩阵添加位置编码信息，得到位置编码特征矩阵：X = Dropout(E + PE)
class PositionalEncoding(nn.Module):
    PE: torch.Tensor
    # 引出 dropout 防止过拟合，即在训练时随机使得部分神经元输出为零，dropout 表示使得该神经元丢弃概率。
    # 我们认为 E + PE 本身是一个线性层，类似于 PE 是 偏置矩阵，不过此处的 PE 不作为训练参数
    
    def __init__(self, seq_len: int, d_model:int, dropout: float) -> None:
        super().__init__()
        self.dropout = nn.Dropout(dropout)

        # 位置矩阵 (Seq_Len, 1)
        position = torch.arange(start=0, end=seq_len, step=1, dtype=torch.float).unsqueeze(1)
        # 指数对数恒等式矩阵 (d_model / 2, )
        div_term = torch.exp(torch.arange(start=0, end=d_model, step=2, dtype=torch.float) * (-math.log(10000.0) / d_model))

        # PE 矩阵（列向量与行向量乘法等价于广播乘法）
        PE = torch.zeros(seq_len, d_model)
        PE[:, 0::2] = torch.sin(position * div_term)
        PE[:, 1::2] = torch.cos(position * div_term)
        PE.requires_grad = False
        # broadcasting 会自动尾部对齐补维度，可以不显示扩充维度
        PE = PE.unsqueeze(0)  

        # PE作为非学习参数保存进模型权重文件里，自动 requires_grad = False 并且自动保存为类变量 PE
        self.register_buffer('PE', PE)

    def forward(self, X: torch.Tensor) -> torch.Tensor:
        return self.dropout(X + self.PE[:, :X.size(1), :]) # 适配 greedy_decode 
    

        
        

