# Transformer From Scratch

## Symbol Definition

- $d_{model}$：token 嵌入空间大小
- $B$：batch 大小
- $S$：最大序列长度
- $V_{enc}$：编码器输入词表大小
- $V_{dec}$：解码器输入词表大小
- $h$：多头注意力数



## Framework

![transformer架构图](assets/transformer架构图.png)



### Encoder

#### Input Embedding

tokenizer 对原序列划分 token，每个 token 对应于 vocab 里的一个 ID，**Input Embedding** 将每个 ID 嵌入到 $d_{model}$ 维度的向量，即：
$$
\text{Input Embedding}:\quad \Z\rightarrow R^{d_{model}}
$$

> 在 《transformer》 原文中，embedding 后会对向量放大 $\sqrt{d_{model}}$ 倍。



#### Positional Encoding

我们希望每个 token 携带他在句子中的位置信息，以区别出同一 token 在不同句子位置具有不同语义，于是在 Input Embedding 基础上添加 **Positional Encoding**，让句子上相近的 token 具有相近的位置编码，每个 token 得到一个 位置编码向量，即：
$$
\text{Positional Encoding}:\quad \Z\rightarrow R^{d_{model}}
$$
编码公式为：
$$
R_i=PE(pos, i)
\begin{cases}
\sin(\frac{pos}{10000^{\frac{i}{d_{model}}}}),\quad i 为偶数
\\
\\
\cos(\frac{pos}{10000^{\frac{i-1}{d_{model}}}}),\quad i 为奇数
\end{cases}
$$
其中 $pos$ 表示 token 在句子中的位置，$i$ 表示位置编码向量的 $i$ 维度。

> **Positional Encoding** 对于某个位置的 token 是唯一不变的，即不参与训练。

将 Input Embedding 的嵌入向量与 Positional Encoding 的位置向量 直接相加得到 token 新的特征向量 $X_i$​。

> 在 《transformer》 原文中，为避免过拟合，在相加后引入了 **Dropout** 机制。

>在实际编写代码时，常常采用对指数恒等式对原公式进行变化，即：
>$$
>\begin{align*}
>\frac{1}{10000^{\frac{2i}{d_{model}}}} &= 10000^{-\frac{2i}{d_{model}}}\\
>&=e^{-\frac{2i}{d_{model}}\ln 10000} \\
>&=\exp(2i\cdot\frac{-\ln 10000}{d_{model}})
>\end{align*}
>$$
>
>
>



#### Multi-head Attention

>首先引出 **Self-Attention** 的概念，其表示：允许模型建立 token 之间的关系，每个 token 各自具有维度为 $d_{model}$ 的 $Q_{pos}, K_{pos}, V_{pos}$ 向量：
>$$
>Q_{pos}=X_{pos}W^{Q}\\
>K_{pos}=X_{pos}W^{K}\\
>V_{pos}=X_{pos}W^{V}
>$$
>其中 $W^{Q}、W^{K}、W^{V}$ 是 $d_{model}\times d_{model}$ 维度的权重矩阵。
>
>对于第 $i$ 个 token 和第 $j$​​ 个 token之间的关系，得到**相关性分数**：
>$$
>\text{score}_{i,j}=\text{softmax}(\frac{Q_{i}\cdot K^T_{j}}{\sqrt {d_{model}}})
>$$
>于是第 $i$ 个 token 和其他所有 token 的关系信息，表示为 $d_{model}$ 维度的特征向量 $A_i$：
>$$
>A_i=\text{score}_iV
>$$
>对于输入矩阵而言，公式为：
>$$
>\text{Attention}(Q,K,V)=\text{softmax}(\frac{QK^{T}}{\sqrt{d_{model}}})V
>$$
>此时的一个特征向量不仅包含了 token 原本的意思，还包含了位置信息，与其他 token 之间的关系信息。

对于 **Multi-head Attention**，其把输入投影到多个不同的表示子空间，每个子空间独立做 self-attention，最后融合多个视角的信息。

给定输入 $X_{pos}$，同理得到 $Q_{pos},K_{pos},V_{pos}$，对于每个向量划分为 $h$ 份，即 $h$ 个头，每个头维度为 $d_{k}=\frac{d_{model}}{h}$，每个头独立做 self attention，即：
$$
\text{head}_{i}=\text{Attention}(Q_{i},K_i,V_i)
$$
实际上也等价于在 $W_{Q}、W_{K}、W_{V}$ 上按照 $d_{model}$ 维度做划分，即认为每个头有自己的权重矩阵，即：
$$
\text{head}_i=\text{Attention}(XW^{Q}_i,XW_{i}^{K},XW_{i}^{V})
$$
最终每个头信息按照 $d_{model}$ 维度做拼接，乘以权重矩阵 $W^O$ 得到输出矩阵：
$$
\begin{align*}
\text{Multihead}(X)
&=\text{Contat}(\text{head}_1,\text{head}_2,\cdots,\text{head}_{h})W^O\\
&=HW^O
\end{align*}
$$

其中，$W^O\in R^{d_{model}\times d_{model}}$。

>QKV的具体含义为：
>
>1. $Q$：表示每个 token 想查询的的信息
>2. $K$：表示每个 token 可以被怎么匹配
>3. $V$：表示每个 token 实际提供的内容



#### Add & Norm

>**Layer normaization (LayerNorm)**：层归一化，对于一个 token 的特征向量，即样本的一层，做归一化，使得该层激活值分布更加稳定。
>
>对于 输入向量 $X_i$ 和计算该层的均值 $\mu_i$ 和 方差 $\sigma^2_i$，即：
>$$
>\mu_i=\frac{1}{d_{model}}\sum_{j=1}^{d_{model}} X_{i,j}\\
>\sigma^2_i=\frac{1}{d_{model}}\sum_{j=1}^{d_{model}} (X_{i,j}-\mu_i)^2
>$$
>然后归一化：
>$$
>\hat{X}_{i,j}=\frac{X_{i,j}-\mu_i}{\sqrt{\sigma^2_i+\epsilon}}
>$$

我们希望向量中某个特征维度的值被放大，而其他维度的数值不过度放大，因此引入可学习的参数 $\gamma$ 和 $\beta$ 调整归一化特征向量值：
$$
Y_{i,j}=\gamma_{j} \hat{X}_{i,j}+\beta_{j}
$$
即：
$$
Y=\gamma\odot\hat{X}+\beta
$$

Add & Norm 是一种正则化手段，通常是对模块的输出做处理，但是模块的输出和模块的输入做加法后才作 Norm 的输出，即：
$$
Y = \text{LayerNorm}(X+\text{Sublayer}(X))
$$
这种 《transformer》里的做法，即 **Post-LN（LayerNorm 置于子层后）**，现在常用的做法为 **Pre-LN（LayerNorm 置于子层前）**，因为训练更加稳定：
$$
Y=X+\text{Sublayer}(\text{LayerNorm(X))}
$$
Post-LN 的做法通常会在最终输出前再加一层

> 事实上，这称之为 **残差连接 （Residual Connection）**，也叫做**跳跃连接（Skip Connection）**：
> $$
> y = F(x)+x
> $$
> 网络层不再直接学习完整映射 $y$，而是学习**残差** $F(x)=y−x$，最后再把输入 $x$ 加回来。
>
> 这种做法可以 **缓解梯度消失，改善深层网络训练**。



#### Position-wise Feed-Forward Networks

Transformer 里的 **FFN** 本质是一个两层 MLP，即 **每个 token 独立计算，所有 token 共享权重参数**：
$$
\text{FFN}(X_i)=\text{ReLU}(X_iW_1+b_1)W_2+b_2
$$
其中，$\text{ReLU}(X)=\max(0,X)$，$W_1\in\R^{d_{model}\times d_{ff}}、b_1\in\R^{d_{ff}}$；$W_2\in \R^{d_{ff}\times d_{model}}、b_2\in\R^{d_{model}}$。

通常 $d_{ff}=4d_{model}$，即对每一个 token 先升维再降维。

>`nn.Linear()` **默认只对输入 Tensor 的最后一个维度执行矩阵乘法，前面的维度全部保留。** 不需要手动循环遍历。同时 `nn.Linear()` 中包含了偏置矩阵。
>
>在 《transformer》原文里，FFN 的 Dropout 位于 ReLU 之后，第二层 Linear 之前。



### Decoder

#### Masked Mutil-Head Attention

我们要让模型是具有因果性 causal 的，即当前位置的输出仅取决于前面已经出现位置的 token，而不能看到该位置之后的 token。于是采用**掩码mask**的做法屏蔽当前位置之后 token 的信息，此时的 self-attention 改为让 token 之后的相关 token 分数不参与 $\text{softmax}$：
$$
\text{Attention}(Q,K,V)=\text{softmax}(\frac{QK^{T}}{\sqrt{d_{model}}}+M)V
$$
其中：
$$
M_{i,j}=
\begin{cases}
0,& j\leq i\\
-\infty,& j>i
\end{cases}
$$

此时 $\text{softmax}$ 在 $e$ 的作用下，极小值会趋近于 $0$。



#### Cross Multi-Head Attention

注意 Decoder 部分中，Multi-Head 中的 $K,V$ 的计算来自 encoder 的输出，而 $Q$ 仍然在 decoder 中计算得出，此时的 Multi-Head 是**交叉多头注意力**。
$$
Q=X_{dec}W^{Q}\\
K=X_{enc}W^{K}\\
V=X_{enc}W^{V}
$$

> 由于 $K$ 来自于 encoder，要忽略的是encoder序列中的 <PAD>，因此 $M$ 来自 encoder。



### Output Layer

Decoder 输出形状是 $R^{B\times S\times d_{model}}$，最终由于要映射到词表空间，需要将最终输出形状定为 $R^{B\times S\times V_{dec}}$，因此最终输出为：
$$
Y = \text{softmax}(XW+b)
$$
损失函数使用交叉熵函数。



## Task

### Traning

以机器翻译作为任务。

1. 对于输入 Encoder 侧，在句子开头结尾引入两个特殊 token $\langle SOS\rangle$ 和 $\langle EOS\rangle$​​，表示句子的开头结尾。
    ```txt
    I love cat
    <SOS> I love cat <EOF>
    ```

2. 对于输出 Decoder 侧，由于 Decoder 本质是**预测下一个 token 的任务的自回归模型**，因此嵌入时需要右移，原始输出作为监督信号，即添加一个占位符 $\langle SOS\rangle$，表示起始，监督信号中结尾为占位符 $\langle EOF\rangle$，表示结束。​
    ```txt
    输入：<SOS> 我 爱  猫
    监督：  我  爱 猫 <EOF>
    ```

3. 除此之外，由于输入输出的 token 数量并不总是一致的，因此需要添加 $\langle PAD\rangle$ 表示占位符填充，使得最终的输入输出维度总是一致的。



### Inference

Encoder 输入原始要翻译的句子：
```txt
<SOS> I love cat <EOF>
```

Decoder 的输入：
```txt
1. 最开始只有 <SOS>，其余用 <PAD> 填充
2. 将输出作为最新位置的输入，反复中推理直到遇到 <EOF> 或者到达序列最长长度
```

