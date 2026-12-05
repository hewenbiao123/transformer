"""
Build every components and layer in transformer.
"""


import torch.nn as nn
from src.config import ModelConfig
from src.models.components.embedding import InputEmbedding
from src.models.components.position import PositionalEncoding
from src.models.components.attention import MultiHeadAttentionBlock
from src.models.components.feed_forward import FeedForwardBlock

from src.models.layers.encoder_layer import EncoderLayer
from src.models.layers.decoder_layer import DecoderLayer

from src.models.encoder import Encoder
from src.models.decoder import Decoder
from src.models.layers.projection_layer import ProjectionLayer

from src.models.transformer import Transformer




def build_transformer(config: ModelConfig, encoder_vocab_size: int, decoder_vocab_size: int) -> Transformer:
    
    # Create the embedding layers
    encoder_embedding = InputEmbedding(config.d_model, encoder_vocab_size)
    decoder_embedding = InputEmbedding(config.d_model, decoder_vocab_size)

    # Create the positional encoding layers
    encoder_position = PositionalEncoding(config.encoder_seq_len, config.d_model, config.dropout)
    decoder_position = PositionalEncoding(config.decoder_seq_len, config.d_model, config.dropout)

    # Create the encoder layers
    encoder_layers = nn.ModuleList()
    for _ in range(config.num_encoder_layers):
        attention_block = MultiHeadAttentionBlock(config.d_model, config.h, config.dropout)
        feed_forward_block = FeedForwardBlock(config.d_model, config.d_ff, config.dropout)
        encoder_layers.append(EncoderLayer(attention_block, feed_forward_block, config.d_model, config.dropout))

    # Create the decoder layers
    decoder_layers = nn.ModuleList()
    for _ in range(config.num_decoder_layers):
        mask_attention_block = MultiHeadAttentionBlock(config.d_model, config.h, config.dropout)
        cross_attention_block = MultiHeadAttentionBlock(config.d_model, config.h, config.dropout)
        feed_forward_block = FeedForwardBlock(config.d_model, config.d_ff, config.dropout)
        decoder_layers.append(DecoderLayer(mask_attention_block, cross_attention_block, feed_forward_block, config.d_model, config.dropout))

    # Create the encoder, decoder
    encoder = Encoder(config.d_model, encoder_layers)
    decoder = Decoder(config.d_model, decoder_layers)

    # Create the projection layer
    projection_layer = ProjectionLayer(config.d_model, decoder_vocab_size)

    # Create the transformer
    transformer = Transformer(encoder_embedding, encoder_position, encoder, decoder_embedding, decoder_position, decoder, projection_layer)

    # Initialize the parameters by Xavier-Uniform
    for parameter in transformer.parameters():
        # Skip the gamma and beta in Norm Layer
        if parameter.dim() > 1:
            nn.init.xavier_uniform_(parameter) 

    return transformer
