"""
Transformer
"""

import torch
import torch.nn as nn
from src.models.encoder import Encoder
from src.models.decoder import Decoder
from src.models.components.embedding import InputEmbedding
from src.models.components.position import PositionalEncoding
from src.models.layers.projection_layer import ProjectionLayer

class Transformer(nn.Module):

    def __init__(
            self,
            encoder_embedding: InputEmbedding,
            encoder_position: PositionalEncoding, 
            encoder: Encoder,
            decoder_embedding: InputEmbedding,
            decoder_position: PositionalEncoding,
            decoder: Decoder,
            projection_layer: ProjectionLayer,
            ) -> None:
        super().__init__()
        self.encoder_embedding = encoder_embedding
        self.encoder_position = encoder_position
        self.encoder = encoder
        self.decoder_embedding = decoder_embedding
        self.decoder_position = decoder_position
        self.decoder = decoder
        self.projection_layer = projection_layer

    def encode(
            self,
            X: torch.Tensor,
            encoder_mask: torch.Tensor,
            ) -> torch.Tensor:
        encoder_input = self.encoder_position(self.encoder_embedding(X))
        return self.encoder(encoder_input, encoder_mask)

    def decode(
            self, 
            X: torch.Tensor, 
            encoder_output: torch.Tensor,
            encoder_mask: torch.Tensor, 
            decoder_mask: torch.Tensor
            ) -> torch.Tensor:
        decoder_input = self.decoder_position(self.decoder_embedding(X))
        return self.decoder(decoder_input, encoder_output, encoder_mask, decoder_mask)

    def project(
            self,
            X: torch.Tensor
            ) -> torch.Tensor:
        return self.projection_layer(X)