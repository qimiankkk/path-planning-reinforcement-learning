from __future__ import annotations

import torch
import torch.nn as nn

from src.models.weight_init import init_transformer


class TransformerRouteEncoder(nn.Module):
    def __init__(
        self,
        d_model: int = 128,
        num_layers: int = 3,
        num_heads: int = 8,
        dropout: float = 0.1,
    ) -> None:
        super().__init__()
        layer = nn.TransformerEncoderLayer(
            d_model=d_model,
            nhead=num_heads,
            dim_feedforward=4 * d_model,
            dropout=dropout,
            batch_first=True,
            activation="gelu",
        )
        self.encoder = nn.TransformerEncoder(layer, num_layers=num_layers)
        init_transformer(self.encoder)

    def forward(self, embeddings: torch.Tensor) -> torch.Tensor:
        return self.encoder(embeddings)

