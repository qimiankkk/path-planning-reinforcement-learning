from __future__ import annotations

import torch
import torch.nn as nn

from src.models.weight_init import init_gru


class GRURouteEncoder(nn.Module):
    """GRU encoder for canonically ordered landmarks.

    Because GRUs are order-sensitive, callers should sort landmarks by a stable
    key such as landmark id before building training batches.
    """

    def __init__(self, d_model: int = 128, num_layers: int = 2, dropout: float = 0.1) -> None:
        super().__init__()
        self.gru = nn.GRU(
            input_size=d_model,
            hidden_size=d_model,
            num_layers=num_layers,
            dropout=dropout if num_layers > 1 else 0.0,
            batch_first=True,
        )
        init_gru(self.gru)

    def forward(self, embeddings: torch.Tensor) -> torch.Tensor:
        output, _ = self.gru(embeddings)
        return output

