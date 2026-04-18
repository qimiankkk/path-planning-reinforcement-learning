from __future__ import annotations

import torch
import torch.nn as nn

from src.models.weight_init import init_linear


class CoordinateEmbedding(nn.Module):
    def __init__(self, d_model: int) -> None:
        super().__init__()
        self.proj = nn.Linear(2, d_model)
        init_linear(self.proj)

    def forward(self, coords: torch.Tensor) -> torch.Tensor:
        if coords.ndim != 3 or coords.shape[-1] != 2:
            raise ValueError(f"coords must have shape (B, N, 2), got {tuple(coords.shape)}")
        return self.proj(coords.float())


def gather_nodes(hidden: torch.Tensor, indices: torch.Tensor) -> torch.Tensor:
    batch = hidden.shape[0]
    return hidden[torch.arange(batch, device=hidden.device), indices.long()]

