from __future__ import annotations

import math

import torch
import torch.nn as nn
from torch.distributions import Categorical

from src.models.common import gather_nodes
from src.models.weight_init import init_linear


class PointerDecoder(nn.Module):
    def __init__(self, d_model: int = 128, use_distance_feature: bool = True) -> None:
        super().__init__()
        self.query = nn.Linear(2 * d_model, d_model)
        self.key = nn.Linear(d_model, d_model)
        self.distance_weight = nn.Parameter(torch.tensor(0.1)) if use_distance_feature else None
        init_linear(self.query)
        init_linear(self.key)

    def forward(
        self,
        hidden: torch.Tensor,
        current_idx: torch.Tensor,
        visited_mask: torch.Tensor,
        distance_row: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, Categorical]:
        if hidden.ndim != 3:
            raise ValueError(f"hidden must have shape (B, N, D), got {tuple(hidden.shape)}")
        if visited_mask.shape != hidden.shape[:2]:
            raise ValueError(
                f"visited_mask must have shape {tuple(hidden.shape[:2])}, got {tuple(visited_mask.shape)}"
            )
        h_bar = hidden.mean(dim=1)
        h_prev = gather_nodes(hidden, current_idx)
        query = self.query(torch.cat([h_bar, h_prev], dim=-1)).unsqueeze(1)
        keys = self.key(hidden)
        logits = (query * keys).sum(dim=-1) / math.sqrt(hidden.shape[-1])

        if self.distance_weight is not None and distance_row is not None:
            dist = distance_row.float()
            mean = dist.mean(dim=1, keepdim=True)
            std = dist.std(dim=1, keepdim=True).clamp_min(1e-8)
            logits = logits + self.distance_weight * (-(dist - mean) / std)

        logits = logits.masked_fill(visited_mask.bool(), torch.finfo(logits.dtype).min)
        if torch.any(torch.all(visited_mask.bool(), dim=1)):
            raise ValueError("decode_step received a batch row with no valid actions")
        return logits, Categorical(logits=logits)

