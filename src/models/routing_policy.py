from __future__ import annotations

import torch
import torch.nn as nn

from src.models.common import CoordinateEmbedding
from src.models.gru_encoder import GRURouteEncoder
from src.models.pointer_decoder import PointerDecoder
from src.models.transformer_encoder import TransformerRouteEncoder


class RoutingPolicy(nn.Module):
    def __init__(
        self,
        encoder_type: str = "transformer",
        d_model: int = 128,
        num_layers: int = 3,
        num_heads: int = 8,
        dropout: float = 0.1,
        use_distance_feature: bool = True,
    ) -> None:
        super().__init__()
        self.encoder_type = encoder_type
        self.embedding = CoordinateEmbedding(d_model)
        if encoder_type == "transformer":
            self.encoder = TransformerRouteEncoder(d_model, num_layers, num_heads, dropout)
        elif encoder_type == "gru":
            self.encoder = GRURouteEncoder(d_model, num_layers, dropout)
        else:
            raise ValueError("encoder_type must be 'transformer' or 'gru'")
        self.decoder = PointerDecoder(d_model, use_distance_feature=use_distance_feature)

    def encode(self, coords: torch.Tensor) -> torch.Tensor:
        if coords.ndim == 2:
            coords = coords.unsqueeze(0)
        return self.encoder(self.embedding(coords))

    def decode_step(
        self,
        hidden: torch.Tensor,
        current_idx: torch.Tensor,
        visited_mask: torch.Tensor,
        distance_row: torch.Tensor | None = None,
    ):
        return self.decoder(hidden, current_idx, visited_mask, distance_row)

    def sample_tour(
        self,
        coords: torch.Tensor,
        distance_matrix: torch.Tensor,
        start_idx: torch.Tensor | int,
        greedy: bool = False,
    ) -> dict[str, torch.Tensor | list[list[int]]]:
        if coords.ndim != 3:
            raise ValueError(f"coords must have shape (B, N, 2), got {tuple(coords.shape)}")
        if distance_matrix.shape != coords.shape[:2] + coords.shape[1:2]:
            raise ValueError(
                "distance_matrix must have shape (B, N, N); "
                f"got {tuple(distance_matrix.shape)} for coords {tuple(coords.shape)}"
            )
        batch, n, _ = coords.shape
        device = coords.device
        if isinstance(start_idx, int):
            current = torch.full((batch,), start_idx, dtype=torch.long, device=device)
        else:
            current = start_idx.to(device=device, dtype=torch.long).view(batch)

        hidden = self.encode(coords)
        visited = torch.zeros((batch, n), dtype=torch.bool, device=device)
        visited[torch.arange(batch, device=device), current] = True
        routes = [[int(i)] for i in current.detach().cpu().tolist()]
        log_probs: list[torch.Tensor] = []
        entropies: list[torch.Tensor] = []

        for _ in range(n - 1):
            distance_row = distance_matrix[torch.arange(batch, device=device), current]
            _, dist = self.decode_step(hidden, current, visited, distance_row)
            action = torch.argmax(dist.logits, dim=-1) if greedy else dist.sample()
            log_probs.append(dist.log_prob(action))
            entropies.append(dist.entropy())
            visited[torch.arange(batch, device=device), action] = True
            current = action
            for b, idx in enumerate(action.detach().cpu().tolist()):
                routes[b].append(int(idx))

        if log_probs:
            log_prob_sums = torch.stack(log_probs, dim=0).sum(dim=0)
            entropy_means = torch.stack(entropies, dim=0).mean(dim=0)
        else:
            log_prob_sums = torch.zeros(batch, device=device)
            entropy_means = torch.zeros(batch, device=device)
        return {
            "routes": routes,
            "log_prob_sums": log_prob_sums,
            "entropies": entropy_means,
            "visited_mask": visited,
        }

