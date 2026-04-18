from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import torch

from src.routing.baselines import route_length


@dataclass(frozen=True)
class DecodeResult:
    route: list[int]
    length: float
    log_prob_sum: torch.Tensor | None = None
    entropy: torch.Tensor | None = None


@torch.no_grad()
def greedy_decode(policy, coords: torch.Tensor, distance_matrix: torch.Tensor, start_idx: int = 0) -> list[int]:
    result = policy.sample_tour(
        coords.unsqueeze(0) if coords.ndim == 2 else coords,
        distance_matrix.unsqueeze(0) if distance_matrix.ndim == 2 else distance_matrix,
        torch.tensor([start_idx], device=coords.device),
        greedy=True,
    )
    return [int(i) for i in result["routes"][0]]


def decode_instance(policy, instance, greedy: bool = True, samples: int = 1) -> DecodeResult:
    coords = torch.as_tensor(instance.coords_proj, dtype=torch.float32)
    distances = torch.as_tensor(instance.distance_matrix, dtype=torch.float32)
    best_route: list[int] | None = None
    best_length = float("inf")
    log_prob_sum = None
    entropy = None
    for _ in range(samples):
        result = policy.sample_tour(
            coords.unsqueeze(0),
            distances.unsqueeze(0),
            torch.tensor([instance.start_idx]),
            greedy=greedy,
        )
        route = [int(i) for i in result["routes"][0]]
        length = route_length(route, np.asarray(instance.distance_matrix))
        if length < best_length:
            best_route = route
            best_length = length
            log_prob_sum = result.get("log_prob_sums")
            entropy = result.get("entropies")
    if best_route is None:
        raise RuntimeError("No route decoded")
    return DecodeResult(best_route, best_length, log_prob_sum, entropy)

