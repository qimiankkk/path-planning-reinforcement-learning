from __future__ import annotations

import torch

from src.routing.schemas import RoutingInstance


def collate_fixed_n(instances: list[RoutingInstance]) -> dict[str, torch.Tensor]:
    if not instances:
        raise ValueError("Cannot collate an empty batch")
    n = len(instances[0].landmarks)
    if any(len(inst.landmarks) != n for inst in instances):
        raise ValueError("collate_fixed_n requires all instances to have the same N")
    return {
        "coords": torch.tensor([inst.coords_proj for inst in instances], dtype=torch.float32),
        "distance_matrix": torch.tensor([inst.distance_matrix for inst in instances], dtype=torch.float32),
        "start_idx": torch.tensor([inst.start_idx for inst in instances], dtype=torch.long),
    }

