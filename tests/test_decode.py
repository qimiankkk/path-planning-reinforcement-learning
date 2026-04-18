from __future__ import annotations

import torch

from src.models.routing_policy import RoutingPolicy
from src.routing.decode import decode_instance, greedy_decode


def test_decode_helpers_return_valid_route(toy_instance):
    torch.manual_seed(0)
    policy = RoutingPolicy(d_model=32, num_layers=1, num_heads=4, dropout=0.0)
    coords = torch.tensor(toy_instance.coords_proj, dtype=torch.float32)
    distances = torch.tensor(toy_instance.distance_matrix, dtype=torch.float32)
    route = greedy_decode(policy, coords, distances, start_idx=0)
    assert route[0] == 0
    assert sorted(route) == [0, 1, 2, 3]

    decoded = decode_instance(policy, toy_instance, greedy=True)
    assert decoded.route[0] == 0
    assert sorted(decoded.route) == [0, 1, 2, 3]
    assert decoded.length >= 0

