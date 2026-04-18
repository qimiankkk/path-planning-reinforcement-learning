from __future__ import annotations

import torch

from src.models.routing_policy import RoutingPolicy


def test_decode_step_masks_visited_nodes():
    torch.manual_seed(0)
    policy = RoutingPolicy(d_model=32, num_layers=1, num_heads=4, dropout=0.0)
    coords = torch.rand(2, 4, 2)
    distances = torch.rand(2, 4, 4)
    hidden = policy.encode(coords)
    visited = torch.tensor([[True, False, False, False], [False, True, False, False]])
    current = torch.tensor([0, 1])
    logits, dist = policy.decode_step(hidden, current, visited, distances[:, 0])
    probs = dist.probs
    assert logits.shape == (2, 4)
    assert torch.allclose(probs.sum(dim=1), torch.ones(2))
    assert probs[0, 0] == 0
    assert probs[1, 1] == 0


def test_greedy_sample_tour_returns_permutations():
    torch.manual_seed(0)
    policy = RoutingPolicy(d_model=32, num_layers=1, num_heads=4, dropout=0.0)
    coords = torch.rand(3, 5, 2)
    distances = torch.rand(3, 5, 5)
    result = policy.sample_tour(coords, distances, torch.tensor([0, 1, 2]), greedy=True)
    assert len(result["routes"]) == 3
    for route, start in zip(result["routes"], [0, 1, 2]):
        assert route[0] == start
        assert sorted(route) == [0, 1, 2, 3, 4]
    assert result["log_prob_sums"].shape == (3,)
    assert result["entropies"].shape == (3,)

