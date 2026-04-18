from __future__ import annotations

from src.routing.baselines import nearest_neighbor
from src.routing.decode import decode_instance


def evaluate_policy(policy, instances: list) -> dict[str, float]:
    policy_lengths: list[float] = []
    nn_lengths: list[float] = []
    wins = 0
    for instance in instances:
        decoded = decode_instance(policy, instance, greedy=True)
        nn = nearest_neighbor(instance.distance_matrix, instance.start_idx)
        policy_lengths.append(decoded.length)
        nn_lengths.append(nn.length)
        wins += int(decoded.length < nn.length)
    n = max(len(instances), 1)
    return {
        "mean_policy_length": sum(policy_lengths) / n,
        "mean_nearest_neighbor_length": sum(nn_lengths) / n,
        "policy_beats_nearest_neighbor_pct": 100.0 * wins / n,
    }

