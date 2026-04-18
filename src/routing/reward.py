from __future__ import annotations

import numpy as np


def route_length(route: list[int], distance_matrix: np.ndarray) -> float:
    if len(route) < 2:
        return 0.0
    total = 0.0
    for src, dst in zip(route[:-1], route[1:]):
        total += float(distance_matrix[src, dst])
    return total


def route_reward(route: list[int], distance_matrix: np.ndarray) -> float:
    return -route_length(route, distance_matrix)

