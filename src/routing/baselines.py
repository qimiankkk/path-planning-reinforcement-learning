from __future__ import annotations

import itertools
import random
from dataclasses import dataclass

import numpy as np


def route_length(route: list[int], distance_matrix: np.ndarray) -> float:
    if len(route) < 2:
        return 0.0
    total = 0.0
    for src, dst in zip(route[:-1], route[1:]):
        total += float(distance_matrix[src, dst])
    return total


@dataclass(frozen=True)
class RouteResult:
    route: list[int]
    length: float


def random_route(n: int, start_idx: int = 0, rng: random.Random | None = None) -> list[int]:
    if not 0 <= start_idx < n:
        raise ValueError(f"start_idx {start_idx} out of range for n={n}")
    rng = rng or random.Random()
    remaining = [i for i in range(n) if i != start_idx]
    rng.shuffle(remaining)
    return [start_idx, *remaining]


def nearest_neighbor_route(distance_matrix: np.ndarray, start_idx: int = 0) -> list[int]:
    d = np.asarray(distance_matrix, dtype=float)
    n = d.shape[0]
    if d.shape != (n, n):
        raise ValueError("distance_matrix must be square")
    if not 0 <= start_idx < n:
        raise ValueError(f"start_idx {start_idx} out of range for n={n}")
    route = [start_idx]
    unvisited = set(range(n))
    unvisited.remove(start_idx)
    current = start_idx
    while unvisited:
        next_idx = min(unvisited, key=lambda j: (float(d[current, j]), j))
        route.append(next_idx)
        unvisited.remove(next_idx)
        current = next_idx
    return route


def nearest_neighbor(distance_matrix: np.ndarray, start_idx: int = 0) -> RouteResult:
    route = nearest_neighbor_route(distance_matrix, start_idx)
    return RouteResult(route=route, length=route_length(route, distance_matrix))


def brute_force_optimum(distance_matrix: np.ndarray, start_idx: int = 0, max_n: int = 9) -> RouteResult:
    d = np.asarray(distance_matrix, dtype=float)
    n = d.shape[0]
    if n > max_n:
        raise ValueError(f"brute_force_optimum is limited to n <= {max_n}, got {n}")
    best_route: list[int] | None = None
    best_length = float("inf")
    for suffix in itertools.permutations(i for i in range(n) if i != start_idx):
        route = [start_idx, *suffix]
        length = route_length(route, d)
        if length < best_length:
            best_route = route
            best_length = length
    if best_route is None:
        best_route = [start_idx]
        best_length = 0.0
    return RouteResult(route=best_route, length=best_length)

