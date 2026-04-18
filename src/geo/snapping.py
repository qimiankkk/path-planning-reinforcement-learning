from __future__ import annotations

import math

import numpy as np
import networkx as nx


def snap_landmarks_to_nodes(graph: nx.MultiDiGraph, coords_proj: np.ndarray) -> list[int]:
    coords = np.asarray(coords_proj, dtype=float)
    if coords.ndim != 2 or coords.shape[1] != 2:
        raise ValueError(f"coords_proj must have shape (N, 2), got {coords.shape}")

    try:
        import osmnx as ox

        xs = coords[:, 0]
        ys = coords[:, 1]
        nearest = ox.distance.nearest_nodes(graph, xs, ys)
        return [int(node) for node in np.atleast_1d(nearest)]
    except ImportError:
        return [_nearest_node_bruteforce(graph, x, y) for x, y in coords]


def _nearest_node_bruteforce(graph: nx.MultiDiGraph, x: float, y: float) -> int:
    best_node = None
    best_dist = float("inf")
    for node, attrs in graph.nodes(data=True):
        nx_ = float(attrs.get("x", attrs.get("lon", 0.0)))
        ny_ = float(attrs.get("y", attrs.get("lat", 0.0)))
        dist = math.hypot(nx_ - x, ny_ - y)
        if dist < best_dist:
            best_node = node
            best_dist = dist
    if best_node is None:
        raise ValueError("Cannot snap landmarks on an empty graph")
    return int(best_node)

