from __future__ import annotations

import numpy as np
import networkx as nx


def compute_distance_matrix(graph: nx.MultiDiGraph, node_ids: list[int]) -> np.ndarray:
    n = len(node_ids)
    distances = np.zeros((n, n), dtype=float)
    for i, source in enumerate(node_ids):
        lengths = nx.single_source_dijkstra_path_length(graph, source, weight="length")
        for j, target in enumerate(node_ids):
            if i == j:
                distances[i, j] = 0.0
                continue
            if target not in lengths:
                raise ValueError(f"No walking path between snapped nodes {source} and {target}")
            distances[i, j] = float(lengths[target])
    return distances


def compute_path_cache(
    graph: nx.MultiDiGraph,
    node_ids: list[int],
) -> dict[tuple[int, int], list[tuple[float, float]]]:
    cache: dict[tuple[int, int], list[tuple[float, float]]] = {}
    for i, source in enumerate(node_ids):
        for j, target in enumerate(node_ids):
            if i == j:
                cache[(i, j)] = [_node_latlon(graph, source)]
                continue
            try:
                path = nx.shortest_path(graph, source, target, weight="length")
            except nx.NetworkXNoPath as exc:
                raise ValueError(f"No path between snapped nodes {source} and {target}") from exc
            cache[(i, j)] = [_node_latlon(graph, node) for node in path]
    return cache


def stitch_route_geometry(
    route: list[int],
    path_cache: dict[tuple[int, int], list[tuple[float, float]]],
) -> list[tuple[float, float]]:
    if not route:
        return []
    stitched: list[tuple[float, float]] = []
    for src, dst in zip(route[:-1], route[1:]):
        segment = path_cache[(src, dst)]
        if stitched and segment:
            stitched.extend(segment[1:])
        else:
            stitched.extend(segment)
    return stitched


def _node_latlon(graph: nx.MultiDiGraph, node: int) -> tuple[float, float]:
    attrs = graph.nodes[node]
    lat = attrs.get("lat", attrs.get("y"))
    lon = attrs.get("lon", attrs.get("x"))
    if lat is None or lon is None:
        raise ValueError(f"Node {node} is missing lat/lon or x/y attributes")
    return (float(lat), float(lon))

