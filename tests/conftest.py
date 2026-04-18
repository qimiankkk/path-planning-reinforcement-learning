from __future__ import annotations

import networkx as nx
import numpy as np
import pytest

from src.routing.schemas import Landmark, RoutingInstance


@pytest.fixture
def toy_graph() -> nx.MultiDiGraph:
    graph = nx.MultiDiGraph()
    graph.add_node(0, x=0.0, y=0.0, lat=0.0, lon=0.0)
    graph.add_node(1, x=1.0, y=0.0, lat=0.0, lon=1.0)
    graph.add_node(2, x=1.0, y=1.0, lat=1.0, lon=1.0)
    graph.add_node(3, x=0.0, y=1.0, lat=1.0, lon=0.0)
    edges = [(0, 1), (1, 2), (2, 3), (3, 0)]
    for u, v in edges:
        graph.add_edge(u, v, length=1.0)
        graph.add_edge(v, u, length=1.0)
    return graph


@pytest.fixture
def toy_landmarks() -> list[Landmark]:
    return [
        Landmark("a", "manhattan", "A", 0.0, 0.0),
        Landmark("b", "manhattan", "B", 0.0, 1.0),
        Landmark("c", "manhattan", "C", 1.0, 1.0),
        Landmark("d", "manhattan", "D", 1.0, 0.0),
    ]


@pytest.fixture
def toy_instance(toy_landmarks: list[Landmark]) -> RoutingInstance:
    distance_matrix = np.array(
        [
            [0.0, 1.0, 3.0, 2.0],
            [1.0, 0.0, 1.0, 2.0],
            [3.0, 1.0, 0.0, 1.0],
            [2.0, 2.0, 1.0, 0.0],
        ],
        dtype=float,
    )
    coords = np.array([[lm.lon, lm.lat] for lm in toy_landmarks], dtype=float)
    cache = {
        (i, j): [(toy_landmarks[i].lat, toy_landmarks[i].lon), (toy_landmarks[j].lat, toy_landmarks[j].lon)]
        if i != j
        else [(toy_landmarks[i].lat, toy_landmarks[i].lon)]
        for i in range(4)
        for j in range(4)
    }
    return RoutingInstance(
        city="manhattan",
        landmarks=toy_landmarks,
        coords_proj=coords,
        distance_matrix=distance_matrix,
        path_cache=cache,
        start_idx=0,
    )

