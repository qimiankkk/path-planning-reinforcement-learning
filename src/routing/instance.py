from __future__ import annotations

import hashlib
from pathlib import Path

import numpy as np

from src.geo.distance_matrix import compute_distance_matrix, compute_path_cache
from src.geo.landmark_catalog import load_landmarks
from src.geo.projection import project_landmarks
from src.geo.snapping import snap_landmarks_to_nodes
from src.routing.schemas import Landmark, RoutingInstance
from src.utils.io import read_pickle, write_pickle


def instance_cache_key(city: str, landmark_ids: list[str], start_idx: int) -> str:
    raw = "|".join([city, *landmark_ids, str(start_idx)])
    return hashlib.sha256(raw.encode("utf-8")).hexdigest()[:16]


def build_routing_instance(
    city: str,
    landmarks: list[Landmark],
    graph,
    start_idx: int = 0,
    cache_dir: str | Path | None = None,
) -> RoutingInstance:
    cache_path = None
    if cache_dir:
        key = instance_cache_key(city, [lm.landmark_id for lm in landmarks], start_idx)
        cache_path = Path(cache_dir) / f"{key}.pkl"
        if cache_path.exists():
            return read_pickle(cache_path)

    coords_proj = project_landmarks(landmarks, getattr(graph, "graph", {}).get("crs"))
    node_ids = snap_landmarks_to_nodes(graph, coords_proj)
    distance_matrix = compute_distance_matrix(graph, node_ids)
    path_cache = compute_path_cache(graph, node_ids)
    enriched = [
        Landmark(
            landmark_id=lm.landmark_id,
            city=lm.city,
            name=lm.name,
            lat=lm.lat,
            lon=lm.lon,
            category=lm.category,
            osm_node_id=node_id,
            x_proj=float(coords_proj[i, 0]),
            y_proj=float(coords_proj[i, 1]),
            description=lm.description,
        )
        for i, (lm, node_id) in enumerate(zip(landmarks, node_ids))
    ]
    instance = RoutingInstance(
        city=city,
        landmarks=enriched,
        coords_proj=coords_proj,
        distance_matrix=distance_matrix,
        path_cache=path_cache,
        start_idx=start_idx,
    )
    if cache_path:
        write_pickle(cache_path, instance)
    return instance


def sample_instance(
    city: str,
    n_landmarks: int,
    graph,
    seed: int | None = None,
    start_idx: int = 0,
) -> RoutingInstance:
    rng = np.random.default_rng(seed)
    catalog = load_landmarks(city)
    if n_landmarks > len(catalog):
        raise ValueError(f"Requested {n_landmarks} landmarks, catalog has {len(catalog)}")
    selected = list(rng.choice(catalog, size=n_landmarks, replace=False))
    return build_routing_instance(city, selected, graph, start_idx=start_idx)

