from __future__ import annotations

import numpy as np

from src.api.schemas import LandmarkOut, OptimizeRouteRequest, OptimizeRouteResponse, RouteMetrics, RouteStop
from src.geo.city_loader import load_city_graph
from src.geo.distance_matrix import stitch_route_geometry
from src.geo.landmark_catalog import landmarks_by_id, load_landmarks
from src.routing.instance import build_routing_instance
from src.routing.baselines import nearest_neighbor
from src.routing.reward import route_length
from src.routing.schemas import RoutingInstance
from src.settings import REPO_ROOT


SUPPORTED_CITIES = ["manhattan", "london", "beijing", "paris"]


def list_cities() -> list[str]:
    return SUPPORTED_CITIES


def list_landmarks(city: str) -> list[LandmarkOut]:
    return [LandmarkOut(**lm.__dict__) for lm in load_landmarks(city)]


def optimize_from_precomputed(
    request: OptimizeRouteRequest,
    instance: RoutingInstance,
    route: list[int] | None = None,
    walking_speed_m_per_min: float = 80.0,
) -> OptimizeRouteResponse:
    """Build a response when an instance and decoded route are already available.

    The live app wires this to graph loading and policy inference. Tests and early
    demos can pass a deterministic baseline route while the checkpoint is absent.
    """

    if route is None:
        route = nearest_neighbor(instance.distance_matrix, instance.start_idx).route
    total = route_length(route, instance.distance_matrix)
    nn = nearest_neighbor(instance.distance_matrix, instance.start_idx)
    return OptimizeRouteResponse(
        city=request.city,
        route=[
            RouteStop(order=order, landmark=LandmarkOut(**instance.landmarks[idx].__dict__))
            for order, idx in enumerate(route, start=1)
        ],
        polyline=stitch_route_geometry(route, instance.path_cache),
        metrics=RouteMetrics(
            total_distance_m=float(total),
            estimated_walking_time_min=float(total / walking_speed_m_per_min),
            nearest_neighbor_distance_m=float(nn.length),
            difference_vs_nearest_neighbor_m=float(total - nn.length),
        ),
    )


def select_landmarks_for_request(request: OptimizeRouteRequest):
    catalog = landmarks_by_id(request.city)
    missing = [lm_id for lm_id in request.landmark_ids if lm_id not in catalog]
    if missing:
        raise ValueError(f"Unknown landmark ids: {missing}")
    if request.start_landmark_id not in request.landmark_ids:
        raise ValueError("start_landmark_id must be included in landmark_ids")
    landmarks = [catalog[lm_id] for lm_id in request.landmark_ids]
    start_idx = request.landmark_ids.index(request.start_landmark_id)
    return landmarks, start_idx


def optimize_request_nearest_neighbor(request: OptimizeRouteRequest) -> OptimizeRouteResponse:
    landmarks, start_idx = select_landmarks_for_request(request)
    graph = load_city_graph(request.city)
    instance = build_routing_instance(
        request.city,
        landmarks,
        graph,
        start_idx=start_idx,
        cache_dir=REPO_ROOT / "data" / "caches",
    )
    return optimize_from_precomputed(request, instance)


def straight_line_demo_instance(request: OptimizeRouteRequest) -> RoutingInstance:
    """Offline fallback used before city graph caches are built."""

    landmarks, start_idx = select_landmarks_for_request(request)
    coords = np.array([[lm.lon, lm.lat] for lm in landmarks], dtype=float)
    n = len(landmarks)
    distances = np.zeros((n, n), dtype=float)
    cache = {}
    for i, a in enumerate(landmarks):
        for j, b in enumerate(landmarks):
            distances[i, j] = float(np.hypot(coords[i, 0] - coords[j, 0], coords[i, 1] - coords[j, 1]) * 111_000)
            cache[(i, j)] = [(a.lat, a.lon), (b.lat, b.lon)] if i != j else [(a.lat, a.lon)]
    return RoutingInstance(
        city=request.city,
        landmarks=landmarks,
        coords_proj=coords,
        distance_matrix=distances,
        path_cache=cache,
        start_idx=start_idx,
    )
