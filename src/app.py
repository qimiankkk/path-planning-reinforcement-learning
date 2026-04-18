from __future__ import annotations

from typing import Literal

import numpy as np
from pydantic import BaseModel, Field

from src.geo.city_loader import _city_config
from src.geo.distance_matrix import stitch_route_geometry
from src.geo.landmark_catalog import landmarks_by_id, load_landmarks
from src.routing.baselines import nearest_neighbor, route_length
from src.routing.instance import build_routing_instance
from src.routing.schemas import CityName, Landmark, RoutingInstance
from src.settings import REPO_ROOT, load_yaml


# ---------------------------------------------------------------------------
# Pydantic schemas
# ---------------------------------------------------------------------------

EncoderType = Literal["transformer", "gru"]
DecodeMode = Literal["greedy", "sample"]


class LandmarkOut(BaseModel):
    landmark_id: str
    city: str
    name: str
    lat: float
    lon: float
    category: str | None = None
    description: str | None = None

    @classmethod
    def from_landmark(cls, lm: Landmark) -> LandmarkOut:
        return cls(
            landmark_id=lm.landmark_id,
            city=lm.city,
            name=lm.name,
            lat=lm.lat,
            lon=lm.lon,
            category=lm.category,
            description=lm.description,
        )


class OptimizeRouteRequest(BaseModel):
    city: CityName
    landmark_ids: list[str] = Field(min_length=2, max_length=20)
    start_landmark_id: str
    encoder_type: EncoderType = "transformer"
    decode_mode: DecodeMode = "greedy"
    samples: int = Field(default=16, ge=1, le=256)


class RouteStop(BaseModel):
    order: int
    landmark: LandmarkOut


class RouteMetrics(BaseModel):
    total_distance_m: float
    estimated_walking_time_min: float
    nearest_neighbor_distance_m: float
    difference_vs_nearest_neighbor_m: float


class OptimizeRouteResponse(BaseModel):
    city: CityName
    route: list[RouteStop]
    polyline: list[tuple[float, float]]
    metrics: RouteMetrics


# ---------------------------------------------------------------------------
# Business logic
# ---------------------------------------------------------------------------

def supported_cities() -> list[str]:
    config = load_yaml(REPO_ROOT / "configs" / "cities.yaml")
    return sorted(config.get("cities", {}).keys())


def list_landmarks(city: str) -> list[LandmarkOut]:
    return [LandmarkOut.from_landmark(lm) for lm in load_landmarks(city)]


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


def optimize_from_precomputed(
    request: OptimizeRouteRequest,
    instance: RoutingInstance,
    route: list[int] | None = None,
    walking_speed_m_per_min: float = 80.0,
) -> OptimizeRouteResponse:
    nn = nearest_neighbor(instance.distance_matrix, instance.start_idx)
    if route is None:
        route = nn.route
        total = nn.length
    else:
        total = route_length(route, instance.distance_matrix)
    return OptimizeRouteResponse(
        city=request.city,
        route=[
            RouteStop(order=order, landmark=LandmarkOut.from_landmark(instance.landmarks[idx]))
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


def optimize_request_nearest_neighbor(request: OptimizeRouteRequest) -> OptimizeRouteResponse:
    landmarks, start_idx = select_landmarks_for_request(request)
    from src.geo.city_loader import load_city_graph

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


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def format_distance(meters: float) -> str:
    if meters >= 1000:
        return f"{meters / 1000:.2f} km"
    return f"{meters:.0f} m"


# ---------------------------------------------------------------------------
# Streamlit entrypoint
# ---------------------------------------------------------------------------

def main() -> None:
    try:
        import streamlit as st
        from streamlit_folium import st_folium
    except ImportError as exc:
        raise RuntimeError(
            "Streamlit UI requires `streamlit` and `streamlit-folium`. "
            "Install with `pip install -e .[ui]`."
        ) from exc

    from src.geo.rendering import render_route_map

    st.set_page_config(page_title="Walking Tour RL", layout="wide")
    cities = supported_cities()
    city = st.sidebar.selectbox("City", cities)
    encoder = st.sidebar.selectbox("Encoder", ["transformer", "gru"])
    decode_mode = st.sidebar.selectbox("Decode", ["greedy", "sample"])
    landmarks = list_landmarks(city)
    by_name = {lm.name: lm for lm in landmarks}
    selected_names = st.multiselect("Landmarks", list(by_name), default=list(by_name)[:5])
    start_name = st.selectbox("Start", selected_names or list(by_name))
    if st.button("Optimize") and selected_names:
        ids = [by_name[name].landmark_id for name in selected_names]
        request = OptimizeRouteRequest(
            city=city,
            landmark_ids=ids,
            start_landmark_id=by_name[start_name].landmark_id,
            encoder_type=encoder,
            decode_mode=decode_mode,
        )
        instance = straight_line_demo_instance(request)
        response = optimize_from_precomputed(request, instance)
        st.metric("Distance", format_distance(response.metrics.total_distance_m))
        st.metric("Walking time", f"{response.metrics.estimated_walking_time_min:.0f} min")
        rendered_route = [
            instance.landmarks.index(
                next(lm for lm in instance.landmarks if lm.landmark_id == stop.landmark.landmark_id)
            )
            for stop in response.route
        ]
        fmap = render_route_map(instance.landmarks, rendered_route, instance.path_cache)
        st_folium(fmap, use_container_width=True, height=600)
        st.table([{"Order": stop.order, "Stop": stop.landmark.name} for stop in response.route])


if __name__ == "__main__":
    main()
