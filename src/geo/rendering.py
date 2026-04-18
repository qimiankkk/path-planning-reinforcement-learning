from __future__ import annotations

from src.geo.distance_matrix import stitch_route_geometry
from src.routing.schemas import Landmark


def render_route_map(
    landmarks: list[Landmark],
    route: list[int],
    path_cache: dict[tuple[int, int], list[tuple[float, float]]],
):
    try:
        import folium
    except ImportError as exc:
        raise RuntimeError("Map rendering requires folium. Install with `pip install -e .[geo]`.") from exc

    center = [landmarks[route[0]].lat, landmarks[route[0]].lon] if route else [0.0, 0.0]
    fmap = folium.Map(location=center, zoom_start=14)
    geometry = stitch_route_geometry(route, path_cache)
    if geometry:
        folium.PolyLine(geometry, color="#0066cc", weight=5, opacity=0.85).add_to(fmap)
    for order, idx in enumerate(route, start=1):
        lm = landmarks[idx]
        folium.Marker(
            [lm.lat, lm.lon],
            tooltip=f"{order}. {lm.name}",
            popup=lm.name,
        ).add_to(fmap)
    return fmap

