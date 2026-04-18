from __future__ import annotations

from pathlib import Path

import networkx as nx

from src.settings import REPO_ROOT, load_yaml, project_path
from src.utils.io import ensure_dir


def _city_config(city: str) -> dict:
    config = load_yaml(REPO_ROOT / "configs" / "cities.yaml")
    cities = config.get("cities", {})
    if city not in cities:
        raise ValueError(f"Unsupported city {city!r}; expected one of {sorted(cities)}")
    return cities[city]


def load_city_graph(city: str) -> nx.MultiDiGraph:
    cfg = _city_config(city)
    cache_path = project_path(cfg["graph_cache_path"])
    if cache_path.exists():
        try:
            import osmnx as ox
        except ImportError as exc:
            raise RuntimeError("Loading GraphML city graphs requires osmnx. Install with `pip install -e .[geo]`.") from exc
        return ox.load_graphml(cache_path)

    try:
        import osmnx as ox
    except ImportError as exc:
        raise RuntimeError("Downloading city graphs requires osmnx. Install with `pip install -e .[geo]`.") from exc

    ensure_dir(cache_path.parent)
    graph = ox.graph_from_place(cfg["place_name"], network_type="walk", simplify=True)
    projected = ox.project_graph(graph)
    ox.save_graphml(projected, cache_path)
    return projected


def save_graph_pickle(graph: nx.MultiDiGraph, path: str | Path) -> None:
    ensure_dir(Path(path).parent)
    nx.write_gpickle(graph, path)

