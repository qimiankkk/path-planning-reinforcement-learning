from __future__ import annotations

from pathlib import Path

import pandas as pd

from src.routing.schemas import Landmark
from src.settings import REPO_ROOT, load_yaml, project_path


def _catalog_path(city: str) -> Path:
    config = load_yaml(REPO_ROOT / "configs" / "cities.yaml")
    cities = config.get("cities", {})
    if city not in cities:
        raise ValueError(f"Unsupported city {city!r}; expected one of {sorted(cities)}")
    return project_path(cities[city]["landmark_catalog_path"])


def load_landmarks(city: str) -> list[Landmark]:
    path = _catalog_path(city)
    if not path.exists():
        raise FileNotFoundError(f"Landmark catalog not found: {path}")
    frame = pd.read_csv(path)
    landmarks: list[Landmark] = []
    for row in frame.to_dict(orient="records"):
        landmarks.append(
            Landmark(
                landmark_id=str(row["landmark_id"]),
                city=str(row["city"]),
                name=str(row["name"]),
                lat=float(row["lat"]),
                lon=float(row["lon"]),
                category=None if pd.isna(row.get("category")) else str(row.get("category")),
                description=None if pd.isna(row.get("description")) else str(row.get("description")),
            )
        )
    return landmarks


def landmarks_by_id(city: str) -> dict[str, Landmark]:
    return {lm.landmark_id: lm for lm in load_landmarks(city)}

