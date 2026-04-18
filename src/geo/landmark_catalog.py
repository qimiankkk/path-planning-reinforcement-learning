from __future__ import annotations

from pathlib import Path

import pandas as pd

from src.geo.city_loader import _city_config
from src.routing.schemas import Landmark
from src.settings import project_path


def _catalog_path(city: str) -> Path:
    return project_path(_city_config(city)["landmark_catalog_path"])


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

