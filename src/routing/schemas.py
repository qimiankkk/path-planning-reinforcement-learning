from __future__ import annotations

from dataclasses import dataclass, field
from typing import Literal

import numpy as np


CityName = Literal["manhattan", "london", "beijing", "paris"]


@dataclass(frozen=True)
class Landmark:
    landmark_id: str
    city: str
    name: str
    lat: float
    lon: float
    category: str | None = None
    osm_node_id: int | None = None
    x_proj: float | None = None
    y_proj: float | None = None
    description: str | None = None


@dataclass
class RoutingInstance:
    city: str
    landmarks: list[Landmark]
    coords_proj: np.ndarray
    distance_matrix: np.ndarray
    path_cache: dict[tuple[int, int], list[tuple[float, float]]] = field(default_factory=dict)
    start_idx: int = 0

    def __post_init__(self) -> None:
        n = len(self.landmarks)
        coords = np.asarray(self.coords_proj, dtype=float)
        distances = np.asarray(self.distance_matrix, dtype=float)
        if coords.shape != (n, 2):
            raise ValueError(f"coords_proj must have shape ({n}, 2), got {coords.shape}")
        if distances.shape != (n, n):
            raise ValueError(f"distance_matrix must have shape ({n}, {n}), got {distances.shape}")
        if not 0 <= self.start_idx < n:
            raise ValueError(f"start_idx {self.start_idx} out of range for {n} landmarks")
        if np.any(~np.isfinite(distances)):
            raise ValueError("distance_matrix must contain only finite values")
        self.coords_proj = coords
        self.distance_matrix = distances


@dataclass
class RoutingState:
    visited_mask: np.ndarray
    current_idx: int
    route: list[int]
    step_idx: int
    done: bool

