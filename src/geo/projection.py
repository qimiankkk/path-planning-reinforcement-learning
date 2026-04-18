from __future__ import annotations

import numpy as np

from src.routing.schemas import Landmark


def project_landmarks(landmarks: list[Landmark], city_crs=None) -> np.ndarray:
    lons = np.array([lm.lon for lm in landmarks], dtype=float)
    lats = np.array([lm.lat for lm in landmarks], dtype=float)
    if city_crs is None:
        return np.column_stack([lons, lats])

    try:
        from pyproj import Transformer
    except ImportError as exc:
        raise RuntimeError("Projecting landmarks to a city CRS requires pyproj. Install with `pip install -e .[geo]`.") from exc

    transformer = Transformer.from_crs("EPSG:4326", city_crs, always_xy=True)
    x, y = transformer.transform(lons, lats)
    return np.column_stack([x, y]).astype(float)

