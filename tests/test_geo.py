from __future__ import annotations

import numpy as np

from src.geo.distance_matrix import compute_distance_matrix, compute_path_cache, stitch_route_geometry
from src.geo.projection import project_landmarks
from src.geo.snapping import snap_landmarks_to_nodes


def test_project_landmarks_without_crs_uses_lon_lat(toy_landmarks):
    coords = project_landmarks(toy_landmarks, city_crs=None)
    assert coords.shape == (4, 2)
    np.testing.assert_allclose(coords[0], [0.0, 0.0])
    np.testing.assert_allclose(coords[2], [1.0, 1.0])


def test_snapping_distance_matrix_and_path_cache(toy_graph, toy_landmarks):
    coords = project_landmarks(toy_landmarks, city_crs=None)
    node_ids = snap_landmarks_to_nodes(toy_graph, coords)
    assert node_ids == [0, 1, 2, 3]
    matrix = compute_distance_matrix(toy_graph, node_ids)
    np.testing.assert_allclose(np.diag(matrix), np.zeros(4))
    assert matrix[0, 2] == 2.0
    cache = compute_path_cache(toy_graph, node_ids)
    assert (0, 2) in cache
    geometry = stitch_route_geometry([0, 1, 2], cache)
    assert geometry[0] == (0.0, 0.0)
    assert geometry[-1] == (1.0, 1.0)

