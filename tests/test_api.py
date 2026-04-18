from __future__ import annotations

from src.api.routes import optimize_from_precomputed
from src.api.schemas import OptimizeRouteRequest


def test_optimize_response_from_precomputed_instance(toy_instance):
    request = OptimizeRouteRequest(
        city="manhattan",
        landmark_ids=[lm.landmark_id for lm in toy_instance.landmarks],
        start_landmark_id="a",
    )
    response = optimize_from_precomputed(request, toy_instance, route=[0, 1, 2, 3])
    assert response.city == "manhattan"
    assert [stop.landmark.landmark_id for stop in response.route] == ["a", "b", "c", "d"]
    assert response.metrics.total_distance_m == 3.0
    assert response.metrics.estimated_walking_time_min == 3.0 / 80.0

