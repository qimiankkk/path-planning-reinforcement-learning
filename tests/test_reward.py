from __future__ import annotations

from src.routing.reward import route_length, route_reward


def test_route_length_and_reward(toy_instance):
    route = [0, 1, 2, 3]
    assert route_length(route, toy_instance.distance_matrix) == 3.0
    assert route_reward(route, toy_instance.distance_matrix) == -3.0
    assert route_length([0], toy_instance.distance_matrix) == 0.0

