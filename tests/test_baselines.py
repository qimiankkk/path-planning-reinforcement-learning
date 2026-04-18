from __future__ import annotations

from src.routing.baselines import brute_force_optimum, nearest_neighbor_route, random_route, route_length


def test_nearest_neighbor_route_is_valid(toy_instance):
    route = nearest_neighbor_route(toy_instance.distance_matrix, start_idx=0)
    assert route == [0, 1, 2, 3]
    assert sorted(route) == [0, 1, 2, 3]


def test_brute_force_optimum_finds_known_route(toy_instance):
    result = brute_force_optimum(toy_instance.distance_matrix, start_idx=0)
    assert result.route == [0, 1, 2, 3]
    assert result.length == 3.0


def test_random_route_keeps_start():
    route = random_route(5, start_idx=2)
    assert route[0] == 2
    assert sorted(route) == [0, 1, 2, 3, 4]


def test_route_length(toy_instance):
    assert route_length([0, 1, 2, 3], toy_instance.distance_matrix) == 3.0
    assert route_length([0], toy_instance.distance_matrix) == 0.0

