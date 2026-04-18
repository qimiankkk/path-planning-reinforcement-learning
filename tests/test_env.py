from __future__ import annotations

import pytest

from src.routing.env import RoutingEnv


def test_env_reset_masks_start(toy_instance):
    env = RoutingEnv(toy_instance)
    state = env.reset()
    assert state.current_idx == 0
    assert state.route == [0]
    assert env.valid_action_mask(state).tolist() == [False, True, True, True]


def test_env_step_rejects_visited_and_accumulates_rewards(toy_instance):
    env = RoutingEnv(toy_instance)
    state = env.reset()
    with pytest.raises(ValueError, match="already been visited"):
        env.step(state, 0)

    state, reward, done, info = env.step(state, 1)
    assert reward == -1.0
    assert not done
    assert info["route_length"] == 1.0
    state, reward, done, _ = env.step(state, 2)
    assert reward == -1.0
    state, reward, done, _ = env.step(state, 3)
    assert reward == -1.0
    assert done
    assert state.route == [0, 1, 2, 3]
    assert env.route_length(state.route) == 3.0

