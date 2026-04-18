from __future__ import annotations

import numpy as np

from src.routing.baselines import route_length
from src.routing.schemas import RoutingInstance, RoutingState


class RoutingEnv:
    def __init__(self, instance: RoutingInstance | None = None) -> None:
        self.instance = instance

    def reset(self, instance: RoutingInstance | None = None) -> RoutingState:
        if instance is not None:
            self.instance = instance
        if self.instance is None:
            raise ValueError("RoutingEnv.reset requires a RoutingInstance")
        n = len(self.instance.landmarks)
        visited = np.zeros(n, dtype=bool)
        visited[self.instance.start_idx] = True
        return RoutingState(
            visited_mask=visited,
            current_idx=self.instance.start_idx,
            route=[self.instance.start_idx],
            step_idx=0,
            done=n <= 1,
        )

    def valid_action_mask(self, state: RoutingState) -> np.ndarray:
        if state.done:
            return np.zeros_like(state.visited_mask, dtype=bool)
        return ~state.visited_mask

    def step(self, state: RoutingState, action: int) -> tuple[RoutingState, float, bool, dict]:
        if self.instance is None:
            raise ValueError("RoutingEnv.step called before reset")
        if state.done:
            raise ValueError("Cannot step a completed episode")
        n = len(self.instance.landmarks)
        if not 0 <= action < n:
            raise ValueError(f"Action {action} out of range for {n} landmarks")
        if state.visited_mask[action]:
            raise ValueError(f"Action {action} has already been visited")

        reward = -float(self.instance.distance_matrix[state.current_idx, action])
        visited = state.visited_mask.copy()
        visited[action] = True
        route = [*state.route, action]
        done = bool(visited.all())
        next_state = RoutingState(
            visited_mask=visited,
            current_idx=action,
            route=route,
            step_idx=state.step_idx + 1,
            done=done,
        )
        return next_state, reward, done, {"route_length": self.route_length(route)}

    def route_length(self, route: list[int]) -> float:
        if self.instance is None:
            raise ValueError("RoutingEnv.route_length requires an instance")
        return route_length(route, self.instance.distance_matrix)

