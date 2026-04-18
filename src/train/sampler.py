from __future__ import annotations

import random


def sample_n(n_min: int, n_max: int, rng: random.Random | None = None) -> int:
    if n_min > n_max:
        raise ValueError("n_min must be <= n_max")
    return (rng or random).randint(n_min, n_max)

