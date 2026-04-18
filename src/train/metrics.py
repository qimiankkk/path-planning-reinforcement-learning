from __future__ import annotations

import numpy as np


def summarize_lengths(lengths: list[float]) -> dict[str, float]:
    values = np.asarray(lengths, dtype=float)
    if values.size == 0:
        raise ValueError("No lengths to summarize")
    return {
        "mean": float(values.mean()),
        "median": float(np.median(values)),
        "min": float(values.min()),
        "max": float(values.max()),
    }

