"""Finite design hypotheses and cost-aware, observation-blind experiment design."""

from collections import Counter
from collections.abc import Hashable, Mapping
from math import isfinite, log2


def feasible(losses: Mapping[float, float], tolerance: float) -> tuple[float, ...]:
    """Absolute acceptance set. A miss must not silently become an exact solution."""
    if not isfinite(tolerance) or tolerance < 0:
        raise ValueError("invalid observation tolerance")
    if not all(isfinite(v) and v >= 0 for v in losses.values()):
        raise ValueError("invalid loss")
    return tuple(sorted(k for k, v in losses.items() if v <= tolerance))


def gain(support: tuple[float, ...], predictions: Mapping[float, Hashable]) -> float:
    """Expected entropy reduction in bits for noise-free discrete observations."""
    if not support or len(support) != len(set(support)):
        raise ValueError("need distinct feasible hypotheses")
    counts = Counter(predictions[h] for h in support)
    n = len(support)
    return sum(c / n * log2(n / c) for c in counts.values())


def choose(support, pages, costs=None):
    """Return no page if all predictions agree. Never inspect target observations."""
    scores = {}
    for page, predictions in pages.items():
        cost = costs[page] if costs is not None else 1
        if not isfinite(cost) or cost <= 0:
            raise ValueError("invalid page cost")
        scores[page] = gain(support, predictions) / cost
    if not scores or max(scores.values()) == 0:
        return None
    return min(scores, key=lambda page: (-scores[page], page))
