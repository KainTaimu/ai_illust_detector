from collections.abc import Callable
from enum import Enum, auto

import numpy as np


def __calc_weighted_avg(arr: list[float], weights: list[float] | None = None) -> float:
    p = np.clip(np.asarray(arr, dtype=np.float64), 1e-6, 1.0 - 1e-6)
    w = (
        np.ones_like(p) / len(p)
        if weights is None
        else np.asarray(weights, dtype=np.float64)
    )
    w = w / np.sum(w)
    return float(np.sum(w * p))


def __calc_geometric_mean(arr: list[float]) -> float:
    p = np.clip(np.asarray(arr, dtype=np.float64), 1e-6, 1.0 - 1e-6)
    w = np.ones_like(p) / len(p)
    w = w / np.sum(w)
    return float(np.prod(p**w))


def __calc_log_odds(arr: list[float], temp: float = 1.0) -> float:
    p = np.clip(np.asarray(arr, dtype=np.float64), 1e-6, 1.0 - 1e-6)
    w = np.ones_like(p) / len(p)
    w = w / np.sum(w)
    logits = np.log(p / (1.0 - p)) / temp
    pooled = np.sum(w * logits)
    return float(1.0 / (1.0 + np.exp(-pooled)))


AGGREGATION_METHOD = {
    "average": __calc_weighted_avg,
    "geomean": __calc_geometric_mean,
    "logodds": __calc_log_odds,
}


def parse_aggr_method(s: str) -> Callable[list[float], float]:
    s = s.lower()
    if s not in AGGREGATION_METHOD:
        raise ValueError(
            f'unknown aggregation method "{s}". must be one of [{','.join(AGGREGATION_METHOD.keys())}]'
        )
    return AGGREGATION_METHOD[s]
