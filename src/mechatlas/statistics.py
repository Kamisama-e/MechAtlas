from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy.stats import norm


@dataclass(frozen=True)
class ScoreTest:
    mean: float
    long_run_variance: float
    z_score: float
    p_one_sided: float
    p_two_sided: float
    degenerate: bool


def default_hac_bandwidth(n: int, max_lag: int) -> int:
    if n < 4:
        return 0
    raw = int(np.ceil(1.5 * n ** (1.0 / 3.0)))
    upper = max(1, n // 10)
    return int(np.clip(raw, min(max_lag + 1, upper), upper))


def bartlett_long_run_variance(scores: np.ndarray, bandwidth: int) -> float:
    values = np.asarray(scores, dtype=float).reshape(-1)
    if values.size < 2:
        raise ValueError("At least two scores are required")
    if bandwidth < 0:
        raise ValueError("bandwidth must be nonnegative")
    centered = values - values.mean()
    n = centered.size
    variance = float(np.dot(centered, centered) / n)
    for lag in range(1, min(bandwidth, n - 1) + 1):
        covariance = float(np.dot(centered[lag:], centered[:-lag]) / n)
        weight = 1.0 - lag / (bandwidth + 1.0)
        variance += 2.0 * weight * covariance
    return max(variance, 0.0)


def hac_score_test(
    scores: np.ndarray,
    *,
    bandwidth: int,
    variance_floor: float = 1e-12,
) -> ScoreTest:
    values = np.asarray(scores, dtype=float).reshape(-1)
    if values.size < 8:
        raise ValueError("At least eight confirmation scores are required")
    if not np.isfinite(values).all():
        raise ValueError("scores contain non-finite values")
    mean = float(values.mean())
    lrv = bartlett_long_run_variance(values, bandwidth)
    degenerate = lrv <= variance_floor
    if degenerate:
        z_score = 0.0
        p_one_sided = 1.0
        p_two_sided = 1.0
    else:
        z_score = float(np.sqrt(values.size) * mean / np.sqrt(lrv))
        p_one_sided = float(norm.sf(z_score))
        p_two_sided = float(min(1.0, 2.0 * norm.sf(abs(z_score))))
    return ScoreTest(
        mean=mean,
        long_run_variance=lrv,
        z_score=z_score,
        p_one_sided=p_one_sided,
        p_two_sided=p_two_sided,
        degenerate=degenerate,
    )


def benjamini_yekutieli(
    p_values: np.ndarray, q: float
) -> tuple[np.ndarray, float, int]:
    values = np.asarray(p_values, dtype=float).reshape(-1)
    if values.size == 0:
        return np.zeros(0, dtype=bool), 0.0, 0
    if not np.isfinite(values).all() or np.any((values < 0.0) | (values > 1.0)):
        raise ValueError("p-values must be finite and lie in [0, 1]")
    if not 0.0 < q < 1.0:
        raise ValueError("q must lie in (0, 1)")

    m = values.size
    harmonic = float(np.sum(1.0 / np.arange(1, m + 1)))
    order = np.argsort(values, kind="mergesort")
    sorted_values = values[order]
    thresholds = q * np.arange(1, m + 1) / (m * harmonic)
    passing = np.flatnonzero(sorted_values <= thresholds)
    rejected = np.zeros(m, dtype=bool)
    if passing.size == 0:
        return rejected, 0.0, 0
    k = int(passing[-1] + 1)
    cutoff = float(sorted_values[k - 1])
    rejected[values <= cutoff] = True
    return rejected, cutoff, k


def benjamini_hochberg(
    p_values: np.ndarray, q: float
) -> tuple[np.ndarray, float, int]:
    values = np.asarray(p_values, dtype=float).reshape(-1)
    if values.size == 0:
        return np.zeros(0, dtype=bool), 0.0, 0
    if not np.isfinite(values).all() or np.any((values < 0.0) | (values > 1.0)):
        raise ValueError("p-values must be finite and lie in [0, 1]")
    if not 0.0 < q < 1.0:
        raise ValueError("q must lie in (0, 1)")
    m = values.size
    order = np.argsort(values, kind="mergesort")
    sorted_values = values[order]
    thresholds = q * np.arange(1, m + 1) / m
    passing = np.flatnonzero(sorted_values <= thresholds)
    rejected = np.zeros(m, dtype=bool)
    if passing.size == 0:
        return rejected, 0.0, 0
    k = int(passing[-1] + 1)
    cutoff = float(sorted_values[k - 1])
    rejected[values <= cutoff] = True
    return rejected, cutoff, k
