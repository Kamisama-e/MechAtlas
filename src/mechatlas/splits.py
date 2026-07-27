from __future__ import annotations

from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True)
class TemporalSplit:
    nuisance: np.ndarray
    evidence: np.ndarray
    confirmation: np.ndarray
    guard_one: np.ndarray
    guard_two: np.ndarray

    def as_dict(self) -> dict[str, list[int]]:
        return {
            "nuisance": self.nuisance.tolist(),
            "evidence": self.evidence.tolist(),
            "confirmation": self.confirmation.tolist(),
            "guard_one": self.guard_one.tolist(),
            "guard_two": self.guard_two.tolist(),
        }


def chronological_three_block_split(
    n_rows: int,
    *,
    nuisance_fraction: float,
    evidence_fraction: float,
    guard: int,
    min_block_size: int = 24,
) -> TemporalSplit:
    if n_rows <= 0:
        raise ValueError("n_rows must be positive")
    if guard < 0:
        raise ValueError("guard must be nonnegative")
    if not 0.0 < nuisance_fraction < 1.0:
        raise ValueError("nuisance_fraction must lie in (0, 1)")
    if not 0.0 < evidence_fraction < 1.0:
        raise ValueError("evidence_fraction must lie in (0, 1)")
    if nuisance_fraction + evidence_fraction >= 1.0:
        raise ValueError("nuisance and evidence fractions must sum to less than 1")

    usable = n_rows - 2 * guard
    if usable < 3 * min_block_size:
        raise ValueError(
            f"Not enough rows for three blocks: usable={usable}, "
            f"minimum={3 * min_block_size}"
        )

    n_nuisance = max(min_block_size, int(np.floor(usable * nuisance_fraction)))
    n_evidence = max(min_block_size, int(np.floor(usable * evidence_fraction)))
    n_confirmation = usable - n_nuisance - n_evidence
    if n_confirmation < min_block_size:
        deficit = min_block_size - n_confirmation
        take_n = min(deficit, n_nuisance - min_block_size)
        n_nuisance -= take_n
        deficit -= take_n
        take_w = min(deficit, n_evidence - min_block_size)
        n_evidence -= take_w
        n_confirmation = usable - n_nuisance - n_evidence
    if min(n_nuisance, n_evidence, n_confirmation) < min_block_size:
        raise ValueError("Unable to satisfy minimum block size")

    nuisance = np.arange(0, n_nuisance, dtype=int)
    guard_one = np.arange(n_nuisance, n_nuisance + guard, dtype=int)
    evidence_start = n_nuisance + guard
    evidence = np.arange(evidence_start, evidence_start + n_evidence, dtype=int)
    guard_two_start = evidence_start + n_evidence
    guard_two = np.arange(guard_two_start, guard_two_start + guard, dtype=int)
    confirmation_start = guard_two_start + guard
    confirmation = np.arange(confirmation_start, n_rows, dtype=int)

    return TemporalSplit(
        nuisance=nuisance,
        evidence=evidence,
        confirmation=confirmation,
        guard_one=guard_one,
        guard_two=guard_two,
    )


def lagged_history(data: np.ndarray, max_lag: int) -> tuple[np.ndarray, np.ndarray]:
    values = np.asarray(data, dtype=float)
    if values.ndim != 2:
        raise ValueError("data must have shape (time, variables)")
    if not np.isfinite(values).all():
        raise ValueError("data contains non-finite values")
    if max_lag < 1 or max_lag >= values.shape[0]:
        raise ValueError("max_lag must be in [1, time-1]")

    n_rows = values.shape[0] - max_lag
    n_variables = values.shape[1]
    history = np.empty((n_rows, n_variables, max_lag), dtype=float)
    for lag in range(1, max_lag + 1):
        history[:, :, lag - 1] = values[max_lag - lag : values.shape[0] - lag, :]
    current = values[max_lag:, :]
    return current, history


def candidate_design(
    current: np.ndarray,
    history: np.ndarray,
    *,
    source: int,
    target: int,
    lag: int,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    if lag < 1 or lag > history.shape[2]:
        raise ValueError("lag outside history tensor")
    n_variables = history.shape[1]
    if source < 0 or source >= n_variables or target < 0 or target >= n_variables:
        raise ValueError("source or target outside variable range")

    y = current[:, target].astype(float, copy=False)
    z = history[:, source, lag - 1].astype(float, copy=False)
    flat = history.reshape(history.shape[0], -1)
    candidate_column = source * history.shape[2] + (lag - 1)
    keep = np.ones(flat.shape[1], dtype=bool)
    keep[candidate_column] = False
    conditioning = flat[:, keep]
    return y, z, conditioning

