"""Low-level numerical configuration shared by MechAtlas views."""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True)
class BaseConfig:
    max_lag: int = 2
    nuisance_fraction: float = 0.34
    evidence_fraction: float = 0.26
    guard: int = 10
    min_block_size: int = 24
    n_rff: int = 24
    shape_quantiles: tuple[float, ...] = (0.10, 0.25, 0.50, 0.75, 0.90)
    polynomial_degrees: tuple[int, ...] = ()
    harmonic_frequencies: tuple[float, ...] = ()
    rho_k: float = 0.82
    universal_floor: float = 0.06
    nuisance_alpha: float = 3.0
    evidence_alpha: float = 6.0
    evidence_clip: float = 5.0
    center_confirmation: bool = False
    hac_bandwidth: int | None = None
    q: float = 0.10
    rff_seed: int = 9173
    exclude_self: bool = True

    @classmethod
    def from_dict(cls, values: Mapping[str, object]) -> "BaseConfig":
        payload = dict(values)
        if "shape_quantiles" in payload:
            payload["shape_quantiles"] = tuple(
                float(value) for value in payload["shape_quantiles"]
            )
        if "polynomial_degrees" in payload:
            payload["polynomial_degrees"] = tuple(
                int(value) for value in payload["polynomial_degrees"]
            )
        if "harmonic_frequencies" in payload:
            payload["harmonic_frequencies"] = tuple(
                float(value) for value in payload["harmonic_frequencies"]
            )
        return cls(**payload)

    def validate(self) -> None:
        if self.max_lag < 1:
            raise ValueError("max_lag must be positive")
        if self.n_rff < 1:
            raise ValueError("n_rff must be positive")
        if not 0.0 < self.nuisance_fraction < 1.0:
            raise ValueError("nuisance_fraction must lie in (0, 1)")
        if not 0.0 < self.evidence_fraction < 1.0:
            raise ValueError("evidence_fraction must lie in (0, 1)")
        if self.nuisance_fraction + self.evidence_fraction >= 1.0:
            raise ValueError("nuisance and evidence fractions must sum below one")
        if self.guard < 0 or self.min_block_size < 8:
            raise ValueError("guard/min_block_size are invalid")
        if not self.shape_quantiles or any(
            not 0.0 < value < 1.0 for value in self.shape_quantiles
        ):
            raise ValueError("shape_quantiles must lie in (0, 1)")
        if tuple(sorted(self.shape_quantiles)) != self.shape_quantiles:
            raise ValueError("shape_quantiles must be sorted")
        if any(degree < 2 or degree > 5 for degree in self.polynomial_degrees):
            raise ValueError("polynomial_degrees must lie between 2 and 5")
        if tuple(sorted(set(self.polynomial_degrees))) != self.polynomial_degrees:
            raise ValueError("polynomial_degrees must be sorted and unique")
        if any(
            not np.isfinite(frequency) or frequency <= 0.0
            for frequency in self.harmonic_frequencies
        ):
            raise ValueError("harmonic_frequencies must be finite and positive")
        if tuple(sorted(set(self.harmonic_frequencies))) != self.harmonic_frequencies:
            raise ValueError("harmonic_frequencies must be sorted and unique")
        if not 0.0 <= self.rho_k < 1.0:
            raise ValueError("rho_k must lie in [0, 1)")
        if not 0.0 < self.universal_floor < 1.0:
            raise ValueError("universal_floor must lie in (0, 1)")
        if self.nuisance_alpha < 0.0 or self.evidence_alpha < 0.0:
            raise ValueError("ridge penalties must be nonnegative")
        if self.evidence_clip <= 0.0:
            raise ValueError("evidence_clip must be positive")
        if self.hac_bandwidth is not None and self.hac_bandwidth < 0:
            raise ValueError("hac_bandwidth must be nonnegative or null")
        if not 0.0 < self.q < 1.0:
            raise ValueError("q must lie in (0, 1)")


def fit_scaler(values: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Fit a numerically safe column-wise standardizer."""

    array = np.asarray(values, dtype=float)
    mean = array.mean(axis=0)
    scale = np.asarray(array.std(axis=0, ddof=0))
    scale[scale < 1e-8] = 1.0
    return mean, scale


__all__ = ["BaseConfig"]
