from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass
from typing import Iterable

import numpy as np
from scipy.special import ndtri


MIN_NUISANCE_OBSERVATIONS = 16


def normalize_profile(profile: Iterable[float]) -> np.ndarray:
    values = np.asarray(list(profile), dtype=float)
    if values.shape != (3,):
        raise ValueError("semantic profile must contain three values")
    if not np.isfinite(values).all() or np.any(values < 0.0):
        raise ValueError("semantic profile must be finite and nonnegative")
    total = float(values.sum())
    if total <= 0.0:
        raise ValueError("semantic profile must have positive mass")
    return values / total


def compile_kernel_weights(
    profile: Iterable[float], *, rho_k: float, universal_floor: float
) -> np.ndarray:
    if not 0.0 <= rho_k < 1.0:
        raise ValueError("rho_k must lie in [0, 1)")
    if not 0.0 < universal_floor < 1.0:
        raise ValueError("universal_floor must lie in (0, 1)")
    profile_array = normalize_profile(profile)
    mixed = (1.0 - rho_k) * np.full(3, 1.0 / 3.0) + rho_k * profile_array
    weights = (1.0 - universal_floor) * mixed
    weights[2] += universal_floor
    return weights


@dataclass
class NativeFeatureMap:
    n_rff: int
    shape_quantiles: tuple[float, ...]
    rho_k: float
    universal_floor: float
    seed: int
    polynomial_degrees: tuple[int, ...] = ()
    harmonic_frequencies: tuple[float, ...] = ()

    def fit(self, z: np.ndarray, profile: Iterable[float]) -> "NativeFeatureMap":
        train = np.asarray(z, dtype=float).reshape(-1)
        if train.size < MIN_NUISANCE_OBSERVATIONS:
            raise ValueError(
                f"At least {MIN_NUISANCE_OBSERVATIONS} nuisance observations "
                "are required"
            )
        if not np.isfinite(train).all():
            raise ValueError("z contains non-finite values")
        if self.n_rff < 1:
            raise ValueError("n_rff must be positive")

        self.profile_ = normalize_profile(profile)
        self.weights_ = compile_kernel_weights(
            self.profile_, rho_k=self.rho_k, universal_floor=self.universal_floor
        )
        self.z_mean_ = float(train.mean())
        self.z_scale_ = float(train.std(ddof=0))
        if self.z_scale_ < 1e-8:
            self.z_scale_ = 1.0
        standardized = (train - self.z_mean_) / self.z_scale_
        self.sorted_z_ = np.sort(standardized)
        self.knots_ = np.quantile(standardized, self.shape_quantiles)

        sample = standardized[: min(512, standardized.size)]
        differences = np.abs(sample[:, None] - sample[None, :])
        upper = differences[np.triu_indices(sample.size, k=1)]
        positive = upper[upper > 1e-8]
        self.rff_bandwidth_ = float(np.median(positive)) if positive.size else 1.0
        self.rff_bandwidth_ = max(self.rff_bandwidth_, 0.1)
        rng = np.random.default_rng(self.seed)
        self.omega_ = rng.normal(
            loc=0.0, scale=1.0 / self.rff_bandwidth_, size=self.n_rff
        )
        self.phase_ = rng.uniform(0.0, 2.0 * np.pi, size=self.n_rff)

        raw = self._raw_features(train)
        self.feature_mean_ = raw.mean(axis=0)
        self.feature_scale_ = raw.std(axis=0, ddof=0)
        self.feature_scale_[self.feature_scale_ < 1e-8] = 1.0
        return self

    @property
    def group_sizes(self) -> tuple[int, int, int]:
        explicit_size = len(self.polynomial_degrees) + 2 * len(
            self.harmonic_frequencies
        )
        return 2, len(self.shape_quantiles) + 1 + explicit_size, self.n_rff

    def _rank_gaussian(self, standardized: np.ndarray) -> np.ndarray:
        positions = np.searchsorted(self.sorted_z_, standardized, side="right")
        probabilities = (positions + 0.5) / (self.sorted_z_.size + 1.0)
        probabilities = np.clip(probabilities, 1e-4, 1.0 - 1e-4)
        return ndtri(probabilities)

    def _raw_features(self, z: np.ndarray) -> np.ndarray:
        values = np.asarray(z, dtype=float).reshape(-1)
        standardized = (values - self.z_mean_) / self.z_scale_
        linear = np.column_stack(
            [standardized, self._rank_gaussian(standardized)]
        )
        shape_columns = [np.tanh(standardized)]
        shape_columns.extend(
            np.maximum(standardized - knot, 0.0) for knot in self.knots_
        )
        clipped = np.clip(standardized, -4.0, 4.0)
        shape_columns.extend(
            clipped**degree for degree in self.polynomial_degrees
        )
        for frequency in self.harmonic_frequencies:
            shape_columns.extend(
                [np.sin(frequency * clipped), np.cos(frequency * clipped)]
            )
        shape = np.column_stack(shape_columns)
        generic = np.sqrt(2.0 / self.n_rff) * np.cos(
            standardized[:, None] * self.omega_[None, :] + self.phase_[None, :]
        )
        return np.column_stack([linear, shape, generic])

    def transform(self, z: np.ndarray) -> np.ndarray:
        if not hasattr(self, "feature_mean_"):
            raise RuntimeError("NativeFeatureMap must be fitted before transform")
        raw = self._raw_features(z)
        standardized = (raw - self.feature_mean_) / self.feature_scale_
        n_linear, n_shape, n_generic = self.group_sizes
        scales = np.concatenate(
            [
                np.full(n_linear, np.sqrt(self.weights_[0] / n_linear)),
                np.full(n_shape, np.sqrt(self.weights_[1] / n_shape)),
                np.full(n_generic, np.sqrt(self.weights_[2] / n_generic)),
            ]
        )
        return standardized * scales[None, :]

    def fit_transform(self, z: np.ndarray, profile: Iterable[float]) -> np.ndarray:
        return self.fit(z, profile).transform(z)

    def metadata(self) -> dict[str, object]:
        return {
            "profile": self.profile_.tolist(),
            "weights": self.weights_.tolist(),
            "z_mean": self.z_mean_,
            "z_scale": self.z_scale_,
            "knots": self.knots_.tolist(),
            "rff_bandwidth": self.rff_bandwidth_,
            "omega": self.omega_.tolist(),
            "phase": self.phase_.tolist(),
            "polynomial_degrees": list(self.polynomial_degrees),
            "harmonic_frequencies": list(self.harmonic_frequencies),
            "feature_mean": self.feature_mean_.tolist(),
            "feature_scale": self.feature_scale_.tolist(),
            "group_sizes": list(self.group_sizes),
        }

    def digest(self) -> str:
        payload = json.dumps(
            self.metadata(), sort_keys=True, separators=(",", ":"), allow_nan=False
        ).encode("utf-8")
        return hashlib.sha256(payload).hexdigest()
