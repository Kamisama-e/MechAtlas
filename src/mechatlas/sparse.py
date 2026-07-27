from __future__ import annotations

import hashlib
import json
from dataclasses import asdict, dataclass, replace
from typing import Callable, Mapping, Sequence

import numpy as np
from scipy import signal
from sklearn.linear_model import Ridge

from .base import BaseConfig, fit_scaler
from .features import (
    MIN_NUISANCE_OBSERVATIONS,
    NativeFeatureMap,
    normalize_profile,
)
from .splits import (
    TemporalSplit,
    candidate_design,
    chronological_three_block_split,
    lagged_history,
)
from .statistics import (
    benjamini_hochberg,
    benjamini_yekutieli,
    default_hac_bandwidth,
    hac_score_test,
)
from .types import Edge, EdgeTestResult, GraphDiscoveryResult, edge_key


@dataclass(frozen=True)
class SparseConfig:
    base: BaseConfig
    group_alpha: float = 0.02
    source_group_alpha: float = 0.0
    within_group_l1_alpha: float = 0.0
    max_iter: int = 400
    tolerance: float = 1e-6
    post_ridge_alpha: float | None = None
    unpenalized_self_nuisance: bool = False
    time_nuisance_mode: str = "none"
    time_nuisance_max_period: int = 64
    time_nuisance_harmonics: int = 2
    time_nuisance_min_concentration: float = 0.20
    time_nuisance_ridge_alpha: float = 3.0
    adaptive_group_weights: bool = False
    adaptive_weight_ridge_alpha: float = 3.0
    adaptive_weight_power: float = 0.5
    adaptive_weight_floor: float = 0.5
    adaptive_weight_cap: float = 2.0

    def validate(self) -> None:
        self.base.validate()
        if self.group_alpha < 0.0:
            raise ValueError("group_alpha must be nonnegative")
        if self.source_group_alpha < 0.0:
            raise ValueError("source_group_alpha must be nonnegative")
        if self.within_group_l1_alpha < 0.0:
            raise ValueError("within_group_l1_alpha must be nonnegative")
        if self.max_iter < 10:
            raise ValueError("max_iter must be at least 10")
        if self.tolerance <= 0.0:
            raise ValueError("tolerance must be positive")
        if self.post_ridge_alpha is not None and self.post_ridge_alpha < 0.0:
            raise ValueError("post_ridge_alpha must be nonnegative or null")
        if self.unpenalized_self_nuisance and not self.base.exclude_self:
            raise ValueError(
                "unpenalized_self_nuisance requires exclude_self=True"
            )
        if self.time_nuisance_mode not in {"none", "adaptive_fourier"}:
            raise ValueError("time_nuisance_mode must be none or adaptive_fourier")
        if self.time_nuisance_max_period < 8:
            raise ValueError("time_nuisance_max_period must be at least 8")
        if self.time_nuisance_harmonics < 1:
            raise ValueError("time_nuisance_harmonics must be positive")
        if not 0.0 <= self.time_nuisance_min_concentration <= 1.0:
            raise ValueError("time_nuisance_min_concentration must lie in [0, 1]")
        if self.time_nuisance_ridge_alpha < 0.0:
            raise ValueError("time_nuisance_ridge_alpha must be nonnegative")
        if self.adaptive_weight_ridge_alpha < 0.0:
            raise ValueError("adaptive_weight_ridge_alpha must be nonnegative")
        if self.adaptive_weight_power <= 0.0:
            raise ValueError("adaptive_weight_power must be positive")
        if self.adaptive_weight_floor <= 0.0:
            raise ValueError("adaptive_weight_floor must be positive")
        if self.adaptive_weight_cap < self.adaptive_weight_floor:
            raise ValueError("adaptive_weight_cap must be at least adaptive_weight_floor")
        if (
            self.time_nuisance_mode != "none"
            and self.unpenalized_self_nuisance
        ):
            raise ValueError(
                "time nuisance and unpenalized self nuisance cannot be combined"
            )


@dataclass(frozen=True)
class GroupScoreConfig:
    sparse: SparseConfig
    selection_threshold: float = 1e-7

    def validate(self) -> None:
        self.sparse.validate()
        if self.selection_threshold < 0.0:
            raise ValueError("selection_threshold must be nonnegative")


@dataclass(frozen=True)
class StabilityConfig:
    sparse: SparseConfig
    min_stable_blocks: int = 2
    selection_threshold: float = 1e-7
    min_normalized_norm: float = 0.0

    def validate(self) -> None:
        self.sparse.validate()
        if not 1 <= self.min_stable_blocks <= 3:
            raise ValueError("min_stable_blocks must be between 1 and 3")
        if self.selection_threshold < 0.0:
            raise ValueError("selection_threshold must be nonnegative")
        if not 0.0 <= self.min_normalized_norm <= 1.0:
            raise ValueError("min_normalized_norm must lie in [0, 1]")


def _group_slices(group_sizes: Sequence[int]) -> tuple[slice, ...]:
    result: list[slice] = []
    start = 0
    for size in group_sizes:
        result.append(slice(start, start + int(size)))
        start += int(size)
    return tuple(result)


def _lipschitz(design: np.ndarray, iterations: int = 30) -> float:
    vector = np.full(design.shape[1], 1.0 / np.sqrt(design.shape[1]))
    for _ in range(iterations):
        update = design.T @ (design @ vector) / design.shape[0]
        norm = float(np.linalg.norm(update))
        if norm <= 1e-12:
            return 1.0
        vector = update / norm
    return max(float(vector @ (design.T @ (design @ vector)) / design.shape[0]), 1e-8)


def fit_group_lasso(
    design: np.ndarray,
    outcome: np.ndarray,
    group_sizes: Sequence[int],
    *,
    alpha: float,
    source_group_sizes: Sequence[int] | None = None,
    group_penalty_weights: Sequence[float] | None = None,
    source_group_penalty_weights: Sequence[float] | None = None,
    source_group_alpha: float = 0.0,
    within_group_l1_alpha: float = 0.0,
    max_iter: int,
    tolerance: float,
) -> tuple[np.ndarray, dict[str, float]]:
    x = np.asarray(design, dtype=float)
    y = np.asarray(outcome, dtype=float).reshape(-1)
    if x.ndim != 2 or x.shape[0] != y.size:
        raise ValueError("Invalid group-lasso design/outcome shape")
    if sum(group_sizes) != x.shape[1]:
        raise ValueError("group_sizes do not cover the design")
    if alpha < 0.0 or source_group_alpha < 0.0 or within_group_l1_alpha < 0.0:
        raise ValueError("Sparse-group penalties must be nonnegative")
    slices = _group_slices(group_sizes)
    source_slices = (
        _group_slices(source_group_sizes)
        if source_group_sizes is not None
        else tuple()
    )
    if source_group_alpha > 0.0 and not source_slices:
        raise ValueError("source_group_sizes are required for a source penalty")
    if source_slices and sum(source_group_sizes or ()) != x.shape[1]:
        raise ValueError("source_group_sizes do not cover the design")
    group_weights = np.ones(len(slices), dtype=float)
    if group_penalty_weights is not None:
        group_weights = np.asarray(group_penalty_weights, dtype=float)
        if group_weights.shape != (len(slices),):
            raise ValueError("group_penalty_weights do not match groups")
    source_weights = np.ones(len(source_slices), dtype=float)
    if source_group_penalty_weights is not None:
        source_weights = np.asarray(source_group_penalty_weights, dtype=float)
        if source_weights.shape != (len(source_slices),):
            raise ValueError("source_group_penalty_weights do not match source groups")
    if not np.isfinite(group_weights).all() or np.any(group_weights <= 0.0):
        raise ValueError("group_penalty_weights must be finite and positive")
    if not np.isfinite(source_weights).all() or np.any(source_weights <= 0.0):
        raise ValueError("source_group_penalty_weights must be finite and positive")
    step = 1.0 / _lipschitz(x)
    coefficients = np.zeros(x.shape[1], dtype=float)
    momentum = coefficients.copy()
    acceleration = 1.0
    converged = False
    iterations_used = max_iter
    for iteration in range(1, max_iter + 1):
        gradient = x.T @ (x @ momentum - y) / y.size
        proposal = momentum - step * gradient
        sparse_proposal = np.sign(proposal) * np.maximum(
            np.abs(proposal) - step * within_group_l1_alpha,
            0.0,
        )
        updated = sparse_proposal.copy()
        for group_slice, group_weight in zip(slices, group_weights):
            group = sparse_proposal[group_slice]
            norm = float(np.linalg.norm(group))
            shrinkage = max(
                0.0,
                1.0 - step * alpha * group_weight / max(norm, 1e-15),
            )
            updated[group_slice] = shrinkage * group
        for source_slice, source_weight in zip(source_slices, source_weights):
            source_group = updated[source_slice]
            norm = float(np.linalg.norm(source_group))
            shrinkage = max(
                0.0,
                1.0
                - step * source_group_alpha * source_weight / max(norm, 1e-15),
            )
            updated[source_slice] = shrinkage * source_group
        delta = float(np.linalg.norm(updated - coefficients))
        scale = max(1.0, float(np.linalg.norm(coefficients)))
        if delta <= tolerance * scale:
            coefficients = updated
            converged = True
            iterations_used = iteration
            break
        next_acceleration = 0.5 * (1.0 + np.sqrt(1.0 + 4.0 * acceleration**2))
        momentum = updated + (
            (acceleration - 1.0) / next_acceleration
        ) * (updated - coefficients)
        coefficients = updated
        acceleration = next_acceleration

    residual = y - x @ coefficients
    objective = 0.5 * float(np.mean(residual**2)) + alpha * sum(
        float(weight) * float(np.linalg.norm(coefficients[group_slice]))
        for group_slice, weight in zip(slices, group_weights)
    ) + source_group_alpha * sum(
        float(weight) * float(np.linalg.norm(coefficients[source_slice]))
        for source_slice, weight in zip(source_slices, source_weights)
    ) + within_group_l1_alpha * float(np.sum(np.abs(coefficients)))
    return coefficients, {
        "group_objective": objective,
        "group_penalty_alpha": float(alpha),
        "source_group_penalty_alpha": float(source_group_alpha),
        "active_source_groups": float(
            sum(
                np.linalg.norm(coefficients[source_slice]) > 1e-10
                for source_slice in source_slices
            )
        ),
        "within_group_l1_alpha": float(within_group_l1_alpha),
        "active_coefficients": float(np.count_nonzero(np.abs(coefficients) > 1e-10)),
        "group_iterations": float(iterations_used),
        "group_converged": float(converged),
        "group_lipschitz": 1.0 / step,
        "group_penalty_weight_min": float(group_weights.min(initial=1.0)),
        "group_penalty_weight_max": float(group_weights.max(initial=1.0)),
        "source_penalty_weight_min": float(source_weights.min(initial=1.0)),
        "source_penalty_weight_max": float(source_weights.max(initial=1.0)),
    }


def adaptive_inverse_norm_weights(
    coefficients: np.ndarray,
    group_sizes: Sequence[int],
    *,
    power: float,
    floor: float,
    cap: float,
) -> np.ndarray:
    slices = _group_slices(group_sizes)
    norms = np.asarray(
        [float(np.linalg.norm(coefficients[group_slice])) for group_slice in slices],
        dtype=float,
    )
    positive = norms[norms > 1e-10]
    reference = float(np.median(positive)) if positive.size else 1.0
    weights = (reference / np.maximum(norms, 1e-10)) ** power
    return np.clip(weights, floor, cap)


def stable_group_scores(
    group_norms: np.ndarray,
    *,
    selection_threshold: float,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Aggregate block support, using normalized norms only as a tie-breaker."""
    norms = np.asarray(group_norms, dtype=float)
    if norms.ndim != 2 or norms.shape[0] < 2:
        raise ValueError(
            "group_norms must have shape (at least 2 blocks, n_groups)"
        )
    if norms.shape[1] == 0:
        return (
            np.empty(0, dtype=int),
            np.empty(0, dtype=float),
            np.empty(0, dtype=float),
        )
    support_count = np.sum(norms > selection_threshold, axis=0).astype(int)
    block_scale = np.max(norms, axis=1, keepdims=True)
    normalized = np.divide(
        norms,
        block_scale,
        out=np.zeros_like(norms),
        where=block_scale > 1e-15,
    )
    mean_normalized_norm = np.mean(normalized, axis=0)
    scores = support_count.astype(float) + (1.0 - 1e-9) * mean_normalized_norm
    return support_count, mean_normalized_norm, scores


def stability_safe_config(
    config: SparseConfig,
    *,
    n_rows: int,
) -> tuple[SparseConfig, TemporalSplit, bool]:
    """Reserve two fit-capable blocks without consuming confirmation truth."""
    base = config.base
    split = chronological_three_block_split(
        n_rows,
        nuisance_fraction=base.nuisance_fraction,
        evidence_fraction=base.evidence_fraction,
        guard=base.guard,
        min_block_size=base.min_block_size,
    )
    if (
        split.nuisance.size >= MIN_NUISANCE_OBSERVATIONS
        and split.evidence.size >= MIN_NUISANCE_OBSERVATIONS
    ):
        return config, split, False

    usable = n_rows - 2 * base.guard
    minimum_usable = 2 * MIN_NUISANCE_OBSERVATIONS + base.min_block_size
    if usable < minimum_usable:
        raise ValueError(
            "Not enough rows for two fit-capable stability blocks and held-out "
            f"confirmation: usable={usable}, minimum={minimum_usable}"
        )
    fit_fraction = (MIN_NUISANCE_OBSERVATIONS + 0.25) / usable
    adaptive_base = replace(
        base,
        nuisance_fraction=fit_fraction,
        evidence_fraction=fit_fraction,
    )
    adaptive_config = replace(config, base=adaptive_base)
    adaptive_split = chronological_three_block_split(
        n_rows,
        nuisance_fraction=adaptive_base.nuisance_fraction,
        evidence_fraction=adaptive_base.evidence_fraction,
        guard=adaptive_base.guard,
        min_block_size=adaptive_base.min_block_size,
    )
    if (
        adaptive_split.nuisance.size < MIN_NUISANCE_OBSERVATIONS
        or adaptive_split.evidence.size < MIN_NUISANCE_OBSERVATIONS
    ):
        raise RuntimeError("Short-series stability fallback failed its size invariant")
    return adaptive_config, adaptive_split, True


def _digest(*values: object) -> str:
    digest = hashlib.sha256()
    for value in values:
        if isinstance(value, np.ndarray):
            array = np.ascontiguousarray(value)
            digest.update(str(array.shape).encode("ascii"))
            digest.update(array.tobytes())
        else:
            digest.update(
                json.dumps(value, sort_keys=True, default=str).encode("utf-8")
            )
    return digest.hexdigest()


def adaptive_time_nuisance_basis(
    outcome: np.ndarray,
    fit_indices: np.ndarray,
    *,
    max_period: int,
    harmonics: int,
    min_concentration: float,
) -> tuple[np.ndarray, dict[str, float]]:
    """Build a target-specific trend/Fourier nuisance without graph inputs."""
    values = np.asarray(outcome, dtype=float).reshape(-1)
    fit = np.asarray(fit_indices, dtype=int)
    train = signal.detrend(values[fit], type="linear")
    frequencies, power = signal.periodogram(train)
    effective_max_period = min(max_period, max(8, train.size // 4))
    valid = (frequencies >= 1.0 / effective_max_period) & (
        frequencies <= 1.0 / 4.0
    )
    period = 0.0
    concentration = 0.0
    if np.any(valid):
        valid_indices = np.flatnonzero(valid)
        valid_power = np.asarray(power[valid], dtype=float)
        total_power = float(np.sum(valid_power))
        if total_power > 1e-15:
            local_peak = int(np.argmax(valid_power))
            peak_index = int(valid_indices[local_peak])
            concentration = float(valid_power[local_peak] / total_power)
            peak_frequency = float(frequencies[peak_index])
            if concentration >= min_concentration and peak_frequency > 0.0:
                period = float(1.0 / peak_frequency)

    time = np.arange(values.size, dtype=float)
    centered_time = (time - float(np.mean(time[fit]))) / max(
        float(np.std(time[fit], ddof=0)), 1.0
    )
    columns = [centered_time, centered_time**2]
    if period > 0.0:
        for harmonic in range(1, harmonics + 1):
            angle = 2.0 * np.pi * harmonic * time / period
            columns.extend([np.sin(angle), np.cos(angle)])
    design = np.column_stack(columns)
    mean = np.mean(design[fit], axis=0)
    scale = np.std(design[fit], axis=0, ddof=0)
    scale[scale < 1e-8] = 1.0
    standardized = (design - mean) / scale
    return standardized, {
        "time_nuisance_active": float(period > 0.0),
        "time_nuisance_period": period,
        "time_nuisance_concentration": concentration,
        "time_nuisance_features": float(standardized.shape[1]),
    }


class SparseCandidateEstimator:
    def __init__(self, config: SparseConfig):
        config.validate()
        self.config = config

    def _candidate_feature_block(
        self,
        *,
        history: np.ndarray,
        source: int,
        lag: int,
        profile: np.ndarray,
        edge_seed: int,
        nuisance: np.ndarray,
    ) -> tuple[object, np.ndarray]:
        feature_map = NativeFeatureMap(
            n_rff=self.config.base.n_rff,
            shape_quantiles=self.config.base.shape_quantiles,
            rho_k=self.config.base.rho_k,
            universal_floor=self.config.base.universal_floor,
            seed=int(edge_seed),
            polynomial_degrees=self.config.base.polynomial_degrees,
            harmonic_frequencies=self.config.base.harmonic_frequencies,
        ).fit(history[nuisance, source, lag - 1], profile)
        return feature_map, feature_map.transform(history[:, source, lag - 1])

    def _profile_for(
        self,
        profiles: Mapping[Edge | str, Sequence[float]],
        edge: Edge,
    ) -> np.ndarray:
        if edge in profiles:
            return normalize_profile(profiles[edge])
        key = edge_key(edge)
        if key in profiles:
            return normalize_profile(profiles[key])
        return np.full(3, 1.0 / 3.0)

    def _target_fit(
        self,
        *,
        current: np.ndarray,
        history: np.ndarray,
        target: int,
        profiles: Mapping[Edge | str, Sequence[float]],
        nuisance: np.ndarray,
    ) -> dict[str, object]:
        y = current[:, target]
        y_mean = float(y[nuisance].mean())
        y_scale = float(y[nuisance].std(ddof=0))
        if y_scale < 1e-8:
            y_scale = 1.0
        y_scaled = (y - y_mean) / y_scale

        group_edges: list[Edge] = []
        feature_maps: dict[Edge, object] = {}
        features: dict[Edge, np.ndarray] = {}
        n_variables = current.shape[1]
        for source in range(n_variables):
            for lag in range(1, self.config.base.max_lag + 1):
                edge = (source, target, lag)
                profile = self._profile_for(profiles, edge)
                edge_seed = (
                    self.config.base.rff_seed
                    + source * 1_000_003
                    + target * 10_009
                    + lag * 101
                ) % (2**32 - 1)
                feature_map, feature_values = self._candidate_feature_block(
                    history=history,
                    source=source,
                    lag=lag,
                    profile=profile,
                    edge_seed=int(edge_seed),
                    nuisance=nuisance,
                )
                group_edges.append(edge)
                feature_maps[edge] = feature_map
                features[edge] = feature_values

        self_edges = (
            [edge for edge in group_edges if edge[0] == target]
            if self.config.unpenalized_self_nuisance
            else []
        )
        penalized_edges = [edge for edge in group_edges if edge not in self_edges]
        group_sizes = [features[edge].shape[1] for edge in penalized_edges]
        source_group_sizes = [
            sum(
                features[edge].shape[1]
                for edge in penalized_edges
                if edge[0] == source
            )
            for source in dict.fromkeys(edge[0] for edge in penalized_edges)
        ]
        design = np.column_stack([features[edge] for edge in penalized_edges])
        fit_design = design
        fit_outcome = y_scaled
        time_design: np.ndarray | None = None
        time_diagnostics: dict[str, float] = {}
        if self.config.time_nuisance_mode == "adaptive_fourier":
            time_design, time_diagnostics = adaptive_time_nuisance_basis(
                y_scaled,
                nuisance,
                max_period=self.config.time_nuisance_max_period,
                harmonics=self.config.time_nuisance_harmonics,
                min_concentration=self.config.time_nuisance_min_concentration,
            )
            outcome_nuisance = Ridge(
                alpha=self.config.time_nuisance_ridge_alpha
            ).fit(time_design[nuisance], y_scaled[nuisance])
            design_nuisance = Ridge(
                alpha=self.config.time_nuisance_ridge_alpha
            ).fit(time_design[nuisance], design[nuisance])
            fit_outcome = y_scaled - outcome_nuisance.predict(time_design)
            fit_design = design - design_nuisance.predict(time_design)
        self_design: np.ndarray | None = None
        if self_edges:
            self_design = np.column_stack([features[edge] for edge in self_edges])
            outcome_nuisance = Ridge(alpha=self.config.base.nuisance_alpha).fit(
                self_design[nuisance], y_scaled[nuisance]
            )
            design_nuisance = Ridge(alpha=self.config.base.nuisance_alpha).fit(
                self_design[nuisance], design[nuisance]
            )
            fit_outcome = y_scaled - outcome_nuisance.predict(self_design)
            fit_design = design - design_nuisance.predict(self_design)
        group_penalty_weights: np.ndarray | None = None
        source_group_penalty_weights: np.ndarray | None = None
        if self.config.adaptive_group_weights:
            pilot = Ridge(
                alpha=self.config.adaptive_weight_ridge_alpha,
                fit_intercept=False,
            ).fit(fit_design[nuisance], fit_outcome[nuisance])
            pilot_coefficients = np.asarray(pilot.coef_, dtype=float).reshape(-1)
            group_penalty_weights = adaptive_inverse_norm_weights(
                pilot_coefficients,
                group_sizes,
                power=self.config.adaptive_weight_power,
                floor=self.config.adaptive_weight_floor,
                cap=self.config.adaptive_weight_cap,
            )
            source_group_penalty_weights = adaptive_inverse_norm_weights(
                pilot_coefficients,
                source_group_sizes,
                power=self.config.adaptive_weight_power,
                floor=self.config.adaptive_weight_floor,
                cap=self.config.adaptive_weight_cap,
            )
        coefficients, diagnostics = fit_group_lasso(
            fit_design[nuisance],
            fit_outcome[nuisance],
            group_sizes,
            alpha=self.config.group_alpha,
            source_group_sizes=source_group_sizes,
            group_penalty_weights=group_penalty_weights,
            source_group_penalty_weights=source_group_penalty_weights,
            source_group_alpha=self.config.source_group_alpha,
            within_group_l1_alpha=self.config.within_group_l1_alpha,
            max_iter=self.config.max_iter,
            tolerance=self.config.tolerance,
        )
        slices = _group_slices(group_sizes)
        group_coefficients = {
            edge: coefficients[group_slice].copy()
            for edge, group_slice in zip(penalized_edges, slices)
        }
        selected = [
            edge
            for edge in penalized_edges
            if float(np.linalg.norm(group_coefficients[edge])) > 1e-7
        ]

        if self.config.post_ridge_alpha is not None and selected:
            residual_features = {
                edge: fit_design[:, group_slice]
                for edge, group_slice in zip(penalized_edges, slices)
            }
            selected_design = np.column_stack(
                [residual_features[edge] for edge in selected]
            )
            refit = Ridge(
                alpha=self.config.post_ridge_alpha,
                fit_intercept=False,
            ).fit(selected_design[nuisance], fit_outcome[nuisance])
            offset = 0
            group_coefficients = {
                edge: np.zeros_like(group_coefficients[edge])
                for edge in penalized_edges
            }
            refit_coefficients = np.asarray(refit.coef_, dtype=float).reshape(-1)
            for edge in selected:
                size = features[edge].shape[1]
                group_coefficients[edge] = refit_coefficients[offset : offset + size]
                offset += size

        fitted_features = (
            {
                edge: fit_design[:, group_slice]
                for edge, group_slice in zip(penalized_edges, slices)
            }
            if time_design is not None
            else features
        )
        contributions = {
            edge: fitted_features[edge] @ group_coefficients[edge]
            for edge in penalized_edges
        }
        full_prediction = np.sum(np.column_stack(list(contributions.values())), axis=1)
        if time_design is not None:
            time_refit = Ridge(alpha=self.config.time_nuisance_ridge_alpha).fit(
                time_design[nuisance],
                y_scaled[nuisance] - full_prediction[nuisance],
            )
            time_prediction = time_refit.predict(time_design)
            full_prediction = full_prediction + time_prediction
            diagnostics.update(time_diagnostics)
            diagnostics["time_nuisance_train_mse"] = float(
                np.mean(
                    (
                        y_scaled[nuisance]
                        - full_prediction[nuisance]
                    )
                    ** 2
                )
            )
        if self_design is not None:
            self_refit = Ridge(alpha=self.config.base.nuisance_alpha).fit(
                self_design[nuisance],
                y_scaled[nuisance] - full_prediction[nuisance],
            )
            self_prediction = self_refit.predict(self_design)
            full_prediction = full_prediction + self_prediction
            diagnostics["self_nuisance_train_mse"] = float(
                np.mean(
                    (
                        y_scaled[nuisance]
                        - self_prediction[nuisance]
                        - np.sum(
                            np.column_stack(list(contributions.values())), axis=1
                        )[nuisance]
                    )
                    ** 2
                )
            )
            diagnostics["self_nuisance_features"] = float(self_design.shape[1])
        diagnostics["sparse_selected_groups"] = float(len(selected))
        diagnostics["sparse_train_mse"] = float(
            np.mean((y_scaled[nuisance] - full_prediction[nuisance]) ** 2)
        )
        return {
            "y_scaled": y_scaled,
            "feature_maps": feature_maps,
            "features": fitted_features,
            "group_coefficients": group_coefficients,
            "contributions": contributions,
            "full_prediction": full_prediction,
            "diagnostics": diagnostics,
            "digest": _digest(
                asdict(self.config),
                target,
                coefficients,
                {
                    edge_key(edge): group_coefficients[edge]
                    for edge in penalized_edges
                },
            ),
        }

    def discover(
        self,
        data: np.ndarray,
        profiles: Mapping[Edge | str, Sequence[float]] | None = None,
    ) -> GraphDiscoveryResult:
        values = np.asarray(data, dtype=float)
        current, history = lagged_history(values, self.config.base.max_lag)
        split = chronological_three_block_split(
            current.shape[0],
            nuisance_fraction=self.config.base.nuisance_fraction,
            evidence_fraction=self.config.base.evidence_fraction,
            guard=self.config.base.guard,
            min_block_size=self.config.base.min_block_size,
        )
        nuisance = split.nuisance
        evidence = split.evidence
        confirmation = split.confirmation
        profile_map = profiles or {}
        n_variables = values.shape[1]

        edge_results: dict[Edge, EdgeTestResult] = {}
        for target in range(n_variables):
            target_fit = self._target_fit(
                current=current,
                history=history,
                target=target,
                profiles=profile_map,
                nuisance=nuisance,
            )
            y_scaled = target_fit["y_scaled"]
            full_prediction = target_fit["full_prediction"]
            for source in range(n_variables):
                if self.config.base.exclude_self and source == target:
                    continue
                for lag in range(1, self.config.base.max_lag + 1):
                    edge = (source, target, lag)
                    profile = self._profile_for(profile_map, edge)
                    phi = target_fit["features"][edge]
                    contribution = target_fit["contributions"][edge]
                    residual_y = y_scaled - (full_prediction - contribution)

                    _, _, conditioning = candidate_design(
                        current,
                        history,
                        source=source,
                        target=target,
                        lag=lag,
                    )
                    c_mean, c_scale = fit_scaler(conditioning[nuisance])
                    c_scaled = (conditioning - c_mean) / c_scale
                    nu_model = Ridge(alpha=self.config.base.nuisance_alpha)
                    nu_model.fit(c_scaled[nuisance], phi[nuisance])
                    residual_phi_evidence = phi[evidence] - nu_model.predict(
                        c_scaled[evidence]
                    )
                    residual_y_evidence = residual_y[evidence]
                    evidence_model = Ridge(
                        alpha=self.config.base.evidence_alpha,
                        fit_intercept=False,
                    ).fit(residual_phi_evidence, residual_y_evidence)
                    beta_raw = np.asarray(evidence_model.coef_, dtype=float).reshape(-1)
                    evidence_norm = float(np.linalg.norm(beta_raw))
                    beta = (
                        beta_raw / evidence_norm
                        if evidence_norm > 1e-12
                        else np.zeros_like(beta_raw)
                    )
                    raw_prediction = residual_phi_evidence @ beta_raw

                    residual_phi_confirmation = phi[confirmation] - nu_model.predict(
                        c_scaled[confirmation]
                    )
                    evidence_values = np.clip(
                        residual_phi_confirmation @ beta,
                        -self.config.base.evidence_clip,
                        self.config.base.evidence_clip,
                    )
                    residual_y_confirmation = residual_y[confirmation]
                    if self.config.base.center_confirmation:
                        residual_y_confirmation = (
                            residual_y_confirmation - residual_y_confirmation.mean()
                        )
                        evidence_values = evidence_values - evidence_values.mean()
                    scores = residual_y_confirmation * evidence_values
                    bandwidth = (
                        self.config.base.hac_bandwidth
                        if self.config.base.hac_bandwidth is not None
                        else default_hac_bandwidth(
                            scores.size, self.config.base.max_lag
                        )
                    )
                    test = hac_score_test(scores, bandwidth=bandwidth)
                    diagnostics = dict(target_fit["diagnostics"])
                    diagnostics["n_nuisance"] = float(nuisance.size)
                    diagnostics["n_evidence"] = float(evidence.size)
                    diagnostics["n_confirmation"] = float(confirmation.size)
                    diagnostics["candidate_group_norm"] = float(
                        np.linalg.norm(target_fit["group_coefficients"][edge])
                    )
                    # Preserve the held-out evidence evidence before stable-score
                    # aggregation overwrites the public ranking fields.
                    diagnostics["mechatlas_evidence_score_mean"] = float(test.mean)
                    diagnostics["mechatlas_evidence_z_score"] = float(test.z_score)
                    diagnostics["mechatlas_evidence_p_one_sided"] = float(
                        test.p_one_sided
                    )
                    diagnostics["mechatlas_evidence_p_two_sided"] = float(
                        test.p_two_sided
                    )
                    nuisance_digest = _digest(
                        target_fit["digest"], edge, np.asarray(nu_model.coef_)
                    )
                    evidence_digest = _digest(nuisance_digest, beta_raw)
                    edge_results[edge] = EdgeTestResult(
                        edge=edge,
                        profile=tuple(float(value) for value in profile),
                        compiled_weights=tuple(
                            float(value)
                            for value in target_fit["feature_maps"][edge].weights_
                        ),
                        score_mean=test.mean,
                        long_run_variance=test.long_run_variance,
                        z_score=test.z_score,
                        p_one_sided=test.p_one_sided,
                        p_two_sided=test.p_two_sided,
                        evidence_norm=evidence_norm,
                        evidence_train_mse=float(
                            np.mean((residual_y_evidence - raw_prediction) ** 2)
                        ),
                        hac_bandwidth=int(bandwidth),
                        evidence_coefficients=tuple(float(value) for value in beta),
                        confirmation_scores=tuple(float(value) for value in scores),
                        feature_metadata=target_fit["feature_maps"][edge].metadata(),
                        nuisance_diagnostics=diagnostics,
                        degenerate=test.degenerate,
                        nuisance_digest=nuisance_digest,
                        evidence_digest=evidence_digest,
                        fit_digest=_digest(nuisance_digest, evidence_digest),
                    )

        ordered = sorted(edge_results)
        p_values = np.asarray(
            [edge_results[edge].p_one_sided for edge in ordered], dtype=float
        )
        rejected, by_cutoff, by_k = benjamini_yekutieli(
            p_values, self.config.base.q
        )
        bh_rejected, bh_cutoff, bh_k = benjamini_hochberg(
            p_values, self.config.base.q
        )
        return GraphDiscoveryResult(
            predicted_edges={
                edge for edge, keep in zip(ordered, rejected) if keep
            },
            bh_predicted_edges={
                edge for edge, keep in zip(ordered, bh_rejected) if keep
            },
            edge_results=edge_results,
            by_cutoff=by_cutoff,
            by_k=by_k,
            bh_cutoff=bh_cutoff,
            bh_k=bh_k,
            q=self.config.base.q,
            max_lag=self.config.base.max_lag,
            n_variables=n_variables,
            split_indices=split.as_dict(),
        )

    def metadata(self) -> dict[str, object]:
        return asdict(self.config)


class GroupScore:
    """Use the sparse-group support as the direct graph estimate."""

    def __init__(self, config: GroupScoreConfig):
        config.validate()
        self.config = config

    def discover(
        self,
        data: np.ndarray,
        profiles: Mapping[Edge | str, Sequence[float]] | None = None,
    ) -> GraphDiscoveryResult:
        evidence_result = SparseCandidateEstimator(self.config.sparse).discover(
            data, profiles
        )
        edge_results: dict[Edge, EdgeTestResult] = {}
        selected: set[Edge] = set()
        for edge, result in evidence_result.edge_results.items():
            score = float(result.nuisance_diagnostics["candidate_group_norm"])
            if score > self.config.selection_threshold:
                selected.add(edge)
            diagnostics = dict(result.nuisance_diagnostics)
            diagnostics["mechatlas_direct_group_score"] = score
            edge_results[edge] = replace(
                result,
                score_mean=score,
                z_score=score,
                p_one_sided=float(1.0 / (1.0 + score)),
                p_two_sided=float(1.0 / (1.0 + score)),
                nuisance_diagnostics=diagnostics,
                fit_digest=_digest(
                    result.fit_digest,
                    "direct_group_score",
                    self.config.selection_threshold,
                ),
            )
        return GraphDiscoveryResult(
            predicted_edges=set(selected),
            bh_predicted_edges=set(selected),
            edge_results=edge_results,
            by_cutoff=self.config.selection_threshold,
            by_k=len(selected),
            bh_cutoff=self.config.selection_threshold,
            bh_k=len(selected),
            q=self.config.sparse.base.q,
            max_lag=self.config.sparse.base.max_lag,
            n_variables=evidence_result.n_variables,
            split_indices=evidence_result.split_indices,
        )

    def metadata(self) -> dict[str, object]:
        return asdict(self.config)


class StabilityScreen:
    """Select lagged edges whose semantic groups recur across time blocks."""

    def __init__(
        self,
        config: StabilityConfig,
        sparse_factory: (
            Callable[[SparseConfig], SparseCandidateEstimator] | None
        ) = None,
    ):
        config.validate()
        self.config = config
        self.sparse_factory = sparse_factory

    def discover(
        self,
        data: np.ndarray,
        profiles: Mapping[Edge | str, Sequence[float]] | None = None,
    ) -> GraphDiscoveryResult:
        values = np.asarray(data, dtype=float)
        current, history = lagged_history(values, self.config.sparse.base.max_lag)
        effective_sparse, split, short_fallback = stability_safe_config(
            self.config.sparse,
            n_rows=current.shape[0],
        )
        sparse_evidence = (
            self.sparse_factory(effective_sparse)
            if self.sparse_factory is not None
            else SparseCandidateEstimator(effective_sparse)
        )
        evidence_result = sparse_evidence.discover(data, profiles)
        profile_map = profiles or {}
        stability_blocks: list[tuple[str, np.ndarray]] = [
            ("nuisance", split.nuisance)
        ]
        stability_blocks.extend(
            (name, block)
            for name, block in (
                ("evidence", split.evidence),
                ("confirmation", split.confirmation),
            )
            if block.size >= MIN_NUISANCE_OBSERVATIONS
        )
        if len(stability_blocks) < 2:
            raise ValueError(
                "At least two stability blocks with sufficient observations "
                "are required"
            )
        stability_block_count = len(stability_blocks)
        effective_min_stable_blocks = min(
            self.config.min_stable_blocks, stability_block_count
        )

        edge_results = dict(evidence_result.edge_results)
        selected: set[Edge] = set()
        for target in range(values.shape[1]):
            target_edges = sorted(
                edge for edge in edge_results if edge[1] == target
            )
            if not target_edges:
                continue
            block_norms = [
                np.asarray(
                    [
                        edge_results[edge].nuisance_diagnostics[
                            "candidate_group_norm"
                        ]
                        for edge in target_edges
                    ],
                    dtype=float,
                )
            ]
            for _, block in stability_blocks[1:]:
                target_fit = sparse_evidence._target_fit(
                    current=current,
                    history=history,
                    target=target,
                    profiles=profile_map,
                    nuisance=block,
                )
                block_norms.append(
                    np.asarray(
                        [
                            np.linalg.norm(
                                target_fit["group_coefficients"][edge]
                            )
                            for edge in target_edges
                        ],
                        dtype=float,
                    )
                )
            norm_matrix = np.vstack(block_norms)
            support_count, mean_normalized_norm, scores = stable_group_scores(
                norm_matrix,
                selection_threshold=self.config.selection_threshold,
            )
            for index, edge in enumerate(target_edges):
                result = edge_results[edge]
                count = int(support_count[index])
                score = float(scores[index])
                stable_enough = count > effective_min_stable_blocks or (
                    count == effective_min_stable_blocks
                    and mean_normalized_norm[index]
                    >= self.config.min_normalized_norm
                )
                if stable_enough:
                    selected.add(edge)
                diagnostics = dict(result.nuisance_diagnostics)
                diagnostics.update(
                    {
                        "mechatlas_stable_support_count": float(count),
                        "mechatlas_stable_support_fraction": float(
                            count / stability_block_count
                        ),
                        "mechatlas_stable_block_count": float(stability_block_count),
                        "mechatlas_stable_configured_min_blocks": float(
                            self.config.min_stable_blocks
                        ),
                        "mechatlas_stable_effective_min_blocks": float(
                            effective_min_stable_blocks
                        ),
                        "mechatlas_short_stability_fallback": float(short_fallback),
                        "mechatlas_effective_nuisance_fraction": float(
                            effective_sparse.base.nuisance_fraction
                        ),
                        "mechatlas_effective_evidence_fraction": float(
                            effective_sparse.base.evidence_fraction
                        ),
                        "mechatlas_stable_uses_nuisance": 1.0,
                        "mechatlas_stable_uses_evidence": float(
                            any(name == "evidence" for name, _ in stability_blocks)
                        ),
                        "mechatlas_stable_uses_confirmation": float(
                            any(
                                name == "confirmation"
                                for name, _ in stability_blocks
                            )
                        ),
                        "mechatlas_stable_mean_normalized_norm": float(
                            mean_normalized_norm[index]
                        ),
                        "mechatlas_stable_group_score": score,
                        "mechatlas_stable_block_norm_0": float(norm_matrix[0, index]),
                        "mechatlas_stable_block_norm_1": float(norm_matrix[1, index]),
                    }
                )
                for block_index in range(stability_block_count):
                    diagnostics[f"mechatlas_stable_block_norm_{block_index}"] = float(
                        norm_matrix[block_index, index]
                    )
                edge_results[edge] = replace(
                    result,
                    score_mean=score,
                    z_score=score,
                    p_one_sided=float(1.0 / (1.0 + score)),
                    p_two_sided=float(1.0 / (1.0 + score)),
                    nuisance_diagnostics=diagnostics,
                    fit_digest=_digest(
                        result.fit_digest,
                        "stable_group_score",
                        asdict(self.config),
                        norm_matrix[:, index],
                    ),
                )

        return GraphDiscoveryResult(
            predicted_edges=set(selected),
            bh_predicted_edges=set(selected),
            edge_results=edge_results,
            by_cutoff=float(effective_min_stable_blocks),
            by_k=len(selected),
            bh_cutoff=float(effective_min_stable_blocks),
            bh_k=len(selected),
            q=self.config.sparse.base.q,
            max_lag=self.config.sparse.base.max_lag,
            n_variables=evidence_result.n_variables,
            split_indices=evidence_result.split_indices,
        )

    def metadata(self) -> dict[str, object]:
        return asdict(self.config)
