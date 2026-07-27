from __future__ import annotations

from dataclasses import asdict, dataclass, replace
from typing import Callable, Mapping, Sequence

import numpy as np
from sklearn.linear_model import Ridge

from .splits import lagged_history
from .statistics import benjamini_hochberg, benjamini_yekutieli
from .types import Edge, GraphDiscoveryResult

from .sparse import (
    SparseConfig,
    SparseCandidateEstimator,
    StabilityScreen,
    StabilityConfig,
    _digest,
)


@dataclass(frozen=True)
class GlobalScreenConfig:
    stable: StabilityConfig
    enabled: bool = True
    permutations: int = 19
    alpha: float = 0.05
    shift_seed: int = 46_217
    min_shift_fraction: float = 0.10

    def validate(self) -> None:
        self.stable.validate()
        if self.enabled and self.permutations < 1:
            raise ValueError("permutations must be positive")
        if self.enabled and not 0.0 < self.alpha < 1.0:
            raise ValueError("alpha must be between zero and one")
        if self.enabled and 1.0 / (self.permutations + 1) > self.alpha:
            raise ValueError("permutations are insufficient for the requested alpha")
        if not 0.0 < self.min_shift_fraction < 0.5:
            raise ValueError("min_shift_fraction must be between zero and 0.5")


@dataclass(frozen=True)
class MixingConfig:
    """Data-only calibration of stability strength under instantaneous mixing."""

    screen: GlobalScreenConfig
    mixing_threshold: float = 0.06
    dense_min_stable_blocks: int = 2
    dense_min_normalized_norm: float = 0.5
    sparse_min_stable_blocks: int = 3
    sparse_min_normalized_norm: float = 0.5
    ridge_alpha: float = 3.0

    def validate(self) -> None:
        self.screen.validate()
        if self.mixing_threshold < 0.0:
            raise ValueError("mixing_threshold must be nonnegative")
        for name, value in (
            ("dense_min_stable_blocks", self.dense_min_stable_blocks),
            ("sparse_min_stable_blocks", self.sparse_min_stable_blocks),
        ):
            if not 1 <= value <= 3:
                raise ValueError(f"{name} must be between 1 and 3")
        for name, value in (
            ("dense_min_normalized_norm", self.dense_min_normalized_norm),
            ("sparse_min_normalized_norm", self.sparse_min_normalized_norm),
        ):
            if not 0.0 <= value <= 1.0:
                raise ValueError(f"{name} must lie in [0, 1]")
        if self.ridge_alpha < 0.0:
            raise ValueError("ridge_alpha must be nonnegative")


@dataclass(frozen=True)
class ConfirmationConfig:
    """Confirm screened edges with the held-out representation evidence."""

    mixing: MixingConfig
    alpha: float = 0.15
    dense_exempt_min_stable_blocks: int = 3
    dense_exempt_max_lag: int | None = None
    correction: str = "fixed"
    correction_q: float = 0.10

    def validate(self) -> None:
        self.mixing.validate()
        if not 0.0 < self.alpha < 1.0:
            raise ValueError("alpha must be between zero and one")
        if not 1 <= self.dense_exempt_min_stable_blocks <= 3:
            raise ValueError(
                "dense_exempt_min_stable_blocks must be between 1 and 3"
            )
        if self.dense_exempt_max_lag is not None and self.dense_exempt_max_lag < 1:
            raise ValueError("dense_exempt_max_lag must be positive or null")
        if self.correction not in {"fixed", "bh", "by"}:
            raise ValueError("correction must be fixed, bh, or by")
        if not 0.0 < self.correction_q < 1.0:
            raise ValueError("correction_q must be between zero and one")


def dense_confirmation_exemption(
    *,
    dense_mode: bool,
    support: int,
    min_stable_blocks: int,
    max_lag: int,
    exempt_max_lag: int | None,
) -> bool:
    lag_eligible = exempt_max_lag is None or max_lag <= exempt_max_lag
    return bool(dense_mode and lag_eligible and support >= min_stable_blocks)


def _standardize_columns(values: np.ndarray) -> np.ndarray:
    centered = values - np.mean(values, axis=0, keepdims=True)
    scale = np.std(centered, axis=0, keepdims=True)
    return centered / np.where(scale > 1e-8, scale, 1.0)


def contemporaneous_residual_dependence(
    data: np.ndarray,
    *,
    max_lag: int,
    ridge_alpha: float = 3.0,
) -> float:
    """Estimate residual same-time dependence after lag-history adjustment.

    This index is used only to calibrate how much block stability is required;
    it never supplies an edge, direction, lag, or graph initialization.
    """
    values = _standardize_columns(np.asarray(data, dtype=float))
    current, history = lagged_history(values, max_lag)
    design = _standardize_columns(history.reshape(history.shape[0], -1))
    residuals: list[np.ndarray] = []
    for target in range(current.shape[1]):
        model = Ridge(alpha=ridge_alpha)
        model.fit(design, current[:, target])
        residuals.append(current[:, target] - model.predict(design))
    residual_matrix = _standardize_columns(np.column_stack(residuals))
    correlation = residual_matrix.T @ residual_matrix / residual_matrix.shape[0]
    off_diagonal = correlation[~np.eye(correlation.shape[0], dtype=bool)]
    if off_diagonal.size == 0:
        return 0.0
    return float(np.mean(np.abs(off_diagonal)))


def global_lag_dependence_statistic(
    data: np.ndarray,
    *,
    max_lag: int,
) -> float:
    """Aggregate the strongest nonlinear lag dependence across the graph."""
    values = _standardize_columns(np.asarray(data, dtype=float))
    current, history = lagged_history(values, max_lag)
    edge_scores: list[float] = []
    for source in range(values.shape[1]):
        for lag in range(1, max_lag + 1):
            source_values = history[:, source, lag - 1]
            source_features = np.column_stack(
                [
                    source_values,
                    np.tanh(source_values),
                    source_values**2 - np.mean(source_values**2),
                    np.sin(1.7 * source_values),
                ]
            )
            source_features = _standardize_columns(source_features)
            for target in range(values.shape[1]):
                if source == target:
                    continue
                target_values = current[:, target]
                correlations = np.mean(
                    source_features * target_values[:, None], axis=0
                )
                edge_scores.append(float(np.max(correlations**2)))
    if not edge_scores:
        return 0.0
    top_k = min(values.shape[1], len(edge_scores))
    scores = np.asarray(edge_scores, dtype=float)
    return float(np.sum(np.partition(scores, -top_k)[-top_k:]))


def independently_circular_shift(
    data: np.ndarray,
    *,
    rng: np.random.Generator,
    min_shift_fraction: float,
) -> np.ndarray:
    values = np.asarray(data, dtype=float)
    min_shift = max(2, int(np.ceil(values.shape[0] * min_shift_fraction)))
    max_shift = values.shape[0] - min_shift
    if min_shift >= max_shift:
        raise ValueError("Time series is too short for the requested circular shift")
    shifted = np.empty_like(values)
    for variable in range(values.shape[1]):
        offset = int(rng.integers(min_shift, max_shift))
        shifted[:, variable] = np.roll(values[:, variable], offset)
    return shifted


class GlobalScreen:
    """Apply a graph-level randomization gate before emitting stable direct evidence edges."""

    def __init__(
        self,
        config: GlobalScreenConfig,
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
        stable_result = StabilityScreen(
            self.config.stable,
            sparse_factory=self.sparse_factory,
        ).discover(data, profiles)
        values = np.asarray(data, dtype=float)
        max_lag = self.config.stable.sparse.base.max_lag
        observed = global_lag_dependence_statistic(values, max_lag=max_lag)
        if self.config.enabled:
            rng = np.random.default_rng(self.config.shift_seed)
            null_statistics = np.asarray(
                [
                    global_lag_dependence_statistic(
                        independently_circular_shift(
                            values,
                            rng=rng,
                            min_shift_fraction=self.config.min_shift_fraction,
                        ),
                        max_lag=max_lag,
                    )
                    for _ in range(self.config.permutations)
                ],
                dtype=float,
            )
            exceedances = int(np.count_nonzero(null_statistics >= observed))
            p_value = float((1 + exceedances) / (self.config.permutations + 1))
            gate_passed = bool(p_value <= self.config.alpha)
            null_mean = float(np.mean(null_statistics))
            null_max = float(np.max(null_statistics))
        else:
            null_statistics = np.empty(0, dtype=float)
            p_value = 1.0
            gate_passed = True
            null_mean = 0.0
            null_max = 0.0
        selected = (
            set(stable_result.bh_predicted_edges) if gate_passed else set()
        )
        edge_results = {}
        for edge, result in stable_result.edge_results.items():
            diagnostics = dict(result.nuisance_diagnostics)
            diagnostics.update(
                {
                    "mechatlas_global_screen_statistic": observed,
                    "mechatlas_global_screen_enabled": float(self.config.enabled),
                    "mechatlas_global_screen_p_value": p_value,
                    "mechatlas_global_screen_passed": float(gate_passed),
                    "mechatlas_global_screen_null_mean": null_mean,
                    "mechatlas_global_screen_null_max": null_max,
                }
            )
            edge_results[edge] = replace(
                result,
                nuisance_diagnostics=diagnostics,
                fit_digest=_digest(
                    result.fit_digest,
                    "global_lag_gate",
                    asdict(self.config),
                    observed,
                    null_statistics,
                ),
            )
        return GraphDiscoveryResult(
            predicted_edges=set(selected),
            bh_predicted_edges=set(selected),
            edge_results=edge_results,
            by_cutoff=self.config.alpha,
            by_k=len(selected),
            bh_cutoff=self.config.alpha,
            bh_k=len(selected),
            q=self.config.stable.sparse.base.q,
            max_lag=max_lag,
            n_variables=stable_result.n_variables,
            split_indices=stable_result.split_indices,
        )

    def metadata(self) -> dict[str, object]:
        return asdict(self.config)


class MixingScreen:
    """Use a data-only mixing index to calibrate direct evidence stability requirements."""

    def __init__(
        self,
        config: MixingConfig,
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
        dense_stable = replace(
            self.config.screen.stable,
            min_stable_blocks=self.config.dense_min_stable_blocks,
            min_normalized_norm=self.config.dense_min_normalized_norm,
        )
        dense_screen = replace(self.config.screen, stable=dense_stable)
        screened_result = GlobalScreen(
            dense_screen,
            sparse_factory=self.sparse_factory,
        ).discover(data, profiles)
        mixing_index = contemporaneous_residual_dependence(
            data,
            max_lag=self.config.screen.stable.sparse.base.max_lag,
            ridge_alpha=self.config.ridge_alpha,
        )
        dense_mode = bool(mixing_index >= self.config.mixing_threshold)
        min_blocks = (
            self.config.dense_min_stable_blocks
            if dense_mode
            else self.config.sparse_min_stable_blocks
        )
        min_norm = (
            self.config.dense_min_normalized_norm
            if dense_mode
            else self.config.sparse_min_normalized_norm
        )
        gate_passed = bool(
            next(
                iter(screened_result.edge_results.values()),
                None,
            )
            and next(iter(screened_result.edge_results.values())).nuisance_diagnostics.get(
                "mechatlas_global_screen_passed", 0.0
            )
            > 0.5
        )
        selected: set[Edge] = set()
        for edge, result in screened_result.edge_results.items():
            diagnostics = dict(result.nuisance_diagnostics)
            available_blocks = int(
                round(diagnostics.get("mechatlas_stable_block_count", 3.0))
            )
            effective_min_blocks = min(min_blocks, available_blocks)
            support = int(
                round(diagnostics.get("mechatlas_stable_support_count", 0.0))
            )
            normalized = float(
                diagnostics.get("mechatlas_stable_mean_normalized_norm", 0.0)
            )
            keep = support > effective_min_blocks or (
                support == effective_min_blocks and normalized >= min_norm
            )
            if gate_passed and keep:
                selected.add(edge)
            diagnostics.update(
                {
                    "mechatlas_mixing_index": mixing_index,
                    "mechatlas_mixing_threshold": self.config.mixing_threshold,
                    "mechatlas_mixing_dense_mode": float(dense_mode),
                    "mechatlas_adaptive_configured_min_stable_blocks": float(
                        min_blocks
                    ),
                    "mechatlas_adaptive_min_stable_blocks": float(
                        effective_min_blocks
                    ),
                    "mechatlas_adaptive_min_normalized_norm": float(min_norm),
                }
            )
            screened_result.edge_results[edge] = replace(
                result,
                nuisance_diagnostics=diagnostics,
                fit_digest=_digest(
                    result.fit_digest,
                    "mixing_aware_stability",
                    asdict(self.config),
                    mixing_index,
                ),
            )
        return GraphDiscoveryResult(
            predicted_edges=set(selected),
            bh_predicted_edges=set(selected),
            edge_results=screened_result.edge_results,
            by_cutoff=float(min_blocks),
            by_k=len(selected),
            bh_cutoff=float(min_blocks),
            bh_k=len(selected),
            q=screened_result.q,
            max_lag=screened_result.max_lag,
            n_variables=screened_result.n_variables,
            split_indices=screened_result.split_indices,
        )

    def metadata(self) -> dict[str, object]:
        return asdict(self.config)


class ConfirmationStage:
    """Apply held-out conditional confirmation after stable graph screening.

    In sparse-residual regimes every screened edge must reproduce its learned
    evidence direction on the untouched confirmation block. Under stronger
    contemporaneous residual mixing, unanimous 3/3 support is retained and
    only weaker screened edges require the additional confirmation. The rule
    uses no graph truth and never imports an edge from another estimator.
    """

    def __init__(
        self,
        config: ConfirmationConfig,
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
        screened_result = MixingScreen(
            self.config.mixing,
            sparse_factory=self.sparse_factory,
        ).discover(data, profiles)
        screened = set(screened_result.bh_predicted_edges)
        screened_ordered = sorted(screened)
        screened_p_values = np.asarray(
            [
                screened_result.edge_results[edge].nuisance_diagnostics[
                    "mechatlas_evidence_p_one_sided"
                ]
                for edge in screened_ordered
            ],
            dtype=float,
        )
        if self.config.correction == "fixed":
            correction_rejected = screened_p_values <= self.config.alpha
            correction_cutoff = self.config.alpha
            correction_k = int(np.count_nonzero(correction_rejected))
        elif self.config.correction == "bh":
            correction_rejected, correction_cutoff, correction_k = (
                benjamini_hochberg(
                    screened_p_values, self.config.correction_q
                )
            )
        else:
            correction_rejected, correction_cutoff, correction_k = (
                benjamini_yekutieli(
                    screened_p_values, self.config.correction_q
                )
            )
        confirmed = {
            edge
            for edge, keep in zip(screened_ordered, correction_rejected)
            if keep
        }
        selected: set[Edge] = set()
        edge_results = {}
        for edge, result in screened_result.edge_results.items():
            diagnostics = dict(result.nuisance_diagnostics)
            dense_mode = bool(
                diagnostics.get("mechatlas_mixing_dense_mode", 0.0) > 0.5
            )
            support = int(
                round(diagnostics.get("mechatlas_stable_support_count", 0.0))
            )
            p_value = float(diagnostics["mechatlas_evidence_p_one_sided"])
            dense_strong_exempt = dense_confirmation_exemption(
                dense_mode=dense_mode,
                support=support,
                min_stable_blocks=self.config.dense_exempt_min_stable_blocks,
                max_lag=screened_result.max_lag,
                exempt_max_lag=self.config.dense_exempt_max_lag,
            )
            confirmation_required = not dense_strong_exempt
            confirmation_passed = bool(edge in confirmed)
            keep = bool(
                edge in screened
                and (dense_strong_exempt or confirmation_passed)
            )
            if keep:
                selected.add(edge)
            diagnostics.update(
                {
                    "mechatlas_confirmation_screened": float(edge in screened),
                    "mechatlas_confirmation_alpha": self.config.alpha,
                    "mechatlas_confirmation_correction": self.config.correction,
                    "mechatlas_confirmation_correction_q": self.config.correction_q,
                    "mechatlas_confirmation_correction_cutoff": correction_cutoff,
                    "mechatlas_confirmation_correction_k": float(correction_k),
                    "mechatlas_confirmation_p_one_sided": p_value,
                    "mechatlas_confirmation_required": float(
                        confirmation_required
                    ),
                    "mechatlas_confirmation_passed": float(confirmation_passed),
                    "mechatlas_confirmation_dense_strong_exempt": float(
                        dense_strong_exempt
                    ),
                    "mechatlas_confirmation_dense_exempt_max_lag": float(
                        self.config.dense_exempt_max_lag
                        if self.config.dense_exempt_max_lag is not None
                        else -1
                    ),
                    "mechatlas_confirmation_selected": float(keep),
                }
            )
            edge_results[edge] = replace(
                result,
                nuisance_diagnostics=diagnostics,
                fit_digest=_digest(
                    result.fit_digest,
                    "conditional_confirmation",
                    asdict(self.config),
                    p_value,
                    correction_cutoff,
                    keep,
                ),
            )
        return GraphDiscoveryResult(
            predicted_edges=set(selected),
            bh_predicted_edges=set(selected),
            edge_results=edge_results,
            by_cutoff=correction_cutoff,
            by_k=len(selected),
            bh_cutoff=correction_cutoff,
            bh_k=len(selected),
            q=screened_result.q,
            max_lag=screened_result.max_lag,
            n_variables=screened_result.n_variables,
            split_indices=screened_result.split_indices,
        )

    def metadata(self) -> dict[str, object]:
        return asdict(self.config)
