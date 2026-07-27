from __future__ import annotations

from dataclasses import asdict, dataclass, replace
import math
from statistics import NormalDist
from typing import Callable

import numpy as np
from scipy.stats import chi2
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.linear_model import Ridge

from .base import fit_scaler
from .splits import candidate_design, lagged_history
from .statistics import (
    benjamini_hochberg,
    default_hac_bandwidth,
    hac_score_test,
)
from .types import Edge, GraphDiscoveryResult

from .screening import (
    ConfirmationConfig,
    ConfirmationStage,
)
from .sparse import SparseConfig, SparseCandidateEstimator, _digest


@dataclass(frozen=True)
class MechAtlasConfig:
    confirmation: ConfirmationConfig
    alpha: float = 0.05
    ridge_alpha: float = 3.0
    min_max_lag: int = 2
    only_dense: bool = True
    exempt_semantic_alpha: float | None = None
    rescue_semantic_alpha: float | None = None
    rescue_min_stable_blocks: int = 3
    rescue_min_normalized_norm: float = 0.5
    lag_anchor_alpha: float | None = None
    lag_anchor_correction: str = "bh"
    lag_anchor_correction_q: float = 0.10
    lag_anchor_ridge_alpha: float = 3.0
    lag_anchor_nuisance_model: str = "ridge"
    lag_anchor_nonlinear_max_iter: int = 80
    lag_anchor_nonlinear_learning_rate: float = 0.05
    lag_anchor_nonlinear_max_leaf_nodes: int = 7
    lag_anchor_nonlinear_min_samples_leaf: int = 20
    lag_anchor_nonlinear_l2_regularization: float = 3.0
    lag_anchor_fold_aggregation: str = "stouffer"
    lag_anchor_test_mode: str = "residual_covariance"
    lag_anchor_semantic_alpha: float | None = None
    lag_anchor_min_stable_blocks: int = 2
    lag_anchor_min_normalized_norm: float = 0.2
    lag_anchor_crossfit: bool = False
    lag_anchor_max_conditions: int | None = None
    lag_anchor_adaptive_conditions: bool = False
    lag_anchor_condition_rank: str = "score"
    lag_anchor_require_consistent_direction: bool = False

    @property
    def max_lag(self) -> int:
        """Maximum tested lag exposed without leaking pipeline nesting."""

        return self.confirmation.mixing.screen.stable.sparse.base.max_lag

    @property
    def q(self) -> float:
        """False-discovery-rate target exposed at the method boundary."""

        return self.confirmation.mixing.screen.stable.sparse.base.q

    def validate(self) -> None:
        self.confirmation.validate()
        if not 0.0 < self.alpha < 1.0:
            raise ValueError("instantaneous shield alpha must lie in (0, 1)")
        if self.ridge_alpha < 0.0:
            raise ValueError("instantaneous shield ridge_alpha must be nonnegative")
        if self.min_max_lag < 1:
            raise ValueError("instantaneous shield min_max_lag must be positive")
        if (
            self.exempt_semantic_alpha is not None
            and not 0.0 < self.exempt_semantic_alpha < 1.0
        ):
            raise ValueError(
                "instantaneous shield exempt_semantic_alpha must lie in (0, 1)"
            )
        if (
            self.rescue_semantic_alpha is not None
            and not 0.0 < self.rescue_semantic_alpha < 1.0
        ):
            raise ValueError(
                "instantaneous shield rescue_semantic_alpha must lie in (0, 1)"
            )
        if not 1 <= self.rescue_min_stable_blocks <= 3:
            raise ValueError(
                "instantaneous shield rescue_min_stable_blocks must be between 1 and 3"
            )
        if not 0.0 <= self.rescue_min_normalized_norm <= 1.0:
            raise ValueError(
                "instantaneous shield rescue_min_normalized_norm must lie in [0, 1]"
            )
        if self.lag_anchor_alpha is not None and not 0.0 < self.lag_anchor_alpha < 1.0:
            raise ValueError("lag_anchor_alpha must lie in (0, 1)")
        if self.lag_anchor_correction not in {"fixed", "bh"}:
            raise ValueError("lag_anchor_correction must be fixed or bh")
        if not 0.0 < self.lag_anchor_correction_q < 1.0:
            raise ValueError("lag_anchor_correction_q must lie in (0, 1)")
        if self.lag_anchor_ridge_alpha < 0.0:
            raise ValueError("lag_anchor_ridge_alpha must be nonnegative")
        if self.lag_anchor_nuisance_model not in {
            "ridge",
            "hist_gradient_boosting",
        }:
            raise ValueError(
                "lag_anchor_nuisance_model must be ridge or hist_gradient_boosting"
            )
        if (
            self.lag_anchor_nuisance_model != "ridge"
            and not self.lag_anchor_crossfit
        ):
            raise ValueError("nonlinear lag anchor nuisance requires crossfit")
        if self.lag_anchor_nonlinear_max_iter < 1:
            raise ValueError("lag anchor nonlinear max_iter must be positive")
        if self.lag_anchor_nonlinear_learning_rate <= 0.0:
            raise ValueError("lag anchor nonlinear learning_rate must be positive")
        if self.lag_anchor_nonlinear_max_leaf_nodes < 2:
            raise ValueError("lag anchor nonlinear max_leaf_nodes must be at least 2")
        if self.lag_anchor_nonlinear_min_samples_leaf < 2:
            raise ValueError("lag anchor nonlinear min_samples_leaf must be at least 2")
        if self.lag_anchor_nonlinear_l2_regularization < 0.0:
            raise ValueError("lag anchor nonlinear L2 must be nonnegative")
        if self.lag_anchor_fold_aggregation not in {
            "stouffer",
            "median_exact",
            "two_weakest_stouffer",
            "fisher",
            "cauchy",
        }:
            raise ValueError("unknown lag anchor fold aggregation")
        if self.lag_anchor_test_mode not in {
            "residual_covariance",
            "predictive_risk",
        }:
            raise ValueError("unknown lag anchor test mode")
        if (
            self.lag_anchor_semantic_alpha is not None
            and not 0.0 < self.lag_anchor_semantic_alpha < 1.0
        ):
            raise ValueError("lag_anchor_semantic_alpha must lie in (0, 1)")
        if not 1 <= self.lag_anchor_min_stable_blocks <= 3:
            raise ValueError("lag_anchor_min_stable_blocks must be between 1 and 3")
        if not 0.0 <= self.lag_anchor_min_normalized_norm <= 1.0:
            raise ValueError("lag_anchor_min_normalized_norm must lie in [0, 1]")
        if (
            self.lag_anchor_max_conditions is not None
            and self.lag_anchor_max_conditions < 0
        ):
            raise ValueError("lag_anchor_max_conditions must be nonnegative or null")
        if self.lag_anchor_condition_rank not in {"score", "stability"}:
            raise ValueError("lag_anchor_condition_rank must be score or stability")


def _center(values: np.ndarray) -> np.ndarray:
    array = np.asarray(values, dtype=float).reshape(-1)
    return array - float(np.mean(array))


def sparse_lag_conditioning(
    *,
    history: np.ndarray,
    edge: Edge,
    edge_results: dict[Edge, object],
    max_conditions: int,
    rank_mode: str = "score",
) -> np.ndarray:
    """Build a small direct evidence-ranked lagged conditioning set for anchor testing."""
    source, target, lag = edge
    max_lag = history.shape[2]
    flat = history.reshape(history.shape[0], -1)
    columns = {
        target * max_lag + candidate_lag
        for candidate_lag in range(max_lag)
    }
    columns.update(
        source * max_lag + candidate_lag
        for candidate_lag in range(max_lag)
        if candidate_lag != lag - 1
    )
    candidates = [
        (candidate, result)
        for candidate, result in edge_results.items()
        if candidate != edge
        and candidate[1] == target
        and candidate[0] != target
    ]
    if rank_mode == "score":
        ranked = sorted(
            candidates,
            key=lambda item: (-float(getattr(item[1], "z_score")), item[0]),
        )
    elif rank_mode == "stability":
        ranked = sorted(
            candidates,
            key=lambda item: (
                -float(
                    getattr(item[1], "nuisance_diagnostics", {}).get(
                        "mechatlas_stable_support_count", 0.0
                    )
                ),
                -float(
                    getattr(item[1], "nuisance_diagnostics", {}).get(
                        "mechatlas_stable_mean_normalized_norm", 0.0
                    )
                ),
                -float(getattr(item[1], "z_score")),
                item[0],
            ),
        )
    else:
        raise ValueError(f"Unknown sparse conditioning rank mode: {rank_mode}")
    for candidate, _ in ranked[:max_conditions]:
        columns.add(candidate[0] * max_lag + candidate[2] - 1)
    candidate_column = source * max_lag + lag - 1
    columns.discard(candidate_column)
    ordered = sorted(columns)
    if not ordered:
        return np.empty((history.shape[0], 0), dtype=float)
    return flat[:, ordered]


def adaptive_lag_condition_budget(
    *, n_variables: int, max_lag: int, cap: int | None
) -> int:
    """Scale the sparse nuisance budget with the lagged design dimension."""
    if n_variables < 2 or max_lag < 1:
        raise ValueError("adaptive lag conditioning requires d >= 2 and L >= 1")
    budget = max(3, math.ceil(math.sqrt((n_variables - 1) * max_lag)))
    return min(budget, cap) if cap is not None else budget


def instantaneous_shield_p_value(
    *,
    current: np.ndarray,
    history: np.ndarray,
    edge: Edge,
    nuisance: np.ndarray,
    evidence: np.ndarray,
    confirmation: np.ndarray,
    ridge_alpha: float,
    max_lag: int,
) -> tuple[float, float, int]:
    source, target, lag = edge
    y, z, lag_conditioning = candidate_design(
        current,
        history,
        source=source,
        target=target,
        lag=lag,
    )
    contemporaneous = np.delete(current, target, axis=1)
    conditioning = np.column_stack([lag_conditioning, contemporaneous])
    c_mean, c_scale = fit_scaler(conditioning[nuisance])
    c_scaled = (conditioning - c_mean) / c_scale
    y_model = Ridge(alpha=ridge_alpha).fit(c_scaled[nuisance], y[nuisance])
    z_model = Ridge(alpha=ridge_alpha).fit(c_scaled[nuisance], z[nuisance])
    residual_y = y - y_model.predict(c_scaled)
    residual_z = z - z_model.predict(c_scaled)
    evidence_mean = float(
        np.mean(_center(residual_y[evidence]) * _center(residual_z[evidence]))
    )
    direction = 1.0 if evidence_mean >= 0.0 else -1.0
    scores = (
        direction
        * _center(residual_y[confirmation])
        * _center(residual_z[confirmation])
    )
    bandwidth = default_hac_bandwidth(scores.size, max_lag)
    test = hac_score_test(scores, bandwidth=bandwidth)
    return float(test.p_one_sided), float(test.z_score), int(bandwidth)


def orthogonal_lag_anchor_p_value(
    *,
    current: np.ndarray,
    history: np.ndarray,
    edge: Edge,
    nuisance: np.ndarray,
    evidence: np.ndarray,
    confirmation: np.ndarray,
    ridge_alpha: float,
    max_lag: int,
    conditioning_override: np.ndarray | None = None,
) -> tuple[float, float, int]:
    """Cross-fit a lag-only partial-correlation evidence for one direct evidence candidate."""
    source, target, lag = edge
    y, z, full_conditioning = candidate_design(
        current,
        history,
        source=source,
        target=target,
        lag=lag,
    )
    conditioning = (
        full_conditioning
        if conditioning_override is None
        else np.asarray(conditioning_override, dtype=float)
    )
    c_mean, c_scale = fit_scaler(conditioning[nuisance])
    c_scaled = (conditioning - c_mean) / c_scale
    y_model = Ridge(alpha=ridge_alpha).fit(c_scaled[nuisance], y[nuisance])
    z_model = Ridge(alpha=ridge_alpha).fit(c_scaled[nuisance], z[nuisance])
    residual_y = y - y_model.predict(c_scaled)
    residual_z = z - z_model.predict(c_scaled)
    evidence_mean = float(
        np.mean(_center(residual_y[evidence]) * _center(residual_z[evidence]))
    )
    direction = 1.0 if evidence_mean >= 0.0 else -1.0
    scores = (
        direction
        * _center(residual_y[confirmation])
        * _center(residual_z[confirmation])
    )
    bandwidth = default_hac_bandwidth(scores.size, max_lag)
    test = hac_score_test(scores, bandwidth=bandwidth)
    return float(test.p_one_sided), float(test.z_score), int(bandwidth)


def cross_fitted_lag_anchor_p_value(
    *,
    current: np.ndarray,
    history: np.ndarray,
    edge: Edge,
    blocks: tuple[np.ndarray, ...],
    ridge_alpha: float,
    max_lag: int,
    conditioning_override: np.ndarray | None = None,
    require_consistent_direction: bool = False,
    nuisance_model: str = "ridge",
    nonlinear_max_iter: int = 80,
    nonlinear_learning_rate: float = 0.05,
    nonlinear_max_leaf_nodes: int = 7,
    nonlinear_min_samples_leaf: int = 20,
    nonlinear_l2_regularization: float = 3.0,
    fold_aggregation: str = "stouffer",
) -> tuple[float, float, int]:
    """Use every chronological block once as an out-of-fit anchor test."""
    source, target, lag = edge
    y, z, full_conditioning = candidate_design(
        current,
        history,
        source=source,
        target=target,
        lag=lag,
    )
    conditioning = (
        full_conditioning
        if conditioning_override is None
        else np.asarray(conditioning_override, dtype=float)
    )
    fold_z: list[float] = []
    fold_weights: list[float] = []
    bandwidths: list[int] = []
    directions: list[float] = []
    for test_index, test in enumerate(blocks):
        train = np.concatenate(
            [block for index, block in enumerate(blocks) if index != test_index]
        )
        if nuisance_model == "ridge":
            c_mean, c_scale = fit_scaler(conditioning[train])
            design = (conditioning - c_mean) / c_scale
            y_model = Ridge(alpha=ridge_alpha).fit(design[train], y[train])
            z_model = Ridge(alpha=ridge_alpha).fit(design[train], z[train])
        elif nuisance_model == "hist_gradient_boosting":
            design = conditioning
            options = {
                "max_iter": nonlinear_max_iter,
                "learning_rate": nonlinear_learning_rate,
                "max_leaf_nodes": nonlinear_max_leaf_nodes,
                "min_samples_leaf": nonlinear_min_samples_leaf,
                "l2_regularization": nonlinear_l2_regularization,
                "early_stopping": False,
            }
            y_model = HistGradientBoostingRegressor(**options).fit(
                design[train], y[train]
            )
            z_model = HistGradientBoostingRegressor(**options).fit(
                design[train], z[train]
            )
        else:
            raise ValueError(f"Unknown lag anchor nuisance model: {nuisance_model}")
        residual_y = y - y_model.predict(design)
        residual_z = z - z_model.predict(design)
        train_mean = float(
            np.mean(_center(residual_y[train]) * _center(residual_z[train]))
        )
        direction = 1.0 if train_mean >= 0.0 else -1.0
        directions.append(direction)
        scores = (
            direction
            * _center(residual_y[test])
            * _center(residual_z[test])
        )
        bandwidth = default_hac_bandwidth(scores.size, max_lag)
        fold_test = hac_score_test(scores, bandwidth=bandwidth)
        fold_z.append(float(fold_test.z_score))
        fold_weights.append(math.sqrt(float(test.size)))
        bandwidths.append(int(bandwidth))
    if require_consistent_direction and len(set(directions)) > 1:
        return 1.0, 0.0, max(bandwidths, default=0)
    z_values = np.asarray(fold_z, dtype=float)
    if fold_aggregation == "stouffer":
        weights = np.asarray(fold_weights, dtype=float)
        combined_z = float(
            np.dot(weights, z_values) / math.sqrt(float(np.dot(weights, weights)))
        )
        combined_p = float(0.5 * math.erfc(combined_z / math.sqrt(2.0)))
    elif fold_aggregation == "median_exact":
        median_z = float(np.median(z_values))
        normal_cdf = 0.5 * math.erfc(-median_z / math.sqrt(2.0))
        median_cdf = 3.0 * normal_cdf**2 - 2.0 * normal_cdf**3
        combined_p = float(np.clip(1.0 - median_cdf, 1e-15, 1.0 - 1e-15))
        combined_z = float(NormalDist().inv_cdf(1.0 - combined_p))
    elif fold_aggregation == "two_weakest_stouffer":
        weakest = np.sort(z_values)[:2]
        combined_z = float(np.sum(weakest) / math.sqrt(2.0))
        combined_p = float(0.5 * math.erfc(combined_z / math.sqrt(2.0)))
    elif fold_aggregation == "fisher":
        fold_p = np.asarray(
            [0.5 * math.erfc(value / math.sqrt(2.0)) for value in z_values],
            dtype=float,
        )
        statistic = float(-2.0 * np.sum(np.log(np.clip(fold_p, 1e-15, 1.0))))
        combined_p = float(np.clip(chi2.sf(statistic, 2 * len(fold_p)), 1e-15, 1.0 - 1e-15))
        combined_z = float(NormalDist().inv_cdf(1.0 - combined_p))
    elif fold_aggregation == "cauchy":
        fold_p = np.asarray(
            [0.5 * math.erfc(value / math.sqrt(2.0)) for value in z_values],
            dtype=float,
        )
        statistic = float(
            np.mean(np.tan((0.5 - np.clip(fold_p, 1e-15, 1.0 - 1e-15)) * math.pi))
        )
        combined_p = float(
            np.clip(0.5 - math.atan(statistic) / math.pi, 1e-15, 1.0 - 1e-15)
        )
        combined_z = float(NormalDist().inv_cdf(1.0 - combined_p))
    else:
        raise ValueError(f"Unknown fold aggregation: {fold_aggregation}")
    return combined_p, combined_z, max(bandwidths, default=0)


def cross_fitted_predictive_risk_p_value(
    *,
    current: np.ndarray,
    history: np.ndarray,
    edge: Edge,
    blocks: tuple[np.ndarray, ...],
    ridge_alpha: float,
    max_lag: int,
    conditioning_override: np.ndarray | None = None,
) -> tuple[float, float, int]:
    """Test replicated out-of-fit target-risk reduction from one direct evidence lag."""
    source, target, lag = edge
    y, z, full_conditioning = candidate_design(
        current,
        history,
        source=source,
        target=target,
        lag=lag,
    )
    conditioning = (
        full_conditioning
        if conditioning_override is None
        else np.asarray(conditioning_override, dtype=float)
    )
    fold_z: list[float] = []
    fold_weights: list[float] = []
    bandwidths: list[int] = []
    for test_index, test in enumerate(blocks):
        train = np.concatenate(
            [block for index, block in enumerate(blocks) if index != test_index]
        )
        c_mean, c_scale = fit_scaler(conditioning[train])
        reduced = (conditioning - c_mean) / c_scale
        z_mean = float(np.mean(z[train]))
        z_scale = float(np.std(z[train]))
        if not np.isfinite(z_scale) or z_scale < 1e-12:
            z_scale = 1.0
        candidate = (z - z_mean) / z_scale
        full = np.column_stack([reduced, candidate])
        reduced_model = Ridge(alpha=ridge_alpha).fit(reduced[train], y[train])
        full_model = Ridge(alpha=ridge_alpha).fit(full[train], y[train])
        reduced_error = np.square(y[test] - reduced_model.predict(reduced[test]))
        full_error = np.square(y[test] - full_model.predict(full[test]))
        scores = reduced_error - full_error
        bandwidth = default_hac_bandwidth(scores.size, max_lag)
        fold_test = hac_score_test(scores, bandwidth=bandwidth)
        fold_z.append(float(fold_test.z_score))
        fold_weights.append(math.sqrt(float(test.size)))
        bandwidths.append(int(bandwidth))
    weights = np.asarray(fold_weights, dtype=float)
    combined_z = float(
        np.dot(weights, np.asarray(fold_z, dtype=float))
        / math.sqrt(float(np.dot(weights, weights)))
    )
    combined_p = float(0.5 * math.erfc(combined_z / math.sqrt(2.0)))
    return combined_p, combined_z, max(bandwidths, default=0)


def lag_anchor_eligible(
    *,
    diagnostics: dict[str, float],
    semantic_alpha: float | None,
    min_stable_blocks: int,
    min_normalized_norm: float,
) -> bool:
    """Admit only repeated direct evidence candidates excluded by the strict sparse screen."""
    if diagnostics.get("mechatlas_global_screen_passed", 0.0) <= 0.5:
        return False
    if diagnostics.get("mechatlas_confirmation_screened", 0.0) > 0.5:
        return False
    if diagnostics.get("mechatlas_mixing_dense_mode", 0.0) > 0.5:
        return False
    support = int(round(diagnostics.get("mechatlas_stable_support_count", 0.0)))
    normalized = float(
        diagnostics.get("mechatlas_stable_mean_normalized_norm", 0.0)
    )
    semantic_p = float(diagnostics.get("mechatlas_evidence_p_one_sided", 1.0))
    return bool(
        support >= min_stable_blocks
        and normalized >= min_normalized_norm
        and (semantic_alpha is None or semantic_p <= semantic_alpha)
    )


def strong_rescue_eligible(
    *,
    screened: bool,
    diagnostics: dict[str, float],
    semantic_alpha: float | None,
    min_stable_blocks: int,
    min_normalized_norm: float,
) -> bool:
    """Return whether a stable direct evidence screen may seek orthogonal confirmation."""
    if semantic_alpha is None or not screened:
        return False
    support = int(round(diagnostics.get("mechatlas_stable_support_count", 0.0)))
    normalized = float(
        diagnostics.get("mechatlas_stable_mean_normalized_norm", 0.0)
    )
    semantic_p = float(diagnostics.get("mechatlas_evidence_p_one_sided", 1.0))
    return bool(
        support >= min_stable_blocks
        and normalized >= min_normalized_norm
        and semantic_p <= semantic_alpha
    )


class NativeDiscoveryView:
    """Orthogonally confirm stable lag edges after contemporaneous shielding.

    By default the shield remains a pure veto over the conditionally confirmed
    direct-evidence graph. An optional rescue can test only edges already emitted
    by the stable screen that also satisfy fixed semantic and strength guards. A
    separately enabled lag anchor may recover repeated sparse-regime candidates
    excluded by the strict stability screen, but it cannot restore
    an edge vetoed by the contemporaneous shield. With both options disabled,
    the original lag-one path is returned exactly.
    """

    def __init__(
        self,
        config: MechAtlasConfig,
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
        profiles: dict[Edge | str, tuple[float, ...]] | None = None,
    ) -> GraphDiscoveryResult:
        base_result = ConfirmationStage(
            self.config.confirmation,
            sparse_factory=self.sparse_factory,
        ).discover(data, profiles)
        anchor_active = self.config.lag_anchor_alpha is not None
        representative = next(iter(base_result.edge_results.values()), None)
        dense_mode = bool(
            representative
            and float(
                representative.nuisance_diagnostics.get(
                    "mechatlas_mixing_dense_mode", 0.0
                )
            )
            > 0.5
        )
        shield_active = bool(
            base_result.max_lag >= self.config.min_max_lag
            and (not self.config.only_dense or dense_mode)
        )
        if not shield_active and not anchor_active:
            return base_result

        values = np.asarray(data, dtype=float)
        current, history = lagged_history(values, base_result.max_lag)
        nuisance = np.asarray(base_result.split_indices["nuisance"], dtype=int)
        evidence = np.asarray(base_result.split_indices["evidence"], dtype=int)
        confirmation = np.asarray(
            base_result.split_indices["confirmation"], dtype=int
        )
        base_selected = set(base_result.bh_predicted_edges)
        if shield_active:
            shield_selected: set[Edge] = set()
            shield_edge_results = {}
            for edge, result in base_result.edge_results.items():
                diagnostics = dict(result.nuisance_diagnostics)
                dense_exempt = bool(
                    diagnostics.get(
                        "mechatlas_confirmation_dense_strong_exempt", 0.0
                    )
                    > 0.5
                )
                semantic_p = float(
                    diagnostics.get("mechatlas_evidence_p_one_sided", 1.0)
                )
                semantic_precheck = bool(
                    not dense_exempt
                    or self.config.exempt_semantic_alpha is None
                    or semantic_p <= self.config.exempt_semantic_alpha
                )
                rescue_eligible = strong_rescue_eligible(
                    screened=bool(
                        diagnostics.get("mechatlas_confirmation_screened", 0.0) > 0.5
                    ),
                    diagnostics=diagnostics,
                    semantic_alpha=self.config.rescue_semantic_alpha,
                    min_stable_blocks=self.config.rescue_min_stable_blocks,
                    min_normalized_norm=self.config.rescue_min_normalized_norm,
                )
                tested = bool(
                    (edge in base_selected and semantic_precheck)
                    or rescue_eligible
                )
                p_value = 1.0
                z_score = 0.0
                bandwidth = 0
                if tested:
                    p_value, z_score, bandwidth = instantaneous_shield_p_value(
                        current=current,
                        history=history,
                        edge=edge,
                        nuisance=nuisance,
                        evidence=evidence,
                        confirmation=confirmation,
                        ridge_alpha=self.config.ridge_alpha,
                        max_lag=base_result.max_lag,
                    )
                    if p_value <= self.config.alpha:
                        shield_selected.add(edge)
                diagnostics.update(
                    {
                        "mechatlas_instantaneous_shield_active": 1.0,
                        "mechatlas_instantaneous_shield_dense_mode": float(dense_mode),
                        "mechatlas_instantaneous_shield_tested": float(tested),
                        "mechatlas_instantaneous_shield_alpha": self.config.alpha,
                        "mechatlas_instantaneous_shield_exempt_semantic_alpha": float(
                            self.config.exempt_semantic_alpha
                            if self.config.exempt_semantic_alpha is not None
                            else -1.0
                        ),
                        "mechatlas_instantaneous_shield_semantic_precheck": float(
                            semantic_precheck
                        ),
                        "mechatlas_instantaneous_shield_rescue_semantic_alpha": float(
                            self.config.rescue_semantic_alpha
                            if self.config.rescue_semantic_alpha is not None
                            else -1.0
                        ),
                        "mechatlas_instantaneous_shield_rescue_min_stable_blocks": float(
                            self.config.rescue_min_stable_blocks
                        ),
                        "mechatlas_instantaneous_shield_rescue_min_normalized_norm": float(
                            self.config.rescue_min_normalized_norm
                        ),
                        "mechatlas_instantaneous_shield_rescue_eligible": float(
                            rescue_eligible
                        ),
                        "mechatlas_instantaneous_shield_rescued": float(
                            rescue_eligible and edge in shield_selected
                        ),
                        "mechatlas_instantaneous_shield_p_one_sided": p_value,
                        "mechatlas_instantaneous_shield_z_score": z_score,
                        "mechatlas_instantaneous_shield_hac_bandwidth": float(bandwidth),
                        "mechatlas_instantaneous_shield_selected": float(
                            edge in shield_selected
                        ),
                    }
                )
                shield_edge_results[edge] = replace(
                    result,
                    nuisance_diagnostics=diagnostics,
                    fit_digest=_digest(
                        result.fit_digest,
                        "instantaneous_mediation_shield",
                        asdict(self.config),
                        p_value,
                        edge in shield_selected,
                    ),
                )
            shield_result = GraphDiscoveryResult(
                predicted_edges=set(shield_selected),
                bh_predicted_edges=set(shield_selected),
                edge_results=shield_edge_results,
                by_cutoff=base_result.by_cutoff,
                by_k=len(shield_selected),
                bh_cutoff=base_result.bh_cutoff,
                bh_k=len(shield_selected),
                q=base_result.q,
                max_lag=base_result.max_lag,
                n_variables=base_result.n_variables,
                split_indices=base_result.split_indices,
            )
        else:
            shield_result = base_result

        if not anchor_active:
            return shield_result

        anchor_statistics: dict[Edge, tuple[float, float, int]] = {}
        anchor_condition_counts: dict[Edge, int] = {}
        anchor_condition_budget = self.config.lag_anchor_max_conditions
        if self.config.lag_anchor_adaptive_conditions:
            anchor_condition_budget = adaptive_lag_condition_budget(
                n_variables=base_result.n_variables,
                max_lag=base_result.max_lag,
                cap=self.config.lag_anchor_max_conditions,
            )
        for edge, result in shield_result.edge_results.items():
            diagnostics = dict(result.nuisance_diagnostics)
            if lag_anchor_eligible(
                diagnostics=diagnostics,
                semantic_alpha=self.config.lag_anchor_semantic_alpha,
                min_stable_blocks=self.config.lag_anchor_min_stable_blocks,
                min_normalized_norm=self.config.lag_anchor_min_normalized_norm,
            ):
                anchor_conditioning = (
                    None
                    if anchor_condition_budget is None
                    else sparse_lag_conditioning(
                        history=history,
                        edge=edge,
                        edge_results=shield_result.edge_results,
                        max_conditions=anchor_condition_budget,
                        rank_mode=self.config.lag_anchor_condition_rank,
                    )
                )
                anchor_condition_counts[edge] = (
                    history.shape[1] * history.shape[2] - 1
                    if anchor_conditioning is None
                    else anchor_conditioning.shape[1]
                )
                if self.config.lag_anchor_crossfit:
                    if self.config.lag_anchor_test_mode == "predictive_risk":
                        anchor_statistics[edge] = (
                            cross_fitted_predictive_risk_p_value(
                                current=current,
                                history=history,
                                edge=edge,
                                blocks=(nuisance, evidence, confirmation),
                                ridge_alpha=self.config.lag_anchor_ridge_alpha,
                                max_lag=base_result.max_lag,
                                conditioning_override=anchor_conditioning,
                            )
                        )
                    else:
                        anchor_statistics[edge] = (
                            cross_fitted_lag_anchor_p_value(
                            current=current,
                            history=history,
                            edge=edge,
                            blocks=(nuisance, evidence, confirmation),
                            ridge_alpha=self.config.lag_anchor_ridge_alpha,
                            max_lag=base_result.max_lag,
                            conditioning_override=anchor_conditioning,
                            require_consistent_direction=(
                                self.config.lag_anchor_require_consistent_direction
                            ),
                            nuisance_model=self.config.lag_anchor_nuisance_model,
                            nonlinear_max_iter=(
                                self.config.lag_anchor_nonlinear_max_iter
                            ),
                            nonlinear_learning_rate=(
                                self.config.lag_anchor_nonlinear_learning_rate
                            ),
                            nonlinear_max_leaf_nodes=(
                                self.config.lag_anchor_nonlinear_max_leaf_nodes
                            ),
                            nonlinear_min_samples_leaf=(
                                self.config.lag_anchor_nonlinear_min_samples_leaf
                            ),
                            nonlinear_l2_regularization=(
                                self.config.lag_anchor_nonlinear_l2_regularization
                            ),
                            fold_aggregation=(
                                self.config.lag_anchor_fold_aggregation
                            ),
                        )
                        )
                else:
                    anchor_statistics[edge] = orthogonal_lag_anchor_p_value(
                        current=current,
                        history=history,
                        edge=edge,
                        nuisance=nuisance,
                        evidence=evidence,
                        confirmation=confirmation,
                        ridge_alpha=self.config.lag_anchor_ridge_alpha,
                        max_lag=base_result.max_lag,
                        conditioning_override=anchor_conditioning,
                    )

        ordered_anchor = sorted(anchor_statistics)
        anchor_p_values = np.asarray(
            [anchor_statistics[edge][0] for edge in ordered_anchor], dtype=float
        )
        if self.config.lag_anchor_correction == "fixed":
            anchor_rejected = anchor_p_values <= float(
                self.config.lag_anchor_alpha
            )
            anchor_cutoff = float(self.config.lag_anchor_alpha)
            anchor_k = int(np.count_nonzero(anchor_rejected))
        elif anchor_p_values.size:
            anchor_rejected, anchor_cutoff, anchor_k = benjamini_hochberg(
                anchor_p_values,
                self.config.lag_anchor_correction_q,
            )
            anchor_rejected &= anchor_p_values <= float(
                self.config.lag_anchor_alpha
            )
            anchor_k = int(np.count_nonzero(anchor_rejected))
            anchor_cutoff = min(
                float(anchor_cutoff), float(self.config.lag_anchor_alpha)
            )
        else:
            anchor_rejected = np.zeros(0, dtype=bool)
            anchor_cutoff = 0.0
            anchor_k = 0
        anchor_rescued = {
            edge
            for edge, keep in zip(ordered_anchor, anchor_rejected)
            if keep
        }
        selected = set(shield_result.bh_predicted_edges) | anchor_rescued
        edge_results = {}
        for edge, result in shield_result.edge_results.items():
            diagnostics = dict(result.nuisance_diagnostics)
            eligible = edge in anchor_statistics
            p_value, z_score, bandwidth = anchor_statistics.get(
                edge, (1.0, 0.0, 0)
            )
            diagnostics.update(
                {
                    "mechatlas_lag_anchor_active": 1.0,
                    "mechatlas_lag_anchor_eligible": float(eligible),
                    "mechatlas_lag_anchor_alpha": float(self.config.lag_anchor_alpha),
                    "mechatlas_lag_anchor_correction": self.config.lag_anchor_correction,
                    "mechatlas_lag_anchor_correction_q": (
                        self.config.lag_anchor_correction_q
                    ),
                    "mechatlas_lag_anchor_correction_cutoff": anchor_cutoff,
                    "mechatlas_lag_anchor_correction_k": float(anchor_k),
                    "mechatlas_lag_anchor_crossfit": float(
                        self.config.lag_anchor_crossfit
                    ),
                    "mechatlas_lag_anchor_nuisance_model": (
                        self.config.lag_anchor_nuisance_model
                    ),
                    "mechatlas_lag_anchor_fold_aggregation": (
                        self.config.lag_anchor_fold_aggregation
                    ),
                    "mechatlas_lag_anchor_test_mode": self.config.lag_anchor_test_mode,
                    "mechatlas_lag_anchor_max_conditions": float(
                        self.config.lag_anchor_max_conditions
                        if self.config.lag_anchor_max_conditions is not None
                        else -1
                    ),
                    "mechatlas_lag_anchor_adaptive_conditions": float(
                        self.config.lag_anchor_adaptive_conditions
                    ),
                    "mechatlas_lag_anchor_condition_budget": float(
                        anchor_condition_budget
                        if anchor_condition_budget is not None
                        else -1
                    ),
                    "mechatlas_lag_anchor_condition_rank": (
                        self.config.lag_anchor_condition_rank
                    ),
                    "mechatlas_lag_anchor_condition_count": float(
                        anchor_condition_counts.get(edge, 0)
                    ),
                    "mechatlas_lag_anchor_require_consistent_direction": float(
                        self.config.lag_anchor_require_consistent_direction
                    ),
                    "mechatlas_lag_anchor_p_one_sided": p_value,
                    "mechatlas_lag_anchor_z_score": z_score,
                    "mechatlas_lag_anchor_hac_bandwidth": float(bandwidth),
                    "mechatlas_lag_anchor_rescued": float(edge in anchor_rescued),
                    "mechatlas_lag_anchor_selected": float(edge in selected),
                }
            )
            edge_results[edge] = replace(
                result,
                nuisance_diagnostics=diagnostics,
                fit_digest=_digest(
                    result.fit_digest,
                    "orthogonal_lag_anchor",
                    asdict(self.config),
                    p_value,
                    anchor_cutoff,
                    edge in anchor_rescued,
                ),
            )

        return GraphDiscoveryResult(
            predicted_edges=set(selected),
            bh_predicted_edges=set(selected),
            edge_results=edge_results,
            by_cutoff=shield_result.by_cutoff,
            by_k=len(selected),
            bh_cutoff=anchor_cutoff,
            bh_k=len(selected),
            q=shield_result.q,
            max_lag=shield_result.max_lag,
            n_variables=shield_result.n_variables,
            split_indices=shield_result.split_indices,
        )

    def metadata(self) -> dict[str, object]:
        return asdict(self.config)
