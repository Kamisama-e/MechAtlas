from __future__ import annotations

from dataclasses import asdict, dataclass, replace
import math
from typing import Callable

import numpy as np
from sklearn.linear_model import Ridge

from .base import fit_scaler
from .screening import ConfirmationConfig, ConfirmationStage
from .sparse import SparseCandidateEstimator, SparseConfig, _digest
from .splits import candidate_design, lagged_history
from .statistics import (
    benjamini_hochberg,
    default_hac_bandwidth,
    hac_score_test,
)
from .types import Edge, GraphDiscoveryResult


@dataclass(frozen=True)
class MechAtlasConfig:
    confirmation: ConfirmationConfig
    alpha: float = 0.05
    ridge_alpha: float = 3.0
    min_max_lag: int = 2
    rescue_semantic_alpha: float | None = 0.15
    rescue_min_stable_blocks: int = 3
    rescue_min_normalized_norm: float = 0.5
    lag_anchor_alpha: float | None = 0.05
    lag_anchor_correction_q: float = 0.10
    lag_anchor_ridge_alpha: float = 3.0
    lag_anchor_semantic_alpha: float | None = 0.20
    lag_anchor_min_stable_blocks: int = 2
    lag_anchor_min_normalized_norm: float = 0.2
    lag_anchor_max_conditions: int = 3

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
        if not 0.0 < self.lag_anchor_correction_q < 1.0:
            raise ValueError("lag_anchor_correction_q must lie in (0, 1)")
        if self.lag_anchor_ridge_alpha < 0.0:
            raise ValueError("lag_anchor_ridge_alpha must be nonnegative")
        if (
            self.lag_anchor_semantic_alpha is not None
            and not 0.0 < self.lag_anchor_semantic_alpha < 1.0
        ):
            raise ValueError("lag_anchor_semantic_alpha must lie in (0, 1)")
        if not 1 <= self.lag_anchor_min_stable_blocks <= 3:
            raise ValueError("lag_anchor_min_stable_blocks must be between 1 and 3")
        if not 0.0 <= self.lag_anchor_min_normalized_norm <= 1.0:
            raise ValueError("lag_anchor_min_normalized_norm must lie in [0, 1]")
        if self.lag_anchor_max_conditions < 0:
            raise ValueError("lag_anchor_max_conditions must be nonnegative")


def _center(values: np.ndarray) -> np.ndarray:
    array = np.asarray(values, dtype=float).reshape(-1)
    return array - float(np.mean(array))


def sparse_lag_conditioning(
    *,
    history: np.ndarray,
    edge: Edge,
    edge_results: dict[Edge, object],
    max_conditions: int,
) -> np.ndarray:
    """Build a K2C-ranked lagged conditioning set for cross-fitted anchor testing."""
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
    ranked = sorted(
        candidates,
        key=lambda item: (-float(getattr(item[1], "z_score")), item[0]),
    )
    for candidate, _ in ranked[:max_conditions]:
        columns.add(candidate[0] * max_lag + candidate[2] - 1)
    candidate_column = source * max_lag + lag - 1
    columns.discard(candidate_column)
    ordered = sorted(columns)
    if not ordered:
        return np.empty((history.shape[0], 0), dtype=float)
    return flat[:, ordered]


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


def cross_fitted_lag_anchor_p_value(
    *,
    current: np.ndarray,
    history: np.ndarray,
    edge: Edge,
    blocks: tuple[np.ndarray, ...],
    ridge_alpha: float,
    max_lag: int,
    conditioning: np.ndarray,
) -> tuple[float, float, int]:
    """Use every chronological block once as an out-of-fit anchor test."""
    source, target, lag = edge
    y, z, _ = candidate_design(
        current,
        history,
        source=source,
        target=target,
        lag=lag,
    )
    fold_z: list[float] = []
    fold_weights: list[float] = []
    bandwidths: list[int] = []
    for test_index, test in enumerate(blocks):
        train = np.concatenate(
            [block for index, block in enumerate(blocks) if index != test_index]
        )
        c_mean, c_scale = fit_scaler(conditioning[train])
        design = (conditioning - c_mean) / c_scale
        y_model = Ridge(alpha=ridge_alpha).fit(design[train], y[train])
        z_model = Ridge(alpha=ridge_alpha).fit(design[train], z[train])
        residual_y = y - y_model.predict(design)
        residual_z = z - z_model.predict(design)
        train_mean = float(
            np.mean(_center(residual_y[train]) * _center(residual_z[train]))
        )
        direction = 1.0 if train_mean >= 0.0 else -1.0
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
    weights = np.asarray(fold_weights, dtype=float)
    z_values = np.asarray(fold_z, dtype=float)
    combined_z = float(
        np.dot(weights, z_values) / math.sqrt(float(np.dot(weights, weights)))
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
    """Admit only sparse-regime candidates excluded by the strict screen."""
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
    """Return whether a stable screen candidate may enter the contemporaneous shield."""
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
    """Direct K2C witness with contemporaneous shield and cross-fitted lag anchor."""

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

    def discover(self, data: np.ndarray) -> GraphDiscoveryResult:
        base_result = ConfirmationStage(
            self.config.confirmation,
            sparse_factory=self.sparse_factory,
        ).discover(data)
        anchor_active = self.config.lag_anchor_alpha is not None
        shield_active = bool(base_result.max_lag >= self.config.min_max_lag)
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
                rescue_eligible = strong_rescue_eligible(
                    screened=bool(
                        diagnostics.get("mechatlas_confirmation_screened", 0.0) > 0.5
                    ),
                    diagnostics=diagnostics,
                    semantic_alpha=self.config.rescue_semantic_alpha,
                    min_stable_blocks=self.config.rescue_min_stable_blocks,
                    min_normalized_norm=self.config.rescue_min_normalized_norm,
                )
                tested = bool(edge in base_selected or rescue_eligible)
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
                        "mechatlas_instantaneous_shield_tested": float(tested),
                        "mechatlas_instantaneous_shield_alpha": self.config.alpha,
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
        for edge, result in shield_result.edge_results.items():
            diagnostics = dict(result.nuisance_diagnostics)
            if lag_anchor_eligible(
                diagnostics=diagnostics,
                semantic_alpha=self.config.lag_anchor_semantic_alpha,
                min_stable_blocks=self.config.lag_anchor_min_stable_blocks,
                min_normalized_norm=self.config.lag_anchor_min_normalized_norm,
            ):
                anchor_conditioning = sparse_lag_conditioning(
                    history=history,
                    edge=edge,
                    edge_results=shield_result.edge_results,
                    max_conditions=self.config.lag_anchor_max_conditions,
                )
                anchor_condition_counts[edge] = anchor_conditioning.shape[1]
                anchor_statistics[edge] = cross_fitted_lag_anchor_p_value(
                    current=current,
                    history=history,
                    edge=edge,
                    blocks=(nuisance, evidence, confirmation),
                    ridge_alpha=self.config.lag_anchor_ridge_alpha,
                    max_lag=base_result.max_lag,
                    conditioning=anchor_conditioning,
                )

        ordered_anchor = sorted(anchor_statistics)
        anchor_p_values = np.asarray(
            [anchor_statistics[edge][0] for edge in ordered_anchor], dtype=float
        )
        if anchor_p_values.size:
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
                    "mechatlas_lag_anchor_correction_q": (
                        self.config.lag_anchor_correction_q
                    ),
                    "mechatlas_lag_anchor_correction_cutoff": anchor_cutoff,
                    "mechatlas_lag_anchor_correction_k": float(anchor_k),
                    "mechatlas_lag_anchor_max_conditions": float(
                        self.config.lag_anchor_max_conditions
                    ),
                    "mechatlas_lag_anchor_condition_count": float(
                        anchor_condition_counts.get(edge, 0)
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
