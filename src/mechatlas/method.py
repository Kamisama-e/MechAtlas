from __future__ import annotations

import hashlib
from dataclasses import asdict, replace
from typing import Mapping, Sequence

import numpy as np

from .atlas import (
    AugmentedFeatureMap,
    AtlasFeatureMap,
    ResponseAtlas,
)
from .shield import MechAtlasConfig, NativeDiscoveryView
from .sparse import SparseConfig, SparseCandidateEstimator
from .types import Edge, GraphDiscoveryResult


class AtlasCandidateEstimator(SparseCandidateEstimator):
    """Append one fixed response atlas to every source-lag feature group."""

    def __init__(self, config: SparseConfig, atlas: ResponseAtlas):
        super().__init__(config)
        self.atlas = atlas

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
        native_map, native_features = super()._candidate_feature_block(
            history=history,
            source=source,
            lag=lag,
            profile=profile,
            edge_seed=edge_seed,
            nuisance=nuisance,
        )
        if self.atlas.config.rank == 0:
            return native_map, native_features
        atlas_map = AtlasFeatureMap(self.atlas)
        atlas_features = atlas_map.fit_transform(
            history[:, source, lag - 1], native_features, nuisance
        )
        return (
            AugmentedFeatureMap(native_map, atlas_map),
            np.column_stack((native_features, atlas_features)),
        )

    def metadata(self) -> dict[str, object]:
        return {
            "estimator": asdict(self.config),
            "atlas": self.atlas.metadata(),
            "graph_owner": "MechAtlas",
            "forbidden_inputs": [
                "external edge or candidate proposal",
                "encoder graph or head score",
                "edge direction or lag metadata",
                "benchmark identity or truth",
            ],
        }


class AtlasDiscoveryView:
    """Run MechAtlas with native and atlas-residual coordinates."""

    def __init__(
        self, config: MechAtlasConfig, atlas: ResponseAtlas
    ) -> None:
        config.validate()
        self.config = config
        self.atlas = atlas

    def discover(
        self,
        data: np.ndarray,
        profiles: Mapping[Edge | str, Sequence[float]] | None = None,
    ) -> GraphDiscoveryResult:
        estimator = NativeDiscoveryView(
            self.config,
            sparse_factory=lambda sparse: (
                AtlasCandidateEstimator(sparse, self.atlas)
            ),
        )
        return estimator.discover(data, profiles)

    def metadata(self) -> dict[str, object]:
        return {
            "discovery": asdict(self.config),
            "atlas": self.atlas.metadata(),
            "graph_owner": "MechAtlas",
        }


class MechAtlas:
    """Require agreement between matched native and atlas-augmented views."""

    def __init__(self, config: MechAtlasConfig, atlas: ResponseAtlas) -> None:
        config.validate()
        self.config = config
        self.atlas = atlas
        self.native_view = NativeDiscoveryView(config)
        self.augmented_view = AtlasDiscoveryView(config, atlas)

    @staticmethod
    def _digest(*values: object) -> str:
        digest = hashlib.sha256()
        for value in values:
            digest.update(repr(value).encode("utf-8"))
        return digest.hexdigest()

    def discover(
        self,
        data: np.ndarray,
        profiles: Mapping[Edge | str, Sequence[float]] | None = None,
    ) -> GraphDiscoveryResult:
        native_result = self.native_view.discover(data, profiles)
        augmented_result = self.augmented_view.discover(data, profiles)
        if set(native_result.edge_results) != set(augmented_result.edge_results):
            raise ValueError("native and augmented candidate universes differ")
        ordered = sorted(native_result.edge_results)
        edge_results = {}
        for edge in ordered:
            native_edge = native_result.edge_results[edge]
            augmented_edge = augmented_result.edge_results[edge]
            native_score = 1.0 - float(native_edge.p_one_sided)
            augmented_score = 1.0 - float(augmented_edge.p_one_sided)
            score = min(native_score, augmented_score)
            diagnostics = dict(augmented_edge.nuisance_diagnostics)
            diagnostics.update(
                {
                    "mechatlas_native_support": bool(
                        edge in native_result.bh_predicted_edges
                    ),
                    "mechatlas_augmented_support": bool(
                        edge in augmented_result.bh_predicted_edges
                    ),
                    "mechatlas_score_rule": "minimum_of_matched_view_support",
                    "causal_decision_owner": "MechAtlas",
                }
            )
            edge_results[edge] = replace(
                augmented_edge,
                score_mean=score,
                z_score=score,
                p_one_sided=float(1.0 - score),
                p_two_sided=float(1.0 - score),
                nuisance_diagnostics=diagnostics,
                fit_digest=self._digest(
                    native_edge.fit_digest,
                    augmented_edge.fit_digest,
                    "mechatlas_native_augmented_minimum",
                ),
            )
        predicted = native_result.predicted_edges & augmented_result.predicted_edges
        bh_predicted = (
            native_result.bh_predicted_edges & augmented_result.bh_predicted_edges
        )
        return replace(
            augmented_result,
            predicted_edges=predicted,
            bh_predicted_edges=bh_predicted,
            edge_results=edge_results,
            by_k=len(predicted),
            bh_k=len(bh_predicted),
            by_cutoff=min(native_result.by_cutoff, augmented_result.by_cutoff),
            bh_cutoff=min(native_result.bh_cutoff, augmented_result.bh_cutoff),
        )

    def metadata(self) -> dict[str, object]:
        return {
            "decision_mode": "native_augmented_intersection",
            "score_rule": "minimum_of_matched_view_support",
            "graph_rule": "intersection_of_native_and_augmented_decisions",
            "causal_decision_owner": "MechAtlas",
            "atlas_digest": self.atlas.digest(),
            "baseline_graph_or_score_usage": "forbidden",
            "external_edge_direction_lag_usage": "forbidden",
        }


__all__ = [
    "AtlasDiscoveryView",
    "AtlasCandidateEstimator",
    "MechAtlas",
]
