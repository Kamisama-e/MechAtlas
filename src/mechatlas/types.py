from __future__ import annotations

from dataclasses import asdict, dataclass
from typing import Dict, List, Set, Tuple

Edge = Tuple[int, int, int]


def edge_key(edge: Edge) -> str:
    return f"{edge[0]},{edge[1]},{edge[2]}"


def edge_from_key(value: str) -> Edge:
    i, j, lag = value.split(",")
    return int(i), int(j), int(lag)


@dataclass(frozen=True)
class EdgeTestResult:
    edge: Edge
    profile: Tuple[float, float, float]
    compiled_weights: Tuple[float, float, float]
    score_mean: float
    long_run_variance: float
    z_score: float
    p_one_sided: float
    p_two_sided: float
    evidence_norm: float
    evidence_train_mse: float
    hac_bandwidth: int
    evidence_coefficients: Tuple[float, ...]
    confirmation_scores: Tuple[float, ...]
    feature_metadata: Dict[str, object]
    nuisance_diagnostics: Dict[str, float]
    degenerate: bool
    nuisance_digest: str
    evidence_digest: str
    fit_digest: str

    def to_dict(self, *, include_raw: bool = False) -> Dict[str, object]:
        result = asdict(self)
        result["edge"] = list(self.edge)
        result["profile"] = list(self.profile)
        result["compiled_weights"] = list(self.compiled_weights)
        if not include_raw:
            result.pop("evidence_coefficients")
            result.pop("confirmation_scores")
            result.pop("feature_metadata")
            result.pop("nuisance_diagnostics")
        return result


@dataclass(frozen=True)
class GraphDiscoveryResult:
    predicted_edges: Set[Edge]
    bh_predicted_edges: Set[Edge]
    edge_results: Dict[Edge, EdgeTestResult]
    by_cutoff: float
    by_k: int
    bh_cutoff: float
    bh_k: int
    q: float
    max_lag: int
    n_variables: int
    split_indices: Dict[str, List[int]]

    def graph_tensor(self, edges: Set[Edge] | None = None) -> List[List[List[int]]]:
        selected = self.predicted_edges if edges is None else edges
        tensor = [
            [[0 for _ in range(self.max_lag)] for _ in range(self.n_variables)]
            for _ in range(self.n_variables)
        ]
        for source, target, lag in selected:
            tensor[source][target][lag - 1] = 1
        return tensor

    def to_dict(self, *, include_raw: bool = False) -> Dict[str, object]:
        payload = {
            "predicted_edges": [list(edge) for edge in sorted(self.predicted_edges)],
            "bh_predicted_edges": [
                list(edge) for edge in sorted(self.bh_predicted_edges)
            ],
            "edge_results": {
                edge_key(edge): value.to_dict(include_raw=include_raw)
                for edge, value in sorted(self.edge_results.items())
            },
            "graph_tensor_source_target_lag": self.graph_tensor(),
            "bh_graph_tensor_source_target_lag": self.graph_tensor(
                self.bh_predicted_edges
            ),
            "by_cutoff": self.by_cutoff,
            "by_k": self.by_k,
            "bh_cutoff": self.bh_cutoff,
            "bh_k": self.bh_k,
            "q": self.q,
            "max_lag": self.max_lag,
            "n_variables": self.n_variables,
            "split_indices": self.split_indices,
        }
        return payload
