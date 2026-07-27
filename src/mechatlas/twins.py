from __future__ import annotations

import hashlib
import math
from dataclasses import dataclass
from types import MappingProxyType
from typing import Iterable, Mapping, Sequence, TypeAlias

import numpy as np

from .programs import (
    CrossingRecord,
    MechanismPrimitive,
    MechanismProgram,
    NoiseLaw,
    ObservationMap,
    ParentFold,
    RegimeLaw,
    SupportCertificate,
    VariableKind,
    canonical_hash,
    validate_complete_crossing,
)


Edge: TypeAlias = tuple[int, int, int]

FINITE_DIFFERENCE_GRID_SIZE = 64
FINITE_DIFFERENCE_STEP = 1.0e-4
FINITE_DIFFERENCE_FLOOR = 1.0e-10
EDGE_MAGNITUDE_MIN = 0.2
EDGE_MAGNITUDE_MAX = 0.8
_CONTRACTION_GAIN = 0.85
_MAX_STABLE_ABSOLUTE_VALUE = 1.0e6
_CONJUGACY_TOLERANCE = 1.0e-5
_SUPPORTED_KINDS = frozenset(
    {VariableKind.REAL, VariableKind.POSITIVE, VariableKind.BOUNDED}
)
_FORBIDDEN_TRANSFORM_STEMS = (
    "clip",
    "filter",
    "differenc",
    "resampl",
    "smooth",
)


def _validate_seed(seed: int, name: str) -> int:
    if isinstance(seed, bool) or not isinstance(seed, (int, np.integer)):
        raise TypeError(f"{name} must be an integer")
    value = int(seed)
    if value < 0:
        raise ValueError(f"{name} must be nonnegative")
    return value


def _derived_seed(seed: int, *coordinates: int) -> int:
    material = [_validate_seed(seed, "seed")]
    material.extend(int(value) & 0xFFFFFFFF for value in coordinates)
    state = np.random.SeedSequence(material).generate_state(1, dtype=np.uint64)
    return int(state[0])


def _array_hash(values: np.ndarray) -> str:
    array = np.ascontiguousarray(values, dtype="<f8")
    digest = hashlib.sha256()
    digest.update(str(array.shape).encode("ascii"))
    digest.update(array.tobytes(order="C"))
    return digest.hexdigest()


def _readonly(values: np.ndarray) -> np.ndarray:
    result = np.asarray(values, dtype=float).copy()
    result.setflags(write=False)
    return result


@dataclass(frozen=True)
class LaggedGraph:
    """A program-independent exact-lag graph with immutable edge weights."""

    n_variables: int
    max_lag: int
    edges: tuple[Edge, ...]
    coefficients: Mapping[Edge, float]
    seed: int

    def __post_init__(self) -> None:
        if self.n_variables < 2:
            raise ValueError("n_variables must be at least two")
        if self.max_lag < 1:
            raise ValueError("max_lag must be positive")
        _validate_seed(self.seed, "graph seed")

        canonical_edges = tuple(
            sorted((int(source), int(target), int(lag)) for source, target, lag in self.edges)
        )
        if not canonical_edges:
            raise ValueError("A lagged graph must contain at least one edge")
        if len(canonical_edges) != len(set(canonical_edges)):
            raise ValueError("Lagged graph edges must be unique")
        for source, target, lag in canonical_edges:
            if not (0 <= source < self.n_variables and 0 <= target < self.n_variables):
                raise ValueError("Edge endpoint is outside the variable universe")
            if source == target:
                raise ValueError("Self edges are forbidden")
            if not (1 <= lag <= self.max_lag):
                raise ValueError("Contemporaneous and out-of-range lags are forbidden")

        raw_coefficients = dict(self.coefficients)
        if set(raw_coefficients) != set(canonical_edges):
            raise ValueError("Every edge must have exactly one coefficient")
        canonical_coefficients: dict[Edge, float] = {}
        for edge in canonical_edges:
            coefficient = float(raw_coefficients[edge])
            magnitude = abs(coefficient)
            if not math.isfinite(coefficient):
                raise ValueError("Edge coefficients must be finite")
            if not EDGE_MAGNITUDE_MIN <= magnitude <= EDGE_MAGNITUDE_MAX:
                raise ValueError("Edge coefficient magnitudes must lie in [0.2, 0.8]")
            canonical_coefficients[edge] = coefficient

        object.__setattr__(self, "edges", canonical_edges)
        object.__setattr__(
            self, "coefficients", MappingProxyType(canonical_coefficients)
        )

    @property
    def support_hash(self) -> str:
        return canonical_hash(
            {
                "n_variables": self.n_variables,
                "max_lag": self.max_lag,
                "edges": [list(edge) for edge in self.edges],
            }
        )

    @property
    def support_lag_hash(self) -> str:
        return self.support_hash

    @property
    def lag_hash(self) -> str:
        return self.support_hash

    @property
    def graph_hash(self) -> str:
        return canonical_hash(
            {
                "support_hash": self.support_hash,
                "coefficients": [
                    [*edge, self.coefficients[edge].hex()] for edge in self.edges
                ],
            }
        )

    @property
    def minimum_absolute_coefficient(self) -> float:
        return min(abs(value) for value in self.coefficients.values())


@dataclass(frozen=True)
class ObservationTransform:
    """A typed pointwise observation bijection and its exact inverse."""

    observation: ObservationMap
    variable_kind: VariableKind
    scale: float = 1.0
    shift: float = 0.0

    def __post_init__(self) -> None:
        try:
            observation = ObservationMap(self.observation)
            variable_kind = VariableKind(self.variable_kind)
        except ValueError as exc:
            raise ValueError("Observation transform must use the closed enum DSL") from exc
        if variable_kind not in _SUPPORTED_KINDS:
            raise ValueError(
                f"Pointwise observation maps are unsupported for {variable_kind.value}"
            )
        if not math.isfinite(self.scale) or self.scale <= 0.0:
            raise ValueError("Observation scale must be finite and positive")
        if not math.isfinite(self.shift):
            raise ValueError("Observation shift must be finite")
        if variable_kind is VariableKind.POSITIVE and self.shift != 0.0:
            raise ValueError("Positive affine unit changes cannot use a shift")
        object.__setattr__(self, "observation", observation)
        object.__setattr__(self, "variable_kind", variable_kind)

    def forward(self, values: np.ndarray | float) -> np.ndarray:
        x = np.asarray(values, dtype=float)
        if self.variable_kind is VariableKind.POSITIVE and np.any(x <= 0.0):
            raise ValueError("Positive observation maps require positive inputs")
        if self.observation is ObservationMap.IDENTITY:
            result = x
        elif self.observation is ObservationMap.AFFINE_UNIT_CHANGE:
            result = self.scale * x + self.shift
        elif self.observation is ObservationMap.BIJECTIVE_SOFTSIGN:
            result = x / (1.0 + np.abs(x))
        elif self.observation is ObservationMap.BIJECTIVE_ASINH:
            result = np.arcsinh(x)
        else:  # pragma: no cover - guarded by the enum conversion above
            raise ValueError(f"Unsupported observation map: {self.observation}")
        if not np.isfinite(result).all():
            raise ValueError("Observation map produced a non-finite value")
        return result

    def inverse(self, values: np.ndarray | float) -> np.ndarray:
        y = np.asarray(values, dtype=float)
        if self.observation is ObservationMap.IDENTITY:
            result = y
        elif self.observation is ObservationMap.AFFINE_UNIT_CHANGE:
            result = (y - self.shift) / self.scale
        elif self.observation is ObservationMap.BIJECTIVE_SOFTSIGN:
            denominator = 1.0 - np.abs(y)
            if np.any(denominator <= 0.0):
                raise ValueError("Softsign inverse input lies outside its image")
            result = y / denominator
        elif self.observation is ObservationMap.BIJECTIVE_ASINH:
            result = np.sinh(y)
        else:  # pragma: no cover - guarded by the enum conversion above
            raise ValueError(f"Unsupported observation map: {self.observation}")
        if not np.isfinite(result).all():
            raise ValueError("Observation inverse produced a non-finite value")
        return result

    def body(self) -> dict[str, str | float]:
        return {
            "observation": self.observation.value,
            "variable_kind": self.variable_kind.value,
            "scale": self.scale.hex(),
            "shift": self.shift.hex(),
        }


@dataclass(frozen=True)
class TwinSequence:
    """One cell in a graph-by-program crossing."""

    cell: str
    graph_label: str
    program_label: str
    graph: LaggedGraph
    program: MechanismProgram
    data: np.ndarray
    latent_data: np.ndarray
    conjugate_data: np.ndarray
    initial_state: np.ndarray
    burn_in: int
    graph_seed: int
    program_seed: int
    simulation_seed: int
    program_runtime_hash: str
    initial_condition_hash: str
    exogenous_noise_hash: str
    observation_noise_hash: str
    support_certificate: SupportCertificate
    pointwise_conjugacy: bool
    conjugacy_round_trip_error: float

    def __post_init__(self) -> None:
        for name in ("data", "latent_data", "conjugate_data", "initial_state"):
            object.__setattr__(self, name, _readonly(getattr(self, name)))
        if self.data.shape != self.latent_data.shape:
            raise ValueError("Observed and latent sequence shapes must agree")
        if self.data.shape != self.conjugate_data.shape:
            raise ValueError("Observed and noiseless conjugate shapes must agree")
        if self.data.ndim != 2 or self.data.shape[1] != self.graph.n_variables:
            raise ValueError("Twin data must have shape [time, variables]")
        if self.initial_state.shape != (self.graph.max_lag, self.graph.n_variables):
            raise ValueError("Initial state must contain exactly max_lag history rows")
        if self.burn_in < 1:
            raise ValueError("A positive burn-in is required")
        if not all(
            np.isfinite(values).all()
            for values in (self.data, self.latent_data, self.conjugate_data)
        ):
            raise ValueError("Twin sequences must be finite")
        if self.support_certificate.graph_hash != self.graph.graph_hash:
            raise ValueError("Support certificate graph hash mismatch")
        if self.support_certificate.program_hash != self.program.program_hash:
            raise ValueError("Support certificate program hash mismatch")
        if self.support_certificate.support_hash != self.graph.support_hash:
            raise ValueError("Support certificate lag/support hash mismatch")
        if self.pointwise_conjugacy and (
            not math.isfinite(self.conjugacy_round_trip_error)
            or self.conjugacy_round_trip_error > _CONJUGACY_TOLERANCE
        ):
            raise ValueError("Pointwise conjugacy inverse check failed")

    @property
    def graph_hash(self) -> str:
        return self.graph.graph_hash

    @property
    def support_hash(self) -> str:
        return self.graph.support_hash

    @property
    def support_lag_hash(self) -> str:
        return self.graph.support_hash

    @property
    def lag_hash(self) -> str:
        return self.graph.support_hash

    @property
    def program_hash(self) -> str:
        return self.program.program_hash

    @property
    def noise_hash(self) -> str:
        return self.exogenous_noise_hash

    @property
    def crossing_record(self) -> CrossingRecord:
        return CrossingRecord(self.program_hash, self.graph_hash, replica=0)


@dataclass(frozen=True)
class MechanismTwinBlock:
    """A complete G1/P1, G1/P2, G2/P1, G2/P2 crossing."""

    graphs: tuple[LaggedGraph, LaggedGraph]
    programs: tuple[MechanismProgram, MechanismProgram]
    sequences: tuple[TwinSequence, TwinSequence, TwinSequence, TwinSequence]
    graph_seed: int
    program_seed: int
    simulation_seed: int

    def __post_init__(self) -> None:
        if len({graph.support_hash for graph in self.graphs}) != 2:
            raise ValueError("G1 and G2 must have distinct exact-lag supports")
        if len({program.program_hash for program in self.programs}) != 2:
            raise ValueError("P1 and P2 must be distinct programs")
        expected_cells = ("G1/P1", "G1/P2", "G2/P1", "G2/P2")
        if tuple(sequence.cell for sequence in self.sequences) != expected_cells:
            raise ValueError("Twin block cells must use canonical graph-major order")
        validate_complete_crossing(self.crossing_records, replicas_per_cell=1)
        if len({item.initial_condition_hash for item in self.sequences}) != 4:
            raise ValueError("Every crossing cell requires an independent initial state")
        if len({item.exogenous_noise_hash for item in self.sequences}) != 4:
            raise ValueError("Every crossing cell requires independent process noise")
        if len({item.observation_noise_hash for item in self.sequences}) != 4:
            raise ValueError("Every crossing cell requires independent observation noise")
        for graph_index, graph in enumerate(self.graphs):
            pair = self.sequences[2 * graph_index : 2 * graph_index + 2]
            if any(item.graph_hash != graph.graph_hash for item in pair):
                raise ValueError("A same-graph twin pair changed its graph hash")
            if {item.support_hash for item in pair} != {graph.support_hash}:
                raise ValueError("A same-graph twin pair changed exact lag support")
            if any(item.graph.coefficients != graph.coefficients for item in pair):
                raise ValueError("A same-graph twin pair changed edge coefficients")

    @property
    def crossing_records(self) -> tuple[CrossingRecord, ...]:
        return tuple(sequence.crossing_record for sequence in self.sequences)

    @property
    def support_certificates(self) -> tuple[SupportCertificate, ...]:
        return tuple(sequence.support_certificate for sequence in self.sequences)

    @property
    def cells(self) -> Mapping[str, TwinSequence]:
        return MappingProxyType({item.cell: item for item in self.sequences})


def validate_transform_pipeline(
    transforms: Iterable[str | ObservationMap],
) -> tuple[ObservationMap, ...]:
    """Accept only pointwise observation opcodes from the closed enum DSL."""

    validated: list[ObservationMap] = []
    for raw in transforms:
        value = raw.value if isinstance(raw, ObservationMap) else str(raw)
        normalized = value.strip().lower().replace("-", "_")
        if any(stem in normalized for stem in _FORBIDDEN_TRANSFORM_STEMS):
            raise ValueError(f"Forbidden non-pointwise transform: {value}")
        try:
            validated.append(ObservationMap(normalized))
        except ValueError as exc:
            raise ValueError(f"Transform is outside the closed observation DSL: {value}") from exc
    return tuple(validated)


def _reject_external_postprocessing(postprocessing: Iterable[str]) -> None:
    materialized = tuple(postprocessing)
    validate_transform_pipeline(materialized)
    if materialized:
        raise ValueError(
            "External postprocessing is forbidden; observation maps belong in the program"
        )


def sample_lagged_graph(
    *,
    seed: int,
    n_variables: int,
    max_lag: int,
    density: float,
) -> LaggedGraph:
    """Sample support, lags, signs, and magnitudes without a program input."""

    seed = _validate_seed(seed, "graph seed")
    if n_variables < 2:
        raise ValueError("n_variables must be at least two")
    if max_lag < 1:
        raise ValueError("max_lag must be positive")
    if not math.isfinite(density) or not 0.0 < density <= 1.0:
        raise ValueError("density must lie in (0, 1]")
    universe = tuple(
        (source, target, lag)
        for source in range(n_variables)
        for target in range(n_variables)
        if source != target
        for lag in range(1, max_lag + 1)
    )
    edge_count = min(len(universe), max(1, int(round(density * len(universe)))))
    rng = np.random.default_rng(seed)
    selected = np.sort(rng.choice(len(universe), size=edge_count, replace=False))
    edges = tuple(universe[int(index)] for index in selected)
    magnitudes = rng.uniform(EDGE_MAGNITUDE_MIN, EDGE_MAGNITUDE_MAX, size=edge_count)
    signs = np.where(rng.random(edge_count) < 0.5, -1.0, 1.0)
    coefficients = {
        edge: float(sign * magnitude)
        for edge, sign, magnitude in zip(edges, signs, magnitudes, strict=True)
    }
    return LaggedGraph(
        n_variables=n_variables,
        max_lag=max_lag,
        edges=edges,
        coefficients=coefficients,
        seed=seed,
    )


def _sample_graph_pair(
    *, graph_seed: int, n_variables: int, max_lag: int, density: float
) -> tuple[LaggedGraph, LaggedGraph]:
    first_seed = _derived_seed(graph_seed, 0)
    first = sample_lagged_graph(
        seed=first_seed,
        n_variables=n_variables,
        max_lag=max_lag,
        density=density,
    )
    for attempt in range(32):
        second_seed = _derived_seed(graph_seed, 1, attempt)
        second = sample_lagged_graph(
            seed=second_seed,
            n_variables=n_variables,
            max_lag=max_lag,
            density=density,
        )
        if second.support_hash != first.support_hash:
            return first, second
    raise ValueError("Unable to sample distinct G1 and G2 exact-lag supports")


def evaluate_mechanism(
    primitive: MechanismPrimitive, values: np.ndarray | float
) -> np.ndarray:
    """Evaluate one closed, total, one-parent mechanism primitive."""

    try:
        primitive = MechanismPrimitive(primitive)
    except ValueError as exc:
        raise ValueError("Mechanism primitive is outside the closed DSL") from exc
    x = np.asarray(values, dtype=float)
    if primitive is MechanismPrimitive.LINEAR:
        result = x
    elif primitive is MechanismPrimitive.TANH:
        result = np.tanh(x)
    elif primitive is MechanismPrimitive.SOFTSIGN:
        result = x / (1.0 + np.abs(x))
    elif primitive is MechanismPrimitive.SINE:
        result = np.sin(x)
    elif primitive is MechanismPrimitive.SMOOTH_THRESHOLD:
        result = 0.5 * (np.tanh(x - 0.5) + np.tanh(x + 0.5))
    elif primitive is MechanismPrimitive.RATIONAL_SATURATION:
        result = x / np.sqrt(1.0 + x * x)
    else:  # pragma: no cover - exhaustive enum handling
        raise ValueError(f"Unsupported mechanism primitive: {primitive}")
    if not np.isfinite(result).all():
        raise ValueError("Mechanism primitive produced a non-finite value")
    return result


def typed_finite_difference_grid(variable_kind: VariableKind) -> np.ndarray:
    """Return the fixed 64-point audit grid for a continuous variable type."""

    variable_kind = VariableKind(variable_kind)
    if variable_kind is VariableKind.REAL:
        grid = np.linspace(-2.0, 2.0, FINITE_DIFFERENCE_GRID_SIZE)
    elif variable_kind is VariableKind.POSITIVE:
        grid = np.geomspace(0.1, 4.0, FINITE_DIFFERENCE_GRID_SIZE)
    elif variable_kind is VariableKind.BOUNDED:
        grid = np.linspace(-0.9, 0.9, FINITE_DIFFERENCE_GRID_SIZE)
    else:
        raise ValueError(
            f"A finite-difference conjugacy grid is invalid for {variable_kind.value}"
        )
    grid.setflags(write=False)
    return grid


def _program_types(
    program: MechanismProgram, variable_kinds: Sequence[VariableKind]
) -> tuple[dict[VariableKind, object], tuple[VariableKind, ...]]:
    kinds = tuple(VariableKind(kind) for kind in variable_kinds)
    if not kinds:
        raise ValueError("At least one variable type is required")
    unsupported = sorted({kind.value for kind in kinds if kind not in _SUPPORTED_KINDS})
    if unsupported:
        raise ValueError(f"Unsupported non-continuous variable kinds: {unsupported}")
    type_programs = {item.variable_kind: item for item in program.type_programs}
    missing = sorted({kind.value for kind in kinds if kind not in type_programs})
    if missing:
        raise ValueError(f"Program is not total over requested variable kinds: {missing}")
    return type_programs, kinds


def _runtime_transforms(
    program: MechanismProgram,
    variable_kinds: Sequence[VariableKind],
    program_seed: int,
) -> tuple[tuple[ObservationTransform, ...], str]:
    type_programs, kinds = _program_types(program, variable_kinds)
    transforms: list[ObservationTransform] = []
    program_coordinate = int(program.program_hash[:8], 16)
    for variable, kind in enumerate(kinds):
        observation = type_programs[kind].observation
        if observation is ObservationMap.AFFINE_UNIT_CHANGE:
            rng = np.random.default_rng(
                _derived_seed(program_seed, program_coordinate, variable)
            )
            scale = float(rng.uniform(0.75, 1.25))
            shift = 0.0 if kind is VariableKind.POSITIVE else float(rng.uniform(-0.25, 0.25))
        else:
            scale = 1.0
            shift = 0.0
        transforms.append(
            ObservationTransform(
                observation=observation,
                variable_kind=kind,
                scale=scale,
                shift=shift,
            )
        )
    runtime_hash = canonical_hash(
        {
            "program_hash": program.program_hash,
            "program_seed": program_seed,
            "variable_kinds": [kind.value for kind in kinds],
            "transforms": [transform.body() for transform in transforms],
        }
    )
    return tuple(transforms), runtime_hash


def _validate_pointwise_conjugacy(
    transforms: Sequence[ObservationTransform],
) -> float:
    maximum_error = 0.0
    for transform in transforms:
        grid = typed_finite_difference_grid(transform.variable_kind)
        forward = transform.forward(grid)
        restored = transform.inverse(forward)
        error = float(np.max(np.abs(restored - grid)))
        maximum_error = max(maximum_error, error)
        delta = FINITE_DIFFERENCE_STEP
        forward_slope = np.abs(
            transform.forward(grid + delta) - transform.forward(grid - delta)
        ) / (2.0 * delta)
        inverse_slope = np.abs(
            transform.inverse(forward + delta) - transform.inverse(forward - delta)
        ) / (2.0 * delta)
        if (
            not np.isfinite(forward_slope).all()
            or not np.isfinite(inverse_slope).all()
            or float(np.min(forward_slope)) <= 0.0
            or float(np.min(inverse_slope)) <= 0.0
        ):
            raise ValueError("C2 requires a pointwise bijection with finite Jacobians")
    if maximum_error > _CONJUGACY_TOLERANCE:
        raise ValueError("C2 observation inverse failed its fixed-grid round trip")
    return maximum_error


def _target_link(values: np.ndarray | float, kind: VariableKind) -> np.ndarray:
    raw = np.asarray(values, dtype=float)
    if kind is VariableKind.REAL:
        return raw
    if kind is VariableKind.POSITIVE:
        return np.logaddexp(0.0, raw) + 0.05
    if kind is VariableKind.BOUNDED:
        return np.tanh(raw)
    raise ValueError(f"No stable continuous target link for {kind.value}")


def _initial_state(
    rng: np.random.Generator,
    max_lag: int,
    variable_kinds: Sequence[VariableKind],
) -> np.ndarray:
    state = np.empty((max_lag, len(variable_kinds)), dtype=float)
    for variable, kind in enumerate(variable_kinds):
        if kind is VariableKind.REAL:
            state[:, variable] = rng.normal(0.0, 0.35, size=max_lag)
        elif kind is VariableKind.POSITIVE:
            state[:, variable] = rng.lognormal(0.0, 0.25, size=max_lag)
        elif kind is VariableKind.BOUNDED:
            state[:, variable] = rng.uniform(-0.5, 0.5, size=max_lag)
        else:  # pragma: no cover - validated before sampling
            raise ValueError(f"Unsupported initial-state type: {kind.value}")
    return state


def _standardized_noise(
    rng: np.random.Generator, law: NoiseLaw, shape: tuple[int, int]
) -> np.ndarray:
    law = NoiseLaw(law)
    if law in {NoiseLaw.GAUSSIAN, NoiseLaw.HETEROSKEDASTIC_GAUSSIAN}:
        return rng.normal(size=shape)
    if law is NoiseLaw.LAPLACE:
        return rng.laplace(scale=1.0 / math.sqrt(2.0), size=shape)
    if law is NoiseLaw.STUDENT_T:
        degrees_of_freedom = 5.0
        variance_normalizer = math.sqrt(
            (degrees_of_freedom - 2.0) / degrees_of_freedom
        )
        return rng.standard_t(degrees_of_freedom, size=shape) * variance_normalizer
    raise ValueError(f"Unsupported noise law: {law}")


def _regime_amplitude(
    law: RegimeLaw,
    *,
    time_index: int,
    total_steps: int,
    edge_index: int,
    program_seed: int,
) -> float:
    law = RegimeLaw(law)
    if law is RegimeLaw.STATIONARY:
        return 1.0
    if law is RegimeLaw.SUPPORT_FIXED_AMPLITUDE_SWITCH:
        period = max(4, total_steps // 4)
        phase = _derived_seed(program_seed, edge_index, 31) % period
        return 0.75 if ((time_index + phase) // period) % 2 == 0 else 1.25
    if law is RegimeLaw.SMOOTH_DRIFT:
        phase_fraction = (_derived_seed(program_seed, edge_index, 47) % 10000) / 10000.0
        phase = 2.0 * math.pi * phase_fraction
        return 1.0 + 0.2 * math.sin(
            2.0 * math.pi * time_index / max(8, total_steps) + phase
        )
    raise ValueError(f"Unsupported regime law: {law}")


def _minimum_regime_amplitude(law: RegimeLaw) -> float:
    if law is RegimeLaw.STATIONARY:
        return 1.0
    if law is RegimeLaw.SUPPORT_FIXED_AMPLITUDE_SWITCH:
        return 0.75
    if law is RegimeLaw.SMOOTH_DRIFT:
        return 0.8
    raise ValueError(f"Unsupported regime law: {law}")


def _incoming_edges(graph: LaggedGraph) -> tuple[tuple[tuple[int, Edge], ...], ...]:
    incoming: list[list[tuple[int, Edge]]] = [
        [] for _ in range(graph.n_variables)
    ]
    for edge_index, edge in enumerate(graph.edges):
        incoming[edge[1]].append((edge_index, edge))
    return tuple(tuple(items) for items in incoming)


def _fold_normalizers(
    graph: LaggedGraph, parent_fold: ParentFold
) -> tuple[float, ...]:
    normalizers: list[float] = []
    incoming = _incoming_edges(graph)
    for items in incoming:
        absolute_sum = sum(abs(graph.coefficients[edge]) for _, edge in items)
        contraction = max(1.0, absolute_sum / _CONTRACTION_GAIN)
        if parent_fold is ParentFold.SIGNED_SUM:
            normalizer = contraction
        elif parent_fold is ParentFold.DEGREE_NORMALIZED_SUM:
            normalizer = max(1.0, math.sqrt(len(items))) * contraction
        else:
            raise ValueError(f"Unsupported parent fold: {parent_fold}")
        normalizers.append(normalizer)
    return tuple(normalizers)


def build_support_certificate(
    *,
    graph: LaggedGraph,
    program: MechanismProgram,
    variable_kinds: Sequence[VariableKind],
    program_seed: int,
    pointwise_conjugacy: bool,
) -> SupportCertificate:
    """Audit every sampled edge on the fixed typed finite-difference grid."""

    type_programs, kinds = _program_types(program, variable_kinds)
    transforms, _ = _runtime_transforms(program, kinds, program_seed)
    if pointwise_conjugacy:
        _validate_pointwise_conjugacy(transforms)
    normalizers = _fold_normalizers(graph, program.parent_fold)
    amplitude = _minimum_regime_amplitude(program.regime_law)
    edge_effects: list[float] = []
    delta = FINITE_DIFFERENCE_STEP
    for edge in graph.edges:
        source, target, _lag = edge
        grid = typed_finite_difference_grid(kinds[source])
        lower = grid - delta
        upper = grid + delta
        coefficient = graph.coefficients[edge]
        primitive = type_programs[kinds[target]].mechanism
        lower_parent = evaluate_mechanism(primitive, lower)
        upper_parent = evaluate_mechanism(primitive, upper)
        scale = coefficient * amplitude / normalizers[target]
        lower_target = _target_link(scale * lower_parent, kinds[target])
        upper_target = _target_link(scale * upper_parent, kinds[target])
        lower_output = transforms[target].forward(lower_target)
        upper_output = transforms[target].forward(upper_target)
        lower_input = transforms[source].forward(lower)
        upper_input = transforms[source].forward(upper)
        denominator = np.abs(upper_input - lower_input)
        slopes = np.abs(upper_output - lower_output) / denominator
        effect = float(np.max(slopes))
        if not math.isfinite(effect) or effect <= FINITE_DIFFERENCE_FLOOR:
            raise ValueError(
                f"Sampled edge {edge} failed its finite-difference certificate"
            )
        edge_effects.append(effect)
    return SupportCertificate(
        program_hash=program.program_hash,
        graph_hash=graph.graph_hash,
        support_hash=graph.support_hash,
        minimum_absolute_coefficient=graph.minimum_absolute_coefficient,
        minimum_finite_difference_effect=min(edge_effects),
    )


def _simulate_sequence(
    *,
    graph: LaggedGraph,
    program: MechanismProgram,
    variable_kinds: Sequence[VariableKind],
    n_steps: int,
    burn_in: int,
    noise_scale: float,
    observation_noise_scale: float,
    program_seed: int,
    simulation_seed: int,
    pointwise_conjugacy: bool,
    graph_label: str,
    program_label: str,
) -> TwinSequence:
    type_programs, kinds = _program_types(program, variable_kinds)
    transforms, runtime_hash = _runtime_transforms(program, kinds, program_seed)
    conjugacy_error = (
        _validate_pointwise_conjugacy(transforms) if pointwise_conjugacy else 0.0
    )

    seed_sequence = np.random.SeedSequence(simulation_seed)
    initial_seed, process_seed, observation_seed = seed_sequence.spawn(3)
    initial_rng = np.random.default_rng(initial_seed)
    process_rng = np.random.default_rng(process_seed)
    observation_rng = np.random.default_rng(observation_seed)
    initial = _initial_state(initial_rng, graph.max_lag, kinds)
    simulated_steps = burn_in + n_steps
    standardized = _standardized_noise(
        process_rng, program.noise_law, (simulated_steps, graph.n_variables)
    )
    innovations = np.empty_like(standardized)
    history = graph.max_lag
    latent = np.empty((history + simulated_steps, graph.n_variables), dtype=float)
    conjugate = np.empty_like(latent)
    latent[:history] = initial
    for variable, transform in enumerate(transforms):
        conjugate[:history, variable] = transform.forward(initial[:, variable])

    incoming = _incoming_edges(graph)
    normalizers = _fold_normalizers(graph, program.parent_fold)
    maximum_round_trip_error = conjugacy_error
    for step in range(simulated_steps):
        row = history + step
        for target in range(graph.n_variables):
            aggregate = 0.0
            for edge_index, edge in incoming[target]:
                source, _, lag = edge
                if pointwise_conjugacy:
                    observed_parent = conjugate[row - lag, source]
                    parent_value = float(transforms[source].inverse(observed_parent))
                    maximum_round_trip_error = max(
                        maximum_round_trip_error,
                        abs(parent_value - latent[row - lag, source]),
                    )
                else:
                    parent_value = float(latent[row - lag, source])
                primitive = type_programs[kinds[target]].mechanism
                parent_effect = float(evaluate_mechanism(primitive, parent_value))
                amplitude = _regime_amplitude(
                    program.regime_law,
                    time_index=step,
                    total_steps=simulated_steps,
                    edge_index=edge_index,
                    program_seed=program_seed,
                )
                aggregate += graph.coefficients[edge] * amplitude * parent_effect
            aggregate /= normalizers[target]
            conditional_scale = 1.0
            if program.noise_law is NoiseLaw.HETEROSKEDASTIC_GAUSSIAN:
                conditional_scale = 0.75 + 0.25 * math.tanh(abs(aggregate))
            innovation = noise_scale * conditional_scale * standardized[step, target]
            innovations[step, target] = innovation
            state = float(_target_link(aggregate + innovation, kinds[target]))
            latent[row, target] = state
            conjugate[row, target] = transforms[target].forward(state)

    if not np.isfinite(latent).all() or not np.isfinite(conjugate).all():
        raise RuntimeError("Stable simulation failed: non-finite state")
    if float(np.max(np.abs(latent))) > _MAX_STABLE_ABSOLUTE_VALUE:
        raise RuntimeError("Stable simulation failed: state exceeded the audit bound")
    for variable, kind in enumerate(kinds):
        if kind is VariableKind.POSITIVE and np.any(latent[:, variable] <= 0.0):
            raise RuntimeError("Positive target link violated its domain")

    observed_start = history + burn_in
    noiseless_observed = conjugate[observed_start:].copy()
    measurement_base = observation_rng.normal(size=noiseless_observed.shape)
    observed = noiseless_observed.copy()
    observation_disturbance = np.empty_like(observed)
    for variable, kind in enumerate(kinds):
        if kind is VariableKind.POSITIVE:
            factor = np.exp(
                observation_noise_scale * measurement_base[:, variable]
                - 0.5 * observation_noise_scale * observation_noise_scale
            )
            observed[:, variable] *= factor
            observation_disturbance[:, variable] = factor - 1.0
        else:
            disturbance = observation_noise_scale * measurement_base[:, variable]
            observed[:, variable] += disturbance
            observation_disturbance[:, variable] = disturbance
    if not np.isfinite(observed).all():
        raise RuntimeError("Observation noise produced a non-finite value")

    certificate = build_support_certificate(
        graph=graph,
        program=program,
        variable_kinds=kinds,
        program_seed=program_seed,
        pointwise_conjugacy=pointwise_conjugacy,
    )
    return TwinSequence(
        cell=f"{graph_label}/{program_label}",
        graph_label=graph_label,
        program_label=program_label,
        graph=graph,
        program=program,
        data=observed,
        latent_data=latent[observed_start:],
        conjugate_data=noiseless_observed,
        initial_state=initial,
        burn_in=burn_in,
        graph_seed=graph.seed,
        program_seed=program_seed,
        simulation_seed=simulation_seed,
        program_runtime_hash=runtime_hash,
        initial_condition_hash=_array_hash(initial),
        exogenous_noise_hash=_array_hash(innovations),
        observation_noise_hash=_array_hash(observation_disturbance),
        support_certificate=certificate,
        pointwise_conjugacy=pointwise_conjugacy,
        conjugacy_round_trip_error=maximum_round_trip_error,
    )


def _default_variable_kinds(
    programs: Sequence[MechanismProgram], n_variables: int
) -> tuple[VariableKind, ...]:
    common = set(_SUPPORTED_KINDS)
    for program in programs:
        common &= {item.variable_kind for item in program.type_programs}
    if {VariableKind.REAL, VariableKind.POSITIVE} <= common:
        return tuple(
            VariableKind.REAL if index % 2 == 0 else VariableKind.POSITIVE
            for index in range(n_variables)
        )
    for preferred in (
        VariableKind.REAL,
        VariableKind.POSITIVE,
        VariableKind.BOUNDED,
    ):
        if preferred in common:
            return (preferred,) * n_variables
    raise ValueError("Programs have no common executable continuous variable type")


def generate_twin_block(
    programs: Sequence[MechanismProgram],
    *,
    graph_seed: int,
    program_seed: int,
    simulation_seed: int,
    n_variables: int,
    max_lag: int,
    density: float,
    variable_kinds: Sequence[VariableKind] | None = None,
    n_steps: int = 500,
    burn_in: int = 100,
    noise_scale: float = 0.15,
    observation_noise_scale: float = 0.01,
    pointwise_conjugacy: bool = False,
    postprocessing: Iterable[str] = (),
) -> MechanismTwinBlock:
    """Generate a deterministic complete 2x2 mechanism-twin cross block."""

    _reject_external_postprocessing(postprocessing)
    graph_seed = _validate_seed(graph_seed, "graph seed")
    program_seed = _validate_seed(program_seed, "program seed")
    simulation_seed = _validate_seed(simulation_seed, "simulation seed")
    materialized_programs = tuple(programs)
    if len(materialized_programs) != 2 or not all(
        isinstance(program, MechanismProgram) for program in materialized_programs
    ):
        raise ValueError("Exactly two compiled MechanismProgram instances are required")
    if len({program.program_hash for program in materialized_programs}) != 2:
        raise ValueError("P1 and P2 must have distinct canonical hashes")
    if n_steps < 1:
        raise ValueError("n_steps must be positive")
    if burn_in < max_lag:
        raise ValueError("burn_in must be at least max_lag")
    if not math.isfinite(noise_scale) or noise_scale <= 0.0:
        raise ValueError("noise_scale must be finite and positive")
    if (
        not math.isfinite(observation_noise_scale)
        or observation_noise_scale <= 0.0
    ):
        raise ValueError("observation_noise_scale must be finite and positive")
    kinds = (
        tuple(VariableKind(kind) for kind in variable_kinds)
        if variable_kinds is not None
        else _default_variable_kinds(materialized_programs, n_variables)
    )
    if len(kinds) != n_variables:
        raise ValueError("variable_kinds length must equal n_variables")
    for program in materialized_programs:
        _program_types(program, kinds)

    graphs = _sample_graph_pair(
        graph_seed=graph_seed,
        n_variables=n_variables,
        max_lag=max_lag,
        density=density,
    )
    sequences: list[TwinSequence] = []
    for graph_index, graph in enumerate(graphs):
        for program_index, program in enumerate(materialized_programs):
            runtime_seed = _derived_seed(program_seed, program_index)
            cell_seed = _derived_seed(simulation_seed, graph_index, program_index)
            sequences.append(
                _simulate_sequence(
                    graph=graph,
                    program=program,
                    variable_kinds=kinds,
                    n_steps=n_steps,
                    burn_in=burn_in,
                    noise_scale=noise_scale,
                    observation_noise_scale=observation_noise_scale,
                    program_seed=runtime_seed,
                    simulation_seed=cell_seed,
                    pointwise_conjugacy=pointwise_conjugacy,
                    graph_label=f"G{graph_index + 1}",
                    program_label=f"P{program_index + 1}",
                )
            )
    return MechanismTwinBlock(
        graphs=graphs,
        programs=(materialized_programs[0], materialized_programs[1]),
        sequences=(sequences[0], sequences[1], sequences[2], sequences[3]),
        graph_seed=graph_seed,
        program_seed=program_seed,
        simulation_seed=simulation_seed,
    )


generate_mechanism_twin_block = generate_twin_block
generate_cross_block = generate_twin_block


__all__ = [
    "EDGE_MAGNITUDE_MAX",
    "EDGE_MAGNITUDE_MIN",
    "FINITE_DIFFERENCE_FLOOR",
    "FINITE_DIFFERENCE_GRID_SIZE",
    "FINITE_DIFFERENCE_STEP",
    "Edge",
    "LaggedGraph",
    "MechanismTwinBlock",
    "ObservationTransform",
    "TwinSequence",
    "build_support_certificate",
    "evaluate_mechanism",
    "generate_cross_block",
    "generate_mechanism_twin_block",
    "generate_twin_block",
    "sample_lagged_graph",
    "typed_finite_difference_grid",
    "validate_transform_pipeline",
]
