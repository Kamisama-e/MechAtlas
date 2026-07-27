from __future__ import annotations

import hashlib
import json
import math
from collections import Counter
from dataclasses import dataclass
from enum import Enum
from typing import Any, Iterable, Mapping, Sequence


SCHEMA_VERSION = 1


class VariableKind(str, Enum):
    REAL = "real"
    POSITIVE = "positive"
    BOUNDED = "bounded"
    COUNT = "count"
    ANGLE = "angle"


class MechanismPrimitive(str, Enum):
    LINEAR = "linear"
    TANH = "tanh"
    SOFTSIGN = "softsign"
    SINE = "sine"
    SMOOTH_THRESHOLD = "smooth_threshold"
    RATIONAL_SATURATION = "rational_saturation"


class ParentFold(str, Enum):
    SIGNED_SUM = "signed_sum"
    DEGREE_NORMALIZED_SUM = "degree_normalized_sum"


class NoiseLaw(str, Enum):
    GAUSSIAN = "gaussian"
    LAPLACE = "laplace"
    STUDENT_T = "student_t"
    HETEROSKEDASTIC_GAUSSIAN = "heteroskedastic_gaussian"


class RegimeLaw(str, Enum):
    STATIONARY = "stationary"
    SUPPORT_FIXED_AMPLITUDE_SWITCH = "support_fixed_amplitude_switch"
    SMOOTH_DRIFT = "smooth_drift"


class ObservationMap(str, Enum):
    IDENTITY = "identity"
    AFFINE_UNIT_CHANGE = "affine_unit_change"
    BIJECTIVE_SOFTSIGN = "bijective_softsign"
    BIJECTIVE_ASINH = "bijective_asinh"


@dataclass(frozen=True)
class TypeProgram:
    variable_kind: VariableKind
    mechanism: MechanismPrimitive
    observation: ObservationMap


@dataclass(frozen=True)
class MechanismProgram:
    schema_version: int
    parent_fold: ParentFold
    noise_law: NoiseLaw
    regime_law: RegimeLaw
    type_programs: tuple[TypeProgram, ...]

    def __post_init__(self) -> None:
        if self.schema_version != SCHEMA_VERSION:
            raise ValueError("Unsupported mechanism-program schema version")
        kinds = [item.variable_kind for item in self.type_programs]
        if not kinds:
            raise ValueError("A mechanism program must cover at least one type")
        if len(kinds) != len(set(kinds)):
            raise ValueError("A mechanism program cannot repeat a variable type")
        if tuple(sorted(kinds, key=lambda item: item.value)) != tuple(kinds):
            raise ValueError("Type programs must use canonical variable-kind order")

    def body(self) -> dict[str, Any]:
        return {
            "schema_version": self.schema_version,
            "parent_fold": self.parent_fold.value,
            "noise_law": self.noise_law.value,
            "regime_law": self.regime_law.value,
            "type_programs": [
                {
                    "variable_kind": item.variable_kind.value,
                    "mechanism": item.mechanism.value,
                    "observation": item.observation.value,
                }
                for item in self.type_programs
            ],
        }

    @property
    def program_hash(self) -> str:
        return canonical_hash(self.body())


@dataclass(frozen=True)
class ProgramProvenance:
    compiler_model: str
    compiler_prompt_sha256: str
    raw_response_sha256: str
    domain_card_sha256: str
    compiled_before_graph_sampling: bool

    def __post_init__(self) -> None:
        for name in (
            "compiler_prompt_sha256",
            "raw_response_sha256",
            "domain_card_sha256",
        ):
            _validate_sha256(getattr(self, name), name)
        if not self.compiler_model.strip():
            raise ValueError("compiler_model must be nonempty")
        if not self.compiled_before_graph_sampling:
            raise ValueError("Programs must be compiled before graph sampling")


@dataclass(frozen=True)
class CrossingRecord:
    program_hash: str
    graph_hash: str
    replica: int

    def __post_init__(self) -> None:
        _validate_sha256(self.program_hash, "program_hash")
        _validate_sha256(self.graph_hash, "graph_hash")
        if self.replica < 0:
            raise ValueError("replica must be nonnegative")


@dataclass(frozen=True)
class SupportCertificate:
    program_hash: str
    graph_hash: str
    support_hash: str
    minimum_absolute_coefficient: float
    minimum_finite_difference_effect: float

    def __post_init__(self) -> None:
        _validate_sha256(self.program_hash, "program_hash")
        _validate_sha256(self.graph_hash, "graph_hash")
        _validate_sha256(self.support_hash, "support_hash")


def canonical_json(payload: Any) -> str:
    return json.dumps(
        payload,
        sort_keys=True,
        separators=(",", ":"),
        ensure_ascii=True,
        allow_nan=False,
    )


def canonical_hash(payload: Any) -> str:
    return hashlib.sha256(canonical_json(payload).encode("ascii")).hexdigest()


def _validate_sha256(value: str, name: str) -> None:
    if len(value) != 64 or any(char not in "0123456789abcdef" for char in value):
        raise ValueError(f"{name} must be a lowercase SHA-256 digest")


def _require_exact_keys(
    payload: Mapping[str, Any], expected: set[str], context: str
) -> None:
    observed = set(payload)
    if observed != expected:
        missing = sorted(expected - observed)
        extra = sorted(observed - expected)
        raise ValueError(f"Invalid {context} keys; missing={missing}, extra={extra}")


def load_mechanism_program(payload: Mapping[str, Any]) -> MechanismProgram:
    """Parse the closed JSON DSL without accepting free-form extension fields."""

    _require_exact_keys(
        payload,
        {
            "schema_version",
            "parent_fold",
            "noise_law",
            "regime_law",
            "type_programs",
        },
        "program",
    )
    raw_type_programs = payload["type_programs"]
    if not isinstance(raw_type_programs, list):
        raise ValueError("type_programs must be a JSON list")
    type_programs: list[TypeProgram] = []
    for index, raw in enumerate(raw_type_programs):
        if not isinstance(raw, Mapping):
            raise ValueError(f"type_programs[{index}] must be an object")
        _require_exact_keys(
            raw,
            {"variable_kind", "mechanism", "observation"},
            f"type_programs[{index}]",
        )
        type_programs.append(
            TypeProgram(
                variable_kind=VariableKind(str(raw["variable_kind"])),
                mechanism=MechanismPrimitive(str(raw["mechanism"])),
                observation=ObservationMap(str(raw["observation"])),
            )
        )
    return MechanismProgram(
        schema_version=int(payload["schema_version"]),
        parent_fold=ParentFold(str(payload["parent_fold"])),
        noise_law=NoiseLaw(str(payload["noise_law"])),
        regime_law=RegimeLaw(str(payload["regime_law"])),
        type_programs=tuple(type_programs),
    )


def validate_noninterference(
    reference: MechanismProgram, probes: Sequence[MechanismProgram]
) -> dict[str, Any]:
    """Require program bytes to stay fixed under graph/lag/benchmark probes."""

    reference_body = canonical_json(reference.body())
    mismatches = [
        index
        for index, probe in enumerate(probes)
        if canonical_json(probe.body()) != reference_body
    ]
    if mismatches:
        raise ValueError(f"Program changed under non-interference probes: {mismatches}")
    return {
        "reference_program_hash": reference.program_hash,
        "probe_count": len(probes),
        "byte_identical": True,
    }


def validate_complete_crossing(
    records: Iterable[CrossingRecord], *, replicas_per_cell: int
) -> dict[str, Any]:
    """Check a complete, balanced program-by-graph experimental crossing."""

    if replicas_per_cell < 1:
        raise ValueError("replicas_per_cell must be positive")
    materialized = list(records)
    if not materialized:
        raise ValueError("The crossing cannot be empty")
    programs = sorted({record.program_hash for record in materialized})
    graphs = sorted({record.graph_hash for record in materialized})
    counts = Counter((record.program_hash, record.graph_hash) for record in materialized)
    expected_cells = {(program, graph) for program in programs for graph in graphs}
    if set(counts) != expected_cells:
        raise ValueError("Program-by-graph crossing is incomplete")
    unbalanced = {
        cell: count for cell, count in counts.items() if count != replicas_per_cell
    }
    if unbalanced:
        raise ValueError(f"Program-by-graph crossing is unbalanced: {unbalanced}")
    replica_sets: dict[tuple[str, str], set[int]] = {}
    for cell in expected_cells:
        replica_sets[cell] = {
            record.replica
            for record in materialized
            if (record.program_hash, record.graph_hash) == cell
        }
        if replica_sets[cell] != set(range(replicas_per_cell)):
            raise ValueError(f"Replica ids are not canonical for cell {cell}")
    return {
        "programs": len(programs),
        "graphs": len(graphs),
        "replicas_per_cell": replicas_per_cell,
        "records": len(materialized),
        "complete": True,
        "balanced": True,
    }


def validate_support_certificates(
    certificates: Iterable[SupportCertificate],
    *,
    coefficient_floor: float,
    finite_difference_floor: float,
) -> dict[str, Any]:
    """Reject twins that silently delete or numerically null a sampled edge."""

    if coefficient_floor <= 0.0 or finite_difference_floor <= 0.0:
        raise ValueError("Support floors must be positive")
    materialized = list(certificates)
    if not materialized:
        raise ValueError("Support certificates cannot be empty")
    by_graph: dict[str, set[str]] = {}
    failures: list[tuple[str, str, str]] = []
    for certificate in materialized:
        by_graph.setdefault(certificate.graph_hash, set()).add(
            certificate.support_hash
        )
        if (
            not math.isfinite(certificate.minimum_absolute_coefficient)
            or certificate.minimum_absolute_coefficient < coefficient_floor
        ):
            failures.append(
                (certificate.program_hash, certificate.graph_hash, "coefficient")
            )
        if (
            not math.isfinite(certificate.minimum_finite_difference_effect)
            or certificate.minimum_finite_difference_effect < finite_difference_floor
        ):
            failures.append(
                (
                    certificate.program_hash,
                    certificate.graph_hash,
                    "finite_difference",
                )
            )
    changed_support = sorted(
        graph_hash for graph_hash, hashes in by_graph.items() if len(hashes) != 1
    )
    if changed_support:
        raise ValueError(f"Twin programs changed graph support: {changed_support}")
    if failures:
        raise ValueError(f"Twin programs numerically deleted sampled edges: {failures}")
    return {
        "certificates": len(materialized),
        "graphs": len(by_graph),
        "support_preserved": True,
        "coefficient_floor": coefficient_floor,
        "finite_difference_floor": finite_difference_floor,
    }
