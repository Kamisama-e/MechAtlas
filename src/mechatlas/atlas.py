from __future__ import annotations

import hashlib
import json
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Callable, Sequence

import numpy as np
from sklearn.linear_model import Ridge

from .programs import MechanismProgram, ObservationMap, VariableKind
from .twins import ObservationTransform, evaluate_mechanism


ArrayEmbedder = Callable[[np.ndarray], np.ndarray]


def _canonical_hash(payload: Any) -> str:
    return hashlib.sha256(
        json.dumps(
            payload, sort_keys=True, separators=(",", ":"), allow_nan=False
        ).encode("utf-8")
    ).hexdigest()


def _array_hash(values: np.ndarray) -> str:
    array = np.ascontiguousarray(values)
    digest = hashlib.sha256()
    digest.update(str(array.dtype).encode("ascii"))
    digest.update(str(tuple(array.shape)).encode("ascii"))
    digest.update(array.tobytes(order="C"))
    return digest.hexdigest()


def _canonicalize_row_signs(matrix: np.ndarray) -> np.ndarray:
    result = np.asarray(matrix, dtype=float).copy()
    for row in result:
        pivot = int(np.argmax(np.abs(row)))
        if row[pivot] < 0.0:
            row *= -1.0
    return result


@dataclass(frozen=True)
class AtlasConfig:
    grid_min: float = -3.0
    grid_max: float = 3.0
    grid_size: int = 65
    rank: int = 8
    finite_difference_epsilon: float = 0.05
    canonical_length: int = 500
    canonical_channels: int = 12
    active_channel: int = 0
    null_seed: int = 53101
    null_standard_deviation: float = 0.01
    residual_ridge_alpha: float = 1.0

    def validate(self) -> None:
        if not self.grid_min < self.grid_max:
            raise ValueError("atlas grid bounds must be ordered")
        if self.grid_size < 16:
            raise ValueError("atlas grid requires at least sixteen points")
        if not 0 <= self.rank <= self.grid_size:
            raise ValueError("atlas rank must fit inside the response grid")
        if not 0.0 < self.finite_difference_epsilon < 0.5:
            raise ValueError("atlas finite-difference epsilon is invalid")
        if self.canonical_length != 500 or self.canonical_channels != 12:
            raise ValueError("strict encoder atlas canvas must have shape 500 x 12")
        if not 0 <= self.active_channel < self.canonical_channels:
            raise ValueError("atlas active channel lies outside the canvas")
        if self.null_seed < 0 or self.null_standard_deviation <= 0.0:
            raise ValueError("atlas null canvas declaration is invalid")
        if self.residual_ridge_alpha < 0.0:
            raise ValueError("atlas residual ridge alpha must be nonnegative")


@dataclass(frozen=True)
class ResponseAtlas:
    label: str
    grid: np.ndarray
    basis: np.ndarray
    encoder_singular_values: np.ndarray
    program_hashes: tuple[str, ...]
    encoder_sha256: str
    config: AtlasConfig
    construction: str = "typed_response_encoder_tangent_svd"

    def __post_init__(self) -> None:
        self.config.validate()
        grid = np.asarray(self.grid, dtype=float)
        basis = np.asarray(self.basis, dtype=float)
        singular = np.asarray(self.encoder_singular_values, dtype=float)
        if grid.shape != (self.config.grid_size,):
            raise ValueError("atlas grid shape mismatch")
        if basis.shape != (self.config.rank, self.config.grid_size):
            raise ValueError("atlas basis shape mismatch")
        if singular.ndim != 1 or singular.size < self.config.rank:
            raise ValueError("atlas tangent singular values are incomplete")
        if not np.isfinite(grid).all() or not np.isfinite(basis).all():
            raise ValueError("atlas contains non-finite values")
        gram = basis @ basis.T
        if not np.allclose(gram, np.eye(self.config.rank), atol=1e-6, rtol=0.0):
            raise ValueError("atlas basis is not row-orthonormal")
        if len(self.program_hashes) < self.config.rank:
            raise ValueError("atlas has fewer programs than basis functions")
        if len(self.encoder_sha256) != 64 or any(
            char not in "0123456789abcdef" for char in self.encoder_sha256
        ):
            raise ValueError("atlas encoder must be bound by lowercase SHA-256")
        grid.setflags(write=False)
        basis.setflags(write=False)
        singular.setflags(write=False)
        object.__setattr__(self, "grid", grid)
        object.__setattr__(self, "basis", basis)
        object.__setattr__(self, "encoder_singular_values", singular)

    def evaluate(self, standardized_values: np.ndarray) -> np.ndarray:
        values = np.asarray(standardized_values, dtype=float).reshape(-1)
        if not np.isfinite(values).all():
            raise ValueError("atlas inputs must be finite")
        if self.config.rank == 0:
            return np.empty((values.size, 0), dtype=float)
        clipped = np.clip(values, self.grid[0], self.grid[-1])
        return np.column_stack(
            [np.interp(clipped, self.grid, row) for row in self.basis]
        )

    def metadata(self) -> dict[str, Any]:
        gram_error = (
            0.0
            if self.config.rank == 0
            else float(
                np.max(
                    np.abs(
                        self.basis @ self.basis.T - np.eye(self.config.rank)
                    )
                )
            )
        )
        return {
            "schema_version": 1,
            "label": self.label,
            "construction": self.construction,
            "config": asdict(self.config),
            "program_hashes": list(self.program_hashes),
            "encoder_sha256": self.encoder_sha256,
            "grid_sha256": _array_hash(self.grid),
            "basis_sha256": _array_hash(self.basis),
            "basis_shape": list(self.basis.shape),
            "basis_gram_max_abs_error": gram_error,
            "encoder_singular_values": self.encoder_singular_values.tolist(),
        }

    def digest(self) -> str:
        return _canonical_hash(self.metadata())

    def save(self, path: Path) -> None:
        if path.exists():
            raise FileExistsError(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        temporary = path.with_name(path.name + ".partial.npz")
        np.savez_compressed(
            temporary,
            label=np.asarray(self.label),
            grid=self.grid,
            basis=self.basis,
            singular_values=self.encoder_singular_values,
            program_hashes=np.asarray(self.program_hashes),
            encoder_sha256=np.asarray(self.encoder_sha256),
            config_json=np.asarray(
                json.dumps(asdict(self.config), sort_keys=True, separators=(",", ":"))
            ),
            construction=np.asarray(self.construction),
        )
        temporary.replace(path)

    @classmethod
    def load(cls, path: Path) -> "ResponseAtlas":
        with np.load(path, allow_pickle=False) as payload:
            scalar = lambda key: str(np.asarray(payload[key]).reshape(()).item())
            config = AtlasConfig(**json.loads(scalar("config_json")))
            return cls(
                label=scalar("label"),
                grid=np.asarray(payload["grid"], dtype=float),
                basis=np.asarray(payload["basis"], dtype=float),
                encoder_singular_values=np.asarray(
                    payload["singular_values"], dtype=float
                ),
                program_hashes=tuple(str(value) for value in payload["program_hashes"]),
                encoder_sha256=scalar("encoder_sha256"),
                config=config,
                construction=scalar("construction"),
            )


def _linked_response(kind: VariableKind, values: np.ndarray) -> np.ndarray:
    if kind is VariableKind.REAL:
        return values
    if kind is VariableKind.POSITIVE:
        return np.logaddexp(0.0, values) + 0.05
    if kind is VariableKind.BOUNDED:
        return np.tanh(values)
    raise ValueError(f"unsupported atlas variable kind: {kind.value}")


def _typed_input(kind: VariableKind, standardized: np.ndarray) -> np.ndarray:
    if kind is VariableKind.REAL:
        return standardized
    if kind is VariableKind.POSITIVE:
        return np.logaddexp(0.0, standardized) + 0.05
    if kind is VariableKind.BOUNDED:
        return 0.9 * np.tanh(standardized)
    raise ValueError(f"unsupported atlas variable kind: {kind.value}")


def evaluate_program(
    program: MechanismProgram, standardized_grid: np.ndarray
) -> np.ndarray:
    if len(program.type_programs) != 1:
        raise ValueError("response atlas requires one typed response per program")
    typed = program.type_programs[0]
    kind = VariableKind(typed.variable_kind)
    inputs = _typed_input(kind, np.asarray(standardized_grid, dtype=float))
    mechanism = evaluate_mechanism(typed.mechanism, inputs)
    linked = _linked_response(kind, mechanism)
    affine = typed.observation is ObservationMap.AFFINE_UNIT_CHANGE
    transform = ObservationTransform(
        observation=typed.observation,
        variable_kind=kind,
        scale=1.125 if affine else 1.0,
        shift=0.0 if kind is VariableKind.POSITIVE or not affine else 0.125,
    )
    response = transform.forward(linked)
    if not np.isfinite(response).all():
        raise ValueError("program response contains non-finite values")
    return response


def _paired_canvases(
    lower: np.ndarray,
    upper: np.ndarray,
    config: AtlasConfig,
    null_background: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    source_grid = np.linspace(0.0, 1.0, lower.size)
    target_grid = np.linspace(0.0, 1.0, config.canonical_length)
    lower_trace = np.interp(target_grid, source_grid, lower)
    upper_trace = np.interp(target_grid, source_grid, upper)
    minimum = float(min(lower_trace.min(), upper_trace.min()))
    maximum = float(max(lower_trace.max(), upper_trace.max()))
    scale = max(maximum - minimum, 1e-8)
    lower_trace = (lower_trace - minimum) / scale
    upper_trace = (upper_trace - minimum) / scale
    lower_canvas = null_background.copy()
    upper_canvas = null_background.copy()
    lower_canvas[:, config.active_channel] = lower_trace
    upper_canvas[:, config.active_channel] = upper_trace
    return lower_canvas, upper_canvas


def build_atlas(
    programs: Sequence[MechanismProgram],
    *,
    label: str,
    encoder_sha256: str,
    config: AtlasConfig,
    embedder: ArrayEmbedder,
) -> ResponseAtlas:
    config.validate()
    if config.rank == 0:
        raise ValueError("use build_empty_atlas for exact native replay")
    program_list = tuple(programs)
    if len(program_list) < config.rank:
        raise ValueError("atlas construction requires at least rank programs")
    if len({program.program_hash for program in program_list}) != len(program_list):
        raise ValueError("atlas programs must be unique")
    grid = np.linspace(config.grid_min, config.grid_max, config.grid_size)
    epsilon = config.finite_difference_epsilon
    rng = np.random.default_rng(config.null_seed)
    null_background = rng.normal(
        0.0,
        config.null_standard_deviation,
        size=(config.canonical_length, config.canonical_channels),
    )
    lower_canvases: list[np.ndarray] = []
    upper_canvases: list[np.ndarray] = []
    derivatives: list[np.ndarray] = []
    for program in program_list:
        lower = evaluate_program(program, grid - epsilon)
        upper = evaluate_program(program, grid + epsilon)
        derivative = (upper - lower) / (2.0 * epsilon)
        # Preserve constant small-signal sensitivity: centering would erase
        # valid linear and unit-change mechanisms before encoder measurement.
        norm = float(np.linalg.norm(derivative))
        if norm <= 1e-8:
            raise ValueError("program response derivative collapsed")
        derivatives.append(derivative / norm)
        lower_canvas, upper_canvas = _paired_canvases(
            lower, upper, config, null_background
        )
        lower_canvases.append(lower_canvas)
        upper_canvases.append(upper_canvas)
    embeddings = np.asarray(
        embedder(np.stack([*lower_canvases, *upper_canvases])), dtype=float
    )
    expected_rows = 2 * len(program_list)
    if embeddings.ndim != 2 or embeddings.shape[0] != expected_rows:
        raise ValueError("encoder atlas embedder returned an invalid matrix")
    if not np.isfinite(embeddings).all():
        raise ValueError("encoder atlas embeddings contain non-finite values")
    lower_embeddings = embeddings[: len(program_list)]
    upper_embeddings = embeddings[len(program_list) :]
    tangents = (upper_embeddings - lower_embeddings) / (2.0 * epsilon)
    tangents = tangents - tangents.mean(axis=1, keepdims=True)
    tangent_norms = np.linalg.norm(tangents, axis=1, keepdims=True)
    if np.any(tangent_norms <= 1e-8):
        raise ValueError("encoder tangent embedding collapsed")
    tangents = tangents / tangent_norms
    left, singular_values, _right = np.linalg.svd(tangents, full_matrices=False)
    if singular_values.size < config.rank or singular_values[config.rank - 1] <= 1e-8:
        raise ValueError("encoder tangent matrix is rank deficient")
    left = _canonicalize_row_signs(left[:, : config.rank].T).T
    derivative_matrix = np.stack(derivatives)
    weighted = left[:, : config.rank].T @ derivative_matrix
    _u, basis_singular, right = np.linalg.svd(weighted, full_matrices=False)
    if basis_singular.size < config.rank or basis_singular[config.rank - 1] <= 1e-8:
        raise ValueError("mechanism response atlas is rank deficient")
    basis = _canonicalize_row_signs(right[: config.rank])
    return ResponseAtlas(
        label=label,
        grid=grid,
        basis=basis,
        encoder_singular_values=singular_values,
        program_hashes=tuple(program.program_hash for program in program_list),
        encoder_sha256=encoder_sha256,
        config=config,
    )


def build_empty_atlas(
    *,
    encoder_sha256: str,
    config: AtlasConfig,
) -> ResponseAtlas:
    """Construct the zero-column control used for exact native-view replay."""

    if config.rank != 0:
        raise ValueError("empty atlas requires rank zero")
    config.validate()
    return ResponseAtlas(
        label="native_replay",
        grid=np.linspace(config.grid_min, config.grid_max, config.grid_size),
        basis=np.empty((0, config.grid_size), dtype=float),
        encoder_singular_values=np.empty(0, dtype=float),
        program_hashes=(),
        encoder_sha256=encoder_sha256,
        config=config,
        construction="empty_exact_native_replay",
    )


def build_random_atlas(
    *,
    label: str,
    encoder_sha256: str,
    program_hashes: Sequence[str],
    config: AtlasConfig,
    seed: int,
) -> ResponseAtlas:
    config.validate()
    if config.rank == 0:
        return build_empty_atlas(
            encoder_sha256=encoder_sha256,
            config=config,
        )
    rng = np.random.default_rng(seed)
    random_matrix = rng.normal(size=(config.rank, config.grid_size))
    _u, singular_values, right = np.linalg.svd(random_matrix, full_matrices=False)
    basis = _canonicalize_row_signs(right[: config.rank])
    return ResponseAtlas(
        label=label,
        grid=np.linspace(config.grid_min, config.grid_max, config.grid_size),
        basis=basis,
        encoder_singular_values=singular_values,
        program_hashes=tuple(program_hashes),
        encoder_sha256=encoder_sha256,
        config=config,
        construction="seeded_random_orthogonal_control",
    )


class AtlasFeatureMap:
    def __init__(self, atlas: ResponseAtlas):
        self.atlas = atlas

    def fit_transform(
        self,
        values: np.ndarray,
        native_features: np.ndarray,
        nuisance: np.ndarray,
    ) -> np.ndarray:
        source = np.asarray(values, dtype=float).reshape(-1)
        native = np.asarray(native_features, dtype=float)
        fit = np.asarray(nuisance, dtype=int)
        if native.ndim != 2 or native.shape[0] != source.size:
            raise ValueError("native and atlas feature rows must align")
        if fit.size < 16:
            raise ValueError("atlas feature map needs at least sixteen fit rows")
        self.source_mean_ = float(source[fit].mean())
        self.source_scale_ = float(source[fit].std(ddof=0))
        if self.source_scale_ < 1e-8:
            self.source_scale_ = 1.0
        standardized = (source - self.source_mean_) / self.source_scale_
        raw = self.atlas.evaluate(standardized)
        if self.atlas.config.rank == 0:
            self.raw_mean_ = np.empty(0, dtype=float)
            self.raw_scale_ = np.empty(0, dtype=float)
            self.residual_mean_ = np.empty(0, dtype=float)
            self.residual_scale_ = np.empty(0, dtype=float)
            self.residualizer_ = None
            self.block_scale_ = 1.0
            return raw
        self.raw_mean_ = raw[fit].mean(axis=0)
        self.raw_scale_ = raw[fit].std(axis=0, ddof=0)
        self.raw_scale_[self.raw_scale_ < 1e-8] = 1.0
        scaled = (raw - self.raw_mean_) / self.raw_scale_
        self.residualizer_ = Ridge(
            alpha=self.atlas.config.residual_ridge_alpha,
            fit_intercept=True,
        ).fit(native[fit], scaled[fit])
        residual = scaled - self.residualizer_.predict(native)
        self.residual_mean_ = residual[fit].mean(axis=0)
        self.residual_scale_ = residual[fit].std(axis=0, ddof=0)
        self.residual_scale_[self.residual_scale_ < 1e-8] = 1.0
        # A standardized column has unit energy; normalize the whole fixed
        # atlas block so its aggregate energy is independent of rank.
        self.block_scale_ = 1.0 / np.sqrt(float(self.atlas.config.rank))
        result = (
            (residual - self.residual_mean_) / self.residual_scale_
        ) * self.block_scale_
        if not np.isfinite(result).all():
            raise ValueError("atlas feature map produced non-finite values")
        return result

    def metadata(self) -> dict[str, Any]:
        residualizer = self.residualizer_
        return {
            "atlas_digest": self.atlas.digest(),
            "source_mean": self.source_mean_,
            "source_scale": self.source_scale_,
            "raw_mean": self.raw_mean_.tolist(),
            "raw_scale": self.raw_scale_.tolist(),
            "residual_mean": self.residual_mean_.tolist(),
            "residual_scale": self.residual_scale_.tolist(),
            "atlas_block_scale": self.block_scale_,
            "residualizer_coef": (
                []
                if residualizer is None
                else np.asarray(residualizer.coef_, dtype=float).tolist()
            ),
            "residualizer_intercept": (
                []
                if residualizer is None
                else np.asarray(residualizer.intercept_, dtype=float).tolist()
            ),
        }


class AugmentedFeatureMap:
    def __init__(self, native_map: Any, atlas_map: AtlasFeatureMap):
        self.native_map = native_map
        self.atlas_map = atlas_map
        self.weights_ = native_map.weights_

    def metadata(self) -> dict[str, Any]:
        return {
            "native": self.native_map.metadata(),
            "atlas": self.atlas_map.metadata(),
        }


__all__ = [
    "AugmentedFeatureMap",
    "ResponseAtlas",
    "AtlasConfig",
    "AtlasFeatureMap",
    "build_empty_atlas",
    "build_atlas",
    "build_random_atlas",
    "evaluate_program",
]
