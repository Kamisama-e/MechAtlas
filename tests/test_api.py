from __future__ import annotations

from pathlib import Path

import numpy as np

from mechatlas import (
    AtlasConfig,
    MechAtlas,
    MechanismPrimitive,
    MechanismProgram,
    NoiseLaw,
    ObservationMap,
    ParentFold,
    RegimeLaw,
    ResponseAtlas,
    TypeProgram,
    VariableKind,
    build_atlas,
    build_empty_atlas,
    build_random_atlas,
    default_config,
)


def _synthetic_lagged_series(
    n_steps: int = 120, seed: int = 42
) -> np.ndarray:
    rng = np.random.default_rng(seed)
    series = rng.normal(size=(n_steps, 3))
    for idx in range(1, n_steps):
        series[idx, 1] += 0.85 * series[idx - 1, 0]
    return series


def test_public_api_builds_complete_method() -> None:
    default_cfg = default_config()
    assert default_cfg.max_lag == 3
    assert default_cfg.q == 0.10
    assert default_cfg.confirmation.correction == "by"
    assert default_cfg.confirmation.mixing.screen.stable.sparse.group_alpha == 0.04
    assert default_cfg.confirmation.mixing.screen.stable.sparse.source_group_alpha == 0.02
    assert default_cfg.confirmation.mixing.screen.stable.sparse.within_group_l1_alpha == 0.006
    assert default_cfg.confirmation.mixing.screen.stable.sparse.base.guard == 8

    config = default_config(max_lag=1, seed=17)
    atlas = build_random_atlas(
        label="structure_test",
        encoder_sha256="a" * 64,
        program_hashes=("b" * 64, "c" * 64),
        config=AtlasConfig(grid_size=33, rank=2),
        seed=17,
    )
    model = MechAtlas(config, atlas)
    assert model.config.max_lag == 1
    assert model.atlas.digest() == atlas.digest()
    np.testing.assert_allclose(
        atlas.basis @ atlas.basis.T,
        np.eye(2),
        atol=1e-6,
        rtol=0.0,
    )


def test_build_atlas_from_programs_and_roundtrip(tmp_path: Path) -> None:
    programs = [
        MechanismProgram(
            schema_version=1,
            parent_fold=ParentFold.SIGNED_SUM,
            noise_law=NoiseLaw.GAUSSIAN,
            regime_law=RegimeLaw.STATIONARY,
            type_programs=(
                TypeProgram(
                    variable_kind=VariableKind.REAL,
                    mechanism=primitive,
                    observation=ObservationMap.IDENTITY,
                ),
            ),
        )
        for primitive in (
            MechanismPrimitive.LINEAR,
            MechanismPrimitive.TANH,
            MechanismPrimitive.SINE,
            MechanismPrimitive.SMOOTH_THRESHOLD,
        )
    ]

    def graph_blind_embedder(canvases: np.ndarray) -> np.ndarray:
        active = canvases[:, :, 0]
        moments = np.column_stack(
            [
                active.mean(axis=1),
                active.std(axis=1),
                np.mean(active**2, axis=1),
                np.mean(np.sin(3.0 * active), axis=1),
                np.mean(np.cos(5.0 * active), axis=1),
                np.mean(np.diff(active, axis=1) ** 2, axis=1),
            ]
        )
        return moments

    atlas = build_atlas(
        programs,
        label="program_unit_test",
        encoder_sha256="1" * 64,
        config=AtlasConfig(grid_size=33, rank=2),
        embedder=graph_blind_embedder,
    )
    out_path = tmp_path / "atlas.npz"
    atlas.save(out_path)
    loaded = ResponseAtlas.load(out_path)
    assert loaded.digest() == atlas.digest()
    np.testing.assert_allclose(loaded.basis, atlas.basis, atol=1e-12, rtol=0.0)


def test_discover_end_to_end_and_native_intersection() -> None:
    series = _synthetic_lagged_series()
    config = default_config(max_lag=1, seed=17)
    atlas = build_random_atlas(
        label="e2e_test",
        encoder_sha256="a" * 64,
        program_hashes=("b" * 64, "c" * 64),
        config=AtlasConfig(grid_size=33, rank=2),
        seed=17,
    )
    model = MechAtlas(config, atlas)
    native = model.native_view.discover(series)
    result = model.discover(series)

    assert len(result.edge_results) == 6
    assert result.bh_predicted_edges <= native.bh_predicted_edges
    assert result.predicted_edges <= native.predicted_edges
    for edge, edge_res in result.edge_results.items():
        assert 0.0 <= float(edge_res.score_mean) <= 1.0
        assert edge in native.edge_results


def test_empty_atlas_replays_native_view() -> None:
    series = _synthetic_lagged_series(seed=99)
    config = default_config(max_lag=1, seed=23)
    empty = build_empty_atlas(
        encoder_sha256="0" * 64,
        config=AtlasConfig(grid_size=33, rank=0),
    )
    model = MechAtlas(config, empty)
    native = model.native_view.discover(series)
    replay = model.discover(series)
    assert replay.bh_predicted_edges == native.bh_predicted_edges
    assert replay.predicted_edges == native.predicted_edges
