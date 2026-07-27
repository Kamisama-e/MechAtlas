from __future__ import annotations

import numpy as np

from mechatlas import (
    AtlasConfig,
    MechAtlas,
    build_random_atlas,
    default_config,
)


def test_public_api_builds_complete_method() -> None:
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
