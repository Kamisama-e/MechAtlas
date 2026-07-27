"""Compact configuration builder for the complete MechAtlas pipeline."""

from __future__ import annotations

from .screening import (
    ConfirmationConfig,
    GlobalScreenConfig,
    MixingConfig,
)
from .shield import MechAtlasConfig
from .sparse import SparseConfig, StabilityConfig
from .base import BaseConfig


def default_config(
    *,
    max_lag: int = 2,
    seed: int = 9173,
    q: float = 0.10,
) -> MechAtlasConfig:
    """Build the dependency-complete default discovery configuration."""

    base = BaseConfig(max_lag=max_lag, q=q, rff_seed=seed)
    sparse = SparseConfig(base=base)
    stability = StabilityConfig(sparse=sparse)
    screen = GlobalScreenConfig(stable=stability)
    mixing = MixingConfig(screen=screen)
    confirmation = ConfirmationConfig(mixing=mixing)
    config = MechAtlasConfig(confirmation=confirmation)
    config.validate()
    return config


__all__ = ["default_config"]
