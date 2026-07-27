"""MechAtlas: mechanism-persistent exact-lag causal discovery."""

from .atlas import (
    AtlasConfig,
    ResponseAtlas,
    build_atlas,
    build_empty_atlas,
    build_random_atlas,
)
from .config import default_config
from .method import MechAtlas
from .programs import (
    MechanismPrimitive,
    MechanismProgram,
    NoiseLaw,
    ObservationMap,
    ParentFold,
    RegimeLaw,
    TypeProgram,
    VariableKind,
    load_mechanism_program,
)
from .shield import MechAtlasConfig
from .types import Edge, EdgeTestResult, GraphDiscoveryResult

__version__ = "1.0.0"

__all__ = [
    "AtlasConfig",
    "MechAtlasConfig",
    "Edge",
    "EdgeTestResult",
    "GraphDiscoveryResult",
    "MechanismPrimitive",
    "MechanismProgram",
    "MechAtlas",
    "NoiseLaw",
    "ObservationMap",
    "ParentFold",
    "RegimeLaw",
    "ResponseAtlas",
    "TypeProgram",
    "VariableKind",
    "build_atlas",
    "build_empty_atlas",
    "build_random_atlas",
    "default_config",
    "load_mechanism_program",
]
