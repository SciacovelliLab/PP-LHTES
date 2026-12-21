"""Physics-based LHTES model: everything needed to set up and run a simulation.

    from src.PhysicsModel import LHTESModel, PCMParameters, ...
    # or
    import src.PhysicsModel as pm
"""

from .numerics.Discretization import UniformMeshPseudo2D
from .model.Domains import (
    FlatPlateGeometry,
    FlatPlateGeometryParameters,
    PillowPlateGeometry,
    PillowPlateGeometryParameters,
)
from .model.Materials import PCMParameters, HTFParameters, WallParameters
from .model.Submodels import EnthalpyFormulation, SystemOperatingConditions
from .orchestrator import LHTESModel
from .simulation_result import SimulationResult

__all__ = [
    "LHTESModel",
    "SimulationResult",
    "UniformMeshPseudo2D",
    "FlatPlateGeometry",
    "FlatPlateGeometryParameters",
    "PillowPlateGeometry",
    "PillowPlateGeometryParameters",
    "PCMParameters",
    "HTFParameters",
    "WallParameters",
    "EnthalpyFormulation",
    "SystemOperatingConditions",
]
