"""Spatial discretization: meshes, boundary-condition stencils, and
method-of-lines operators. Physics-free."""

from .mesh import UniformMeshPseudo2D
from .boundary_conditions import (
    BoundaryCondition,
    NeumannBC,
    ZeroFluxBC,
    SymmetryBC,
    RobinBC,
)
from .jacobian_assembly import assemble_diffusion_system

__all__ = [
    "UniformMeshPseudo2D",
    "BoundaryCondition",
    "NeumannBC",
    "ZeroFluxBC",
    "SymmetryBC",
    "RobinBC",
    "assemble_diffusion_system",
]
