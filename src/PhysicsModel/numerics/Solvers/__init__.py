"""Generic solvers: Newton for nonlinear systems, ODE time integration,
explicit marching, and the staggered march/implicit-lines coupled solver.
Physics-free."""

from .newton_solver import newton_solve
from .time_integration import solve_ode
from .explicit_march import explicit_euler_march
from .coupled_solver import CoupledSolver

__all__ = [
    "newton_solve",
    "solve_ode",
    "explicit_euler_march",
    "CoupledSolver",
]
