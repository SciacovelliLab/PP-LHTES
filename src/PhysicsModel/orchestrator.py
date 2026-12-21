"""
Orchestrator for the plate LHTES model.

Hands the governing equations (`src/PhysicsModel/model/Submodels`: `enthalpy_formulation.py`
for the PCM, `htf_channel.py` for the HTF) to the generic `CoupledSolver`:

- lines    = one PCM slab per axial cell, `u = H`, wall at node `0`,
- march    = HTF temperature along the flow direction,
- coupling = PCM temperature at the wall node (`y = 0`), fed to the HTF march.
"""

import numpy as np

from src.PhysicsModel.model.Submodels import HTFChannel
from src.PhysicsModel.numerics.Discretization import (
    RobinBC,
    SymmetryBC,
    assemble_diffusion_system,
)
from src.PhysicsModel.numerics.Solvers import CoupledSolver
from src.PhysicsModel.simulation_result import SimulationResult


class LHTESModel:
    """Two-way coupled HTF/PCM plate model."""

    def __init__(self, geometry, physics, htf, wall, mesh, dt):
        """
        Args:
            geometry (Geometry): Plate geometry.
            physics (EnthalpyFormulation): PCM enthalpy formulation.
            htf (HTFParameters): HTF thermophysical properties.
            wall (WallParameters): Wall thermophysical properties.
            mesh (UniformMeshPseudo2D): Mesh spacings `dx` (axial) and `dy`
                (across the PCM slab). It is sized here to the geometry: `Nx`
                axial cells along the plate length, each with an `Ny`-node
                PCM slab across the half-thickness.
            dt (float): Initial/maximum time-step size [s].
        """
        self.geometry = geometry
        self.physics = physics
        self.htf = htf
        self.wall = wall
        self.mesh = mesh.build(Lx=geometry.params.length, Ly=geometry.slab_length)
        self.dt = dt

    def solve(
        self,
        T_pcm_0,
        total_time,
        operating_conditions,
        melt_fraction_0=None,
        adaptive_time_step=True,
        tol=1e-6,
        stop_soc=None,
        stop_soc_tol=1e-3,
    ):
        """Run the coupled simulation.

        Args:
            T_pcm_0 (float): Initial, uniform PCM temperature [K].
            total_time (float): End time [s].
            operating_conditions (SystemOperatingConditions): HTF mass flow,
                inlet temperature, and SoC reference temperatures.
            melt_fraction_0 (float): Initial melt fraction [-]; required only
                when `T_pcm_0` equals the melting temperature.
            adaptive_time_step (bool): Adaptive (True) or fixed `dt` (False).
            tol (float): Error tolerance for adaptive steps.
            stop_soc (float): If given, the simulation ends early, at the
                first accepted step where the store-wide state of charge
                reaches this value (within `stop_soc_tol`); `total_time` is
                then only an upper bound. The SoC is evaluated against
                `operating_conditions.T_cold`/`T_hot`, and the direction
                follows the initial SoC: from below when charging (e.g.
                `stop_soc=1`), from above when discharging (e.g. `stop_soc=0`).
            stop_soc_tol (float): Tolerance on `stop_soc` [-]. Needed because
                the SoC only approaches its limits asymptotically.

        Returns:
            SimulationResult: Times, mesh positions, PCM enthalpy,
            temperature and melt fraction `(n_t, Nx, Ny)`, HTF face
            temperatures `(n_t, Nx + 1)` and state of charge `(n_t,)`.
        """
        mesh, pcm_model = self.mesh, self.physics
        htf_channel = HTFChannel(
            self.geometry, self.htf, self.wall, operating_conditions
        )

        # PCM boundary conditions (heat flux into the PCM is positive):
        # - wall (y = 0): convective, q = h * (T_htf - T_wall). `h` follows the
        #   (possibly time-dependent) mass flow rate; the reference `T_htf` is
        #   set per axial cell in `pcm_rhs`.
        # - mid-plane (y = L): symmetry, zero heat flux.
        pcm_bc_wall = RobinBC(
            coefficient=htf_channel.heat_transfer_coefficient, reference=np.nan
        )
        pcm_bc_midplane = SymmetryBC()

        def pcm_rhs(axial_cell, H_pcm, t, T_htf_local):
            """dH/dt of one PCM slab, and its Jacobian."""
            pcm_bc_wall.reference = T_htf_local
            return assemble_diffusion_system(
                H_pcm,
                mesh.dy,
                phi=pcm_model.enthalpy_to_temperature,
                dphi_du=pcm_model.dT_dH,
                kappa=pcm_model.enthalpy_to_conductivity,
                bc_left=pcm_bc_wall,
                bc_right=pcm_bc_midplane,
                time=t,
            )

        def pcm_wall_temperature(axial_cell, H_pcm):
            """PCM temperature at the wall node (y = 0), fed to the HTF."""
            return pcm_model.enthalpy_to_temperature(H_pcm)[mesh.left()]

        solver = CoupledSolver(
            march_rhs=htf_channel.rhs,
            march_inlet=htf_channel.inlet_temperature,
            dx=mesh.dx,
            line_rhs=pcm_rhs,
            extract_coupling=pcm_wall_temperature,
            dt=self.dt,
            newton_options={"rtol": 1e-3, "atol": 1.0, "max_iter": 50},
        )

        H_pcm_0 = pcm_model.temperature_to_enthalpy(
            np.full(mesh.Ny, T_pcm_0),
            None if melt_fraction_0 is None else np.full(mesh.Ny, melt_fraction_0),
        )
        T_pcm_wall_0 = np.full(mesh.Nx, T_pcm_0)

        T_cold, T_hot = operating_conditions.T_cold, operating_conditions.T_hot

        stop_condition = None
        if stop_soc is not None:

            def soc(H_pcm):
                return pcm_model.enthalpy_to_SoC(H_pcm, T_cold=T_cold, T_hot=T_hot)

            charging = soc(H_pcm_0) < stop_soc

            def stop_condition(H_pcm, t):
                if charging:
                    return soc(H_pcm) >= stop_soc - stop_soc_tol
                return soc(H_pcm) <= stop_soc + stop_soc_tol

        H_pcm_history, t_history, T_htf_history = solver.solve(
            [H_pcm_0] * mesh.Nx,
            total_time,
            adaptive=adaptive_time_step,
            tol=tol,
            coupling0=T_pcm_wall_0,
            stop_condition=stop_condition,
        )
        H_pcm_history = np.asarray(H_pcm_history)  # (n_t, Nx, Ny)
        result = SimulationResult(
            t=t_history,
            x=mesh.x,
            y=mesh.y,
            H_pcm=H_pcm_history,
            T_pcm=pcm_model.enthalpy_to_temperature(H_pcm_history),
            melt_fraction=pcm_model.enthalpy_to_melt_fraction(H_pcm_history),
            T_htf=T_htf_history,
            soc=pcm_model.enthalpy_history_to_SoC(H_pcm_history, T_cold, T_hot),
        )

        return result
