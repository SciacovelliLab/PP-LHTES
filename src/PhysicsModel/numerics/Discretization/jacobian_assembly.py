"""
Method-of-lines discretization of 1-D nonlinear diffusion.

Discretizes, on a uniform grid of `n` nodes with spacing `dy`,

    du/dt = d/dy( kappa(u) * d phi(u)/dy )

into the ODE system `du/dt = R(u, t)`, using second-order central
differences with arithmetic-mean face diffusivities. Boundary rows are
filled in by `BoundaryCondition` objects.

The constitutive closure is supplied by the caller through three callables
(`phi`, `dphi_du`, `kappa`), so the same operator serves e.g. an enthalpy
formulation (`u = H`, `phi = T(H)`, `kappa = k(H)`), plain heat conduction
(`phi = u / (rho * cp)`), or species diffusion (`phi = u`).
"""

import numpy as np
from scipy.sparse import diags


def assemble_diffusion_system(
    u, dy, phi, dphi_du, kappa, bc_left, bc_right, time=0.0
):
    """Evaluate the semi-discrete right-hand side and its Jacobian.

    The Jacobian uses frozen face diffusivities, i.e. `d kappa/du` is
    neglected (a Picard-Newton hybrid that is robust for phase-change type
    closures where `phi` is only piecewise smooth).

    Args:
        u (numpy.ndarray): Conserved variable, shape `(n,)`.
        dy (float): Node spacing; for a single node (`n = 1`), the width
            of its cell, i.e. the whole domain.
        phi (callable): `phi(u)`, the potential that drives the flux.
        dphi_du (callable): `dphi/du(u)`.
        kappa (callable): `kappa(u)`, the diffusivity.
        bc_left (BoundaryCondition): Condition at node `0`.
        bc_right (BoundaryCondition): Condition at node `n - 1`.
        time (float): Time at which the boundary conditions are evaluated.

    Returns:
        tuple[numpy.ndarray, scipy.sparse.csc_matrix]: Right-hand side
        `R(u)` and sparse tridiagonal Jacobian `dR/du`.
    """

    u = np.asarray(u, dtype=float)
    n = u.size
    idx = np.arange(1, n - 1)

    phi_u = phi(u)
    dphi = dphi_du(u)
    kappa_u = kappa(u)

    if n == 1:
        # Lumped: one node whose cell is the whole domain of width `dy`;
        # no internal conduction, both boundary fluxes act on it directly:
        # dy du/dt = inflow_left + inflow_right.
        inflow_l, dinflow_l = bc_left.boundary_flux(phi_u[0], time)
        inflow_r, dinflow_r = bc_right.boundary_flux(phi_u[0], time)
        R = np.array([(inflow_l + inflow_r) / dy])
        J = diags([[(dinflow_l + dinflow_r) * dphi[0] / dy]], [0], format="csc")
        return R, J

    # Face diffusivities.
    kappa_ip = 0.5 * (kappa_u[idx] + kappa_u[idx + 1])
    kappa_im = 0.5 * (kappa_u[idx] + kappa_u[idx - 1])

    R = np.zeros(n)
    R[idx] = (
        kappa_ip * (phi_u[idx + 1] - phi_u[idx])
        - kappa_im * (phi_u[idx] - phi_u[idx - 1])
    ) / dy**2

    main = np.zeros(n)
    upper = np.zeros(n - 1)
    lower = np.zeros(n - 1)

    main[idx] = -(kappa_ip + kappa_im) * dphi[idx] / dy**2
    upper[idx] = kappa_ip * dphi[idx + 1] / dy**2
    lower[idx - 1] = kappa_im * dphi[idx - 1] / dy**2

    bc_left.apply(R, lower, main, upper, 0, phi_u, dphi, kappa_u, dy, time)
    bc_right.apply(R, lower, main, upper, n - 1, phi_u, dphi, kappa_u, dy, time)

    J = diags([lower, main, upper], offsets=[-1, 0, 1], format="csc")

    return R, J
