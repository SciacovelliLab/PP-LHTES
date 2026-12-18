"""
Boundary-condition stencils for the 1-D nonlinear diffusion operator.

The operator (see `jacobian_assembly.py`) discretizes

    du/dt = d/dy( kappa(u) * d phi(u)/dy )

where `u` is the conserved variable, `phi(u)` the potential that drives the
flux and `kappa(u)` the diffusivity. The flux is `q = -kappa * dphi/dy`.

Each boundary condition overwrites the boundary row of the semi-discrete
right-hand side `R(u)` and of its Jacobian `dR/du`, using a half-cell
balance at the boundary node. Fluxes are counted positive *into* the
domain.

Nothing here knows what `u`, `phi` or `kappa` mean physically.
"""


class BoundaryCondition:
    """Base type for boundary conditions."""

    @staticmethod
    def input_value(value, time):
        """Return a scalar boundary value for the current time.

        Args:
            value (float or callable): Constant, or a function of time.
            time (float): Time at which the value is evaluated.

        Returns:
            float: The boundary value.
        """
        return value(time) if callable(value) else value

    @staticmethod
    def _neighbor(node, n):
        """Return the interior neighbour of a boundary node.

        Args:
            node (int): Boundary node index (`0` or `n - 1`).
            n (int): Number of nodes.

        Returns:
            int: Index of the neighbouring node.
        """
        if node == 0:
            return 1
        if node == n - 1:
            return n - 2
        raise ValueError("Boundary conditions are only valid at boundary nodes")

    def boundary_flux(self, phi_node, time):
        """Return the inflow flux and its derivative with respect to `phi_node`.

        Args:
            phi_node (float): Potential at the boundary node.
            time (float): Time at which the boundary is evaluated.

        Returns:
            tuple[float, float]: Flux into the domain and `d(flux)/d(phi_node)`.
        """
        raise NotImplementedError

    def apply(self, R, lower, main, upper, node, phi, dphi_du, kappa, dy, time):
        """Overwrite the boundary row of `R` and `dR/du`.

        Args:
            R (numpy.ndarray): Semi-discrete right-hand side, shape `(n,)`.
            lower (numpy.ndarray): Lower diagonal of `dR/du`, shape `(n - 1,)`.
            main (numpy.ndarray): Main diagonal of `dR/du`, shape `(n,)`.
            upper (numpy.ndarray): Upper diagonal of `dR/du`, shape `(n - 1,)`.
            node (int): Boundary node index (`0` or `n - 1`).
            phi (numpy.ndarray): Potential `phi(u)`, shape `(n,)`.
            dphi_du (numpy.ndarray): `dphi/du`, shape `(n,)`.
            kappa (numpy.ndarray): Diffusivity `kappa(u)`, shape `(n,)`.
            dy (float): Node spacing.
            time (float): Time at which the boundary is evaluated.
        """
        n = R.size
        neighbor = self._neighbor(node, n)

        inflow, dinflow_dphi = self.boundary_flux(phi[node], time)

        kappa_face = 0.5 * (kappa[node] + kappa[neighbor])
        outflow = kappa_face * (phi[node] - phi[neighbor]) / dy

        # Half-cell balance: (dy/2) du/dt = inflow - outflow.
        R[node] = -2.0 * (outflow - inflow) / dy

        main[node] = -2.0 * (kappa_face / dy - dinflow_dphi) * dphi_du[node] / dy
        off_diagonal = 2.0 * kappa_face * dphi_du[neighbor] / dy**2
        if node == 0:
            upper[node] = off_diagonal
        else:
            lower[neighbor] = off_diagonal


class NeumannBC(BoundaryCondition):
    """Prescribed-flux boundary condition."""

    def __init__(self, flux):
        """Store the prescribed flux.

        Args:
            flux (float or callable): Flux into the domain, or a function of
                time.
        """
        self.flux = flux

    def boundary_flux(self, phi_node, time):
        return self.input_value(self.flux, time), 0.0


class ZeroFluxBC(NeumannBC):
    """Zero-flux boundary condition (symmetry plane or insulated wall)."""

    def __init__(self):
        super().__init__(flux=0.0)


# Alias kept for readability where the zero-flux boundary is a symmetry plane.
SymmetryBC = ZeroFluxBC


class RobinBC(BoundaryCondition):
    """Robin (mixed) boundary condition.

    The inflow is `coefficient * (reference - phi_boundary)`.
    """

    def __init__(self, coefficient, reference):
        """Store the exchange coefficient and reference potential.

        Args:
            coefficient (float or callable): Exchange coefficient, or a
                function of time.
            reference (float or callable): Reference (far-field) potential,
                or a function of time.
        """
        self.coefficient = coefficient
        self.reference = reference

    def boundary_flux(self, phi_node, time):
        alpha = self.input_value(self.coefficient, time)
        phi_ref = self.input_value(self.reference, time)
        return alpha * (phi_ref - phi_node), -alpha
