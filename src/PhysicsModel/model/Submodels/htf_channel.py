"""
HTF channel: governing equation of the heat transfer fluid.

Quasi-steady energy balance along the flow direction `x` (HTF heat storage
and axial conduction neglected):

    m_dot(t) * cp * dT_f/dx = -h(t) * P * (T_f - T_wall(x)),     T_f(0) = T_in(t)

where `h` is the overall HTF-to-PCM heat transfer coefficient (convection in
series with wall conduction) and `P` the heated perimeter. In ODE form,

    dT_f/dx = -lambda * (T_f - T_wall),     lambda = h * P / (m_dot * cp).

`h` depends on `m_dot` (Reynolds number), so both follow the mass flow
rate when it varies in time.

`T_wall` is the PCM temperature at the wall (first PCM node, `y = 0`), not
the plate temperature: the plate is a pure thermal resistance, lumped into
`h = 1 / (1/h_HTF + b_wall/k_wall)`, with no heat capacity of its own.
"""

from .heat_transfer import heat_transfer_coefficient


class HTFChannel:
    """Right-hand side of the HTF energy balance `dT_f/dx = f(T_f, T_wall, t)`.

    The mass flow rate may vary in time, so `h` and `lambda` are evaluated at
    the requested time. Both are cached for the last mass flow seen, so a
    constant (or piecewise-constant) mass flow costs one correlation
    evaluation per change.
    """

    def __init__(self, geometry, htf, wall, operating_conditions):
        """Store the channel definition.

        Args:
            geometry (Geometry): Plate geometry (heated perimeter, and the
                quantities the heat transfer coefficient depends on).
            htf (HTFParameters): HTF thermophysical properties.
            wall (WallParameters): Wall thermophysical properties.
            operating_conditions (SystemOperatingConditions): HTF mass flow
                rate and inlet temperature.
        """
        self.geometry = geometry
        self.htf = htf
        self.wall = wall
        self.operating_conditions = operating_conditions
        self._cache = (None, None, None)  # (mass_flow, h, relaxation_rate)

    def _coefficients(self, time):
        """Return `(h, lambda)` at `time`, recomputed only when m_dot changes."""
        mass_flow = float(self.operating_conditions.mass_flow_rate(time))
        if mass_flow != self._cache[0]:
            h = heat_transfer_coefficient(self.geometry, self.htf, self.wall, mass_flow)
            relaxation_rate = (
                h * self.geometry.heat_transfer_perimeter / (mass_flow * self.htf.cp)
            )
            self._cache = (mass_flow, h, relaxation_rate)
        return self._cache[1], self._cache[2]

    def heat_transfer_coefficient(self, time):
        """Overall heat transfer coefficient `h` at `time` [W/m^2/K]."""
        return self._coefficients(time)[0]

    def relaxation_rate(self, time):
        """`lambda = h * P / (m_dot * cp)` at `time` [1/m]; `1/lambda` is the
        length over which the HTF-to-wall temperature difference decays by a
        factor `e`."""
        return self._coefficients(time)[1]

    def inlet_temperature(self, time):
        """Return the inlet condition `T_f(0)` at `time` [K]."""
        return self.operating_conditions.inlet_temperature(time)

    def rhs(self, T_f, T_wall, time):
        """Return `dT_f/dx` and its derivative with respect to `T_f`.

        Args:
            T_f (float): HTF temperature [K].
            T_wall (float): Local PCM temperature at the wall, `y = 0` [K].
            time (float): Physical time [s] (sets the mass flow rate).

        Returns:
            tuple[float, float]: `dT_f/dx` [K/m] and `d(dT_f/dx)/dT_f` [1/m].
        """
        relaxation_rate = self.relaxation_rate(time)
        return -relaxation_rate * (T_f - T_wall), -relaxation_rate
