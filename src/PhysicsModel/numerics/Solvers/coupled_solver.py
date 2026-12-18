"""
Staggered solver for an explicitly marched field coupled to many implicit
1-D ODE systems ("lines").

Notation
--------
- `x`, `y`, `t`: coordinates (march direction, line direction, time),
- `u_i`: state of line `i` (a vector over its `y` nodes),
- `g`: the marched field, at the `n_lines + 1` cell faces along `x`,
- `coupling_i`: value line `i` feeds back to the march.

Problem class
-------------
- `n_lines` independent ODE systems `du_i/dt = R_i(u_i, t; g_i)`, each driven
  by the marched value `g_i` at its upstream face (e.g. a boundary value),
- the marched field obeys `dg/dx = F(g, coupling_i)` in cell `i` of length
  `dx`, with `g(0) = g_in(t)`,
- `coupling_i = extract_coupling(i, u_i)`.

One step from `t` to `t + dt`:

1. march: forward Euler along `x` (`explicit_euler_march`), with `coupling`
   from the current state, giving `g` at the `n_lines + 1` faces,
2. each line: backward Euler, i.e. solve
   `(u_i - u_i^n)/dt - R_i(u_i, t + dt; g_i) = 0` with Newton,
3. `coupling_i <- extract_coupling(i, u_i)`.

Time stepping (fixed or adaptive) is delegated to `solve_ode`.
Nothing here knows what the lines or the marched field are physically.
"""

import numpy as np
from scipy.sparse import identity

from .explicit_march import explicit_euler_march
from .newton_solver import newton_solve
from .time_integration import solve_ode


class CoupledSolver:
    """Staggered explicit-march / implicit-lines solver."""

    def __init__(
        self,
        march_rhs,
        march_inlet,
        dx,
        line_rhs,
        extract_coupling,
        dt,
        newton_options=None,
    ):
        """Store the problem definition.

        Args:
            march_rhs (callable): `march_rhs(g, coupling_i, t) ->
                (dg/dx, d(dg/dx)/dg)`, the right-hand side of the marched ODE
                in cell `i` at time `t`.
            march_inlet (callable): `march_inlet(t) -> g(0)`, the inlet value.
            dx (float): Cell length along the march.
            line_rhs (callable): `line_rhs(i, u, t, g_i) -> (R, dR/du)`,
                the semi-discrete right-hand side of line `i`.
            extract_coupling (callable): `extract_coupling(i, u) ->
                coupling_i`, the value line `i` feeds back to the march.
            dt (float): Fixed step size, or initial/maximum step size in
                adaptive mode.
            newton_options (dict): Keyword arguments for `newton_solve`
                (`rtol`, `atol`, `max_iter`, ...).
        """
        self.march_rhs = march_rhs
        self.march_inlet = march_inlet
        self.dx = dx
        self.line_rhs = line_rhs
        self.extract_coupling = extract_coupling
        self.dt = dt
        self.newton_options = newton_options or {}

    def march(self, coupling, t):
        """March `g` along `x` with forward Euler.

        Args:
            coupling (numpy.ndarray): Coupling value of each line, shape
                `(n_lines,)`.
            t (float): Time at which the inlet value and the march
                right-hand side are evaluated.

        Returns:
            numpy.ndarray: `g` at the `n_lines + 1` faces.
        """
        return explicit_euler_march(
            lambda j, g: self.march_rhs(g, coupling[j], t),
            self.march_inlet(t),
            self.dx,
            len(coupling),
        )

    def step(self, state, t0, dt):
        """Advance the coupled state by one staggered step.

        Args:
            state (tuple): `(u, coupling, g)`: list of line states, coupling
                values `(n_lines,)`, marched field at the faces
                `(n_lines + 1,)`.
            t0 (float): Current time.
            dt (float): Step size.

        Returns:
            tuple or None: New state, or `None` if any line's Newton solve
            did not converge. The input state is not mutated.
        """
        u, coupling = state[0], state[1]
        t1 = t0 + dt
        g = self.march(coupling, t1)

        u_next = []
        coupling_next = np.empty(len(u))
        for i, u_i in enumerate(u):
            I = identity(u_i.size, format="csc")

            # Backward Euler: (v - u_i)/dt - R(v, t1) = 0, solved with Newton.
            def residual(v, i=i, u_n=u_i, g_i=g[i], I=I):
                R, J_R = self.line_rhs(i, v, t1, g_i)
                return (v - u_n) / dt - R, I / dt - J_R

            u_new, ok = newton_solve(residual, u_i, **self.newton_options)
            if not ok:
                return None
            u_next.append(u_new)
            coupling_next[i] = self.extract_coupling(i, u_new)

        return u_next, coupling_next, g

    def solve(
        self, u0, t_end, adaptive=True, tol=1e-6, coupling0=None, stop_condition=None
    ):
        """Integrate the coupled system from `t = 0` to `t_end`.

        Args:
            u0 (list[numpy.ndarray]): Initial state of each line.
            t_end (float): Final time.
            adaptive (bool): Use adaptive step-doubling error control (on
                the concatenated line states).
            tol (float): Error tolerance for adaptive step acceptance.
            coupling0 (numpy.ndarray): Initial coupling values. Defaults to
                `extract_coupling(i, u0[i])`.
            stop_condition (callable): `stop_condition(u, t) -> bool`, with
                `u` the list of line states; checked after every accepted
                step, and the integration ends at the first step where it
                returns True.

        Returns:
            tuple[list[list[numpy.ndarray]], numpy.ndarray, numpy.ndarray]:
            Line-state history (one list of `n_lines` arrays per stored
            step), stored times, and marched-field history
            `(n_t, n_lines + 1)`.
        """
        u0 = [np.array(u_i, dtype=float, copy=True) for u_i in u0]
        if coupling0 is None:
            coupling0 = np.array(
                [self.extract_coupling(i, u_i) for i, u_i in enumerate(u0)]
            )
        coupling0 = np.asarray(coupling0, dtype=float)

        state0 = (u0, coupling0, self.march(coupling0, 0.0))

        states, times = solve_ode(
            self.step,
            state0,
            t_end,
            self.dt,
            adaptive=adaptive,
            tol=tol,
            to_vector=lambda state: np.concatenate(state[0]),
            stop_condition=(
                None
                if stop_condition is None
                else lambda state, t: stop_condition(state[0], t)
            ),
        )

        u_history = [state[0] for state in states]
        g_history = np.asarray([state[2] for state in states])
        return u_history, times, g_history
