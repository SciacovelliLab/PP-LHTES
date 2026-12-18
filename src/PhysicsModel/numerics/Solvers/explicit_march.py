"""
Explicit (forward-Euler) marching of a scalar first-order ODE in `x`.
"""

import numpy as np


def explicit_euler_march(f, g0, dx, n):
    """March `dg/dx = f_j(g)` over `n` cells with forward Euler.

    The update over cell `j` is `g[j + 1] = g[j] + dx * f_j(g[j])`.

    Args:
        f (callable): `f(j, g) -> (dg/dx, d(dg/dx)/dg)`, the right-hand side
            in cell `j` and its derivative with respect to `g`.
        g0 (float): Value at the first face (`x = 0`).
        dx (float): Cell length.
        n (int): Number of cells.

    Returns:
        numpy.ndarray: Values at the `n + 1` faces; `g[0] = g0`.

    Raises:
        ValueError: If `1 + dx * df/dg <= 0` in some cell, where the update
            overshoots and the march is no longer monotone.
    """
    g = np.empty(n + 1, dtype=float)
    g[0] = g0
    for j in range(n):
        dg_dx, dfdg = f(j, g[j])
        if 1.0 + dx * dfdg <= 0.0:
            raise ValueError(
                f"Unstable explicit march in cell {j}: dx * df/dg = "
                f"{dx * dfdg:.2f} <= -1. Reduce the step size below "
                f"{-1.0 / dfdg:.3g}."
            )
        g[j + 1] = g[j] + dx * dg_dx

    return g
